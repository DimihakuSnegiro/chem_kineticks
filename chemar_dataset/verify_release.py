"""Независимая повторная проверка опубликованных таблиц полной серии."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .mechanism import Mechanism, R
from .physics import row_max, verify
from .publish import metadata_table, publication_lock, write_parquet
from .run import atomic_json, digest, load_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def values(table, name):
    return table[name].to_numpy()


def columns(table, names):
    return np.column_stack([values(table, name) for name in names])


def read_tables(root, experiment, checkpoint):
    tables = {}
    count = experiment["saved_points"]
    experiment_id = experiment["experiment_id"]
    for kind in ("trajectories", "reaction_rates"):
        name = f"{kind}/{experiment['split']}/{experiment_id}.parquet"
        path = root / name
        require(checkpoint["files"][name] == digest(path), f"Контрольная сумма {name}")
        file = pq.ParquetFile(path)
        require(file.metadata.num_rows == count, f"Число точек {name}")
        for i in range(file.metadata.num_row_groups):
            group = file.metadata.row_group(i)
            require(all(group.column(j).compression == "ZSTD" for j in range(group.num_columns)),
                    f"Сжатие {name}")
        table = file.read(use_threads=False)
        identifiers = {"experiment_id": pa.string(), "point_id": pa.int64(), "accepted_step_id": pa.int64()}
        require(all(field.type == identifiers.get(field.name, pa.float64()) for field in table.schema),
                f"Схема {name}")
        require(all(identity == experiment_id for identity in table["experiment_id"].to_pylist()),
                f"Идентификатор {name}")
        require(np.array_equal(values(table, "point_id"), np.arange(count)), f"Нумерация {name}")
        tables[kind] = table
    return tables["trajectories"], tables["reaction_rates"]


def verify_trajectory(trajectory, rates, experiment, mechanism, config):
    aliases = {
        "t": "time_s", "temperature": "temperature_K", "p": "pressure_Pa", "rho": "density_kg_m3",
        "u": "specific_internal_energy_J_kg", "h": "specific_enthalpy_J_kg",
        "entropy": "specific_entropy_J_kg_K", "cp": "cp_J_kg_K", "cv": "cv_J_kg_K",
        "molar_mass": "mean_molar_mass_kg_mol", "dTdt": "dTdt_K_s",
        "q_u": "heat_release_u_W_m3", "q_h": "heat_release_h_W_m3",
    }
    data = {key: values(trajectory, name) for key, name in aliases.items()}
    templates = {"x": "X_{}", "y": "Y_{}", "c": "c_{}_mol_m3", "source": "source_{}_kg_m3_s",
                 "dYdt": "dYdt_{}_s_inv"}
    for key, template in templates.items():
        data[key] = columns(trajectory, [template.format(name) for name in mechanism.names])
    ids = [reaction["id"] for reaction in mechanism.reactions]
    for direction in ("forward", "reverse", "net"):
        data[direction] = columns(rates, [f"reaction_{id_}_{direction}_mol_m3_s" for id_ in ids])
    data["M"] = data["c"].sum(axis=1)
    h, u, s, cp = mechanism.thermo(data["temperature"])
    data.update(thermo_h=h, thermo_u=u, thermo_s=s)
    accepted = values(trajectory, "accepted_step_id")
    t, rho, c = data["t"], data["rho"], data["c"]
    require(t[0] == 0 and t[-1] == experiment["horizon_s"], "Интервал времени")
    require(accepted[0] == 0 and accepted[-1] == experiment["accepted_steps"] and np.all(np.diff(accepted) > 0),
            "Номера принятых шагов")
    require(data["temperature"][0] == experiment["temperature_K"] and rho[0] == experiment["density_kg_m3"],
            "Начальные температура и плотность")
    require(np.all(rho == rho[0]) and np.all(data["cv"] > 0), "Плотность и теплоёмкость")
    require(np.min(data["forward"]) >= 0 and np.min(data["reverse"]) >= 0, "Знак скорости реакции")
    initial = np.array([experiment[f"X0_{name}"] for name in mechanism.names])
    require(np.allclose(data["x"][0], initial, rtol=0, atol=1e-13), "Начальные мольные доли")

    check = verify(data, mechanism, config)
    c_source = data["source"] / mechanism.mass
    independent = {
        "cp": (data["cp"], (c * cp).sum(axis=1) / rho),
        "cv": (data["cv"], (c * (cp - R)).sum(axis=1) / rho),
        "enthalpy": (data["h"], (c * h).sum(axis=1) / rho),
        "mean_molar_mass": (data["molar_mass"], rho / data["M"]),
        "heat_u": (data["q_u"], -(c_source * u).sum(axis=1)),
        "heat_h": (data["q_h"], -(c_source * h).sum(axis=1)),
    }
    for j, id_ in enumerate(ids):
        if mechanism.third_body[j]:
            actual = values(rates, f"reaction_{id_}_M_eff_mol_m3")
            independent[f"third_body_R{id_}"] = (actual, data["M"])
    for key, (actual, expected) in independent.items():
        residual = np.abs(actual - expected) / np.maximum(1.0, np.abs(expected))
        check[f"{key}_max"] = float(np.max(residual))
        check[f"{key}_mean"] = float(np.mean(residual))
        check["passed"] &= bool(np.isfinite(residual).all() and check[f"{key}_max"] <= config["tolerance"])
    dYdt = row_max(data["dYdt"] - data["source"] / rho[:, None])
    check["composition_rate_max"] = float(dYdt.max())
    check["composition_rate_mean"] = float(dYdt.mean())
    check["passed"] &= bool(np.isfinite(dYdt).all() and dYdt.max() <= config["tolerance"])
    return check


def initialize_worker(root, config):
    global worker_root, worker_mechanism, worker_config
    worker_root = root
    worker_config = config
    worker_mechanism = Mechanism(*(yaml.safe_load((root / "metadata" / f"{name}.yaml").read_bytes())
                                   for name in ("species", "reactions")))


def verify_experiment(experiment):
    name = experiment["experiment_id"]
    result = dict(experiment_id=name, split=experiment["split"])
    try:
        require(experiment["status"] == "ok", experiment.get("error"))
        checkpoint = load_json(worker_root / ".checkpoints" / (name + ".json"))
        require(checkpoint["status"] == "ok", "Статус контрольной точки")
        require(checkpoint["verification"]["passed"], "Проверка всех принятых шагов при генерации")
        trajectory, rates = read_tables(worker_root, experiment, checkpoint)
        check = verify_trajectory(trajectory, rates, experiment, worker_mechanism, worker_config)
        return {**result, **check, "saved_points": experiment["saved_points"]}
    except (OSError, KeyError, ValueError, pa.ArrowException) as error:
        return dict(result, passed=False, error=str(error))


def release_rows(root, manifest):
    metadata = root / "metadata"
    for filename, expected in manifest["converted_sha256"].items():
        require(digest(metadata / filename) == expected, f"Хеш метаданных {filename}")
    for filename, expected in manifest["published_sha256"].items():
        require(digest(root / filename) == expected, f"Хеш сводной таблицы {filename}")
    require(manifest["published_stage"] == "full", "Полная серия должна быть опубликована")
    plan = {row["experiment_id"]: row for row in load_json(metadata / "plan.json")}
    rows = pq.read_table(root / "experiments.parquet").to_pylist()
    by_id = {row["experiment_id"]: row for row in rows}
    require(len(by_id) == len(rows), "Дубли experiment_id")
    expected = {id_ for id_, row in plan.items() if row["split"] != "controls"}
    actual = {row["experiment_id"] for row in rows if row["split"] != "controls"}
    require(expected == actual, "Не совпадает состав основной выборки")
    for row in rows:
        expected_row = plan[row["experiment_id"]]
        for key in ("split", "pilot", "temperature_K", "density_kg_m3", "phi", "x_N2"):
            require(row[key] == expected_row[key], f"Нарушение плана: {row['experiment_id']} / {key}")
        if row["status"] == "ok":
            for key, expected_value in manifest["effective_integrator"].items():
                require(row[key] == expected_value, f"Параметр интегратора: {row['experiment_id']} / {key}")
    for table in ("diagnostics", "verification"):
        names = pq.read_table(root / f"{table}.parquet", columns=["experiment_id"]).column(0).to_pylist()
        require(len(names) == len(rows) and set(names) == set(by_id), f"Ключи сводной таблицы {table}")
    for folder in ("trajectories", "reaction_rates"):
        expected_paths = {f"{r['split']}/{r['experiment_id']}.parquet" for r in rows if r["status"] == "ok"}
        actual_paths = {p.relative_to(root / folder).as_posix() for p in (root / folder).glob("*/*.parquet")}
        require(expected_paths == actual_paths, f"Лишние или отсутствующие файлы: {folder}")
    return rows


def verify_pilot_reuse(root, path):
    if path is None:
        return None
    baseline = load_json(path)
    for experiment_id, files in baseline.items():
        checkpoint = load_json(root / ".checkpoints" / (experiment_id + ".json"))
        for name, snapshot in files.items():
            require(checkpoint["files"][name] == snapshot["sha256"]
                    and (root / name).stat().st_mtime_ns == snapshot["mtime_ns"],
                    f"Изменена пилотная траектория {experiment_id}")
    return len(baseline)


def verify_release(root, workers, pilot_baseline):
    manifest = load_json(root / "manifest.json")
    rows = release_rows(root, manifest)
    pilot_reused = verify_pilot_reuse(root, pilot_baseline)
    config = manifest["configuration"]
    results = []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker,
                             initargs=(root, config["verification"])) as pool:
        for i, result in enumerate(pool.map(verify_experiment, rows, chunksize=4), start=1):
            results.append(result)
            if i % 128 == 0 or i == len(rows):
                print(f"Проверено {i}/{len(rows)} опубликованных опытов", flush=True)
    passed = [row for row in results if row["passed"]]
    failures = [row["experiment_id"] for row in results if not row["passed"]]
    physical = {key: max(row[key] for row in passed) for key in passed[0] if key.endswith("_max")} if passed else {}
    report = dict(passed=not failures, total_experiments=len(rows),
                  splits=dict(Counter(r["split"] for r in rows)),
                  successful_checks=len(passed), invalid_experiments=failures,
                  saved_points=sum(row.get("saved_points", 0) for row in passed if row["split"] != "controls"),
                  reused_pilot_experiments=pilot_reused, maxima=physical,
                  bytes_main_parquet=sum(path.stat().st_size for kind in ("trajectories", "reaction_rates")
                                         for path in (root / kind).glob("*/*.parquet")
                                         if path.parent.name != "controls"),
                  manifest_sha256=digest(root / "manifest.json"))
    write_parquet(root / "release_checks.parquet", metadata_table(results), config["execution"])
    atomic_json(root / "release_verification.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pilot-baseline", type=Path)
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with publication_lock(args.root):
        result = verify_release(args.root, args.workers, args.pilot_baseline)
    print(result, flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
