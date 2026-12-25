"""Независимые расчёты CHEMAR для анализа чувствительности и редукции."""
from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes as ct
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import yaml

import chem_data as d

sys.path.insert(0, str(d.repo))
from chemar_dataset.mechanism import Mechanism, R, P_STD
from chemar_dataset.physics import crossing

out = d.repo / "output/reduction"
out.mkdir(exist_ok=True, parents=True)
full = out / "detail"
model = d.repo / "data/reduced"
workers = 6
all_ids = list(range(1, 20))


def cases(split, count=None):
    inputs = pd.read_parquet(d.root / "experiments.parquet")
    diag = pd.read_parquet(d.root / "diagnostics.parquet")
    rows = inputs.merge(diag, on=["experiment_id", "split"], validate="one_to_one")
    return list(rows[rows.split == split].sort_values("split_index").iloc[:count].itertuples())


def export(folder, ids, scale=None):
    folder.mkdir(parents=True, exist_ok=True)
    reactions = copy.deepcopy([d.reactions[i-1] for i in ids])
    for reaction in reactions:
        reaction["forward"]["A"] *= (scale or {}).get(reaction["id"], 1.)
    active = {s for r in reactions for side in ("reactants", "products") for s in r[side]}
    species = [item for s, item in d.thermo.items() if s in active or s == "N2"]
    initial = yaml.safe_load((d.meta / "initial_template.yaml").read_bytes())
    initial.update(temperature_K=1100., density_kg_m3=0.18, time_end_s=1e-3,
                   mole_fractions={"H2": 0.4, "O2": 0.2, "N2": 0.4},
                   reverse_rates="thermodynamic")
    initial["solver"].update(theta=0.5, relative_tolerance=1e-8,
                             absolute_tolerance_mol_m3=1e-11, nonlinear_tolerance=0.001)
    initial["output"] = {"csv": "output/reduction/single.csv", "save_every": 1}
    files = {"initial": initial, "species": dict(model="Glushko_Gurvich", species=species),
             "reactions": dict(units="SI_mol_m_s_K", reactions=reactions)}
    for name, obj in files.items():
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(obj, sort_keys=False), encoding="utf8")


def native_solver(symbol="simulate"):
    if sys.platform == "win32":
        compiler = shutil.which("g++")
        if compiler:
            dll_path = os.add_dll_directory(str(Path(compiler).parent))
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    library = ct.CDLL(str(d.repo / "build-cpp17" / ("chemar_study" + suffix)))
    func = getattr(library, symbol)
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    func.argtypes = [ct.c_char_p, ct.c_int, array, *([ct.c_double]*4), ct.c_int, array,
                     *([ct.c_double] if symbol == "simulate_arrhenius" else []),
                     ct.c_int, array, array, ct.c_char_p, ct.c_int]
    func.restype = ct.c_int
    return func


simulate = native_solver()


class Reactor:
    def __init__(self, folder):
        self.folder = folder
        self.m = Mechanism(*(yaml.safe_load((folder / f"{f}.yaml").read_bytes())
                             for f in ("species", "reactions")))
        self.ids = [r["id"] for r in self.m.reactions]

    def run(self, row, scale=None, tol=1e-8):
        x = np.array([getattr(row, "X0_" + s) for s in self.m.names])
        c = row.density_kg_m3 * x / (x @ self.m.mass)
        factors = np.array([(scale or {}).get(j, 1.) for j in self.ids], dtype=float)
        if not np.all(factors > 0) or set(scale or {}) - set(self.ids):
            raise ValueError("Некорректные множители реакций")
        buffer = np.empty((50000, 4 + 2*len(x)))
        stats = np.empty(5)
        error = ct.create_string_buffer(1024)
        count = simulate(str(self.folder).encode(), len(c), c, row.temperature_K,
                         row.density_kg_m3, row.horizon_s, tol, len(factors), factors,
                         len(buffer), buffer, stats, error, len(error))
        if count < 0:
            raise RuntimeError(f"{row.experiment_id}: {error.value.decode(errors='replace')}")
        result = buffer[:count].copy()
        assert np.isfinite(result).all() and (np.diff(result[:, 0]) > 0).all()
        assert result[-1, 0] == row.horizon_s
        return result, stats

    def diagnostics(self, row, scale=None, tol=1e-8):
        values, stats = self.run(row, scale, tol)
        return diagnostics(row, values, stats, self.m)


def diagnostics(row, values, stats, m):
    t, T, rate, heat = values[:, :4].T
    c = values[:, 4:4+len(m.names)]
    y = c * m.mass / row.density_kg_m3
    ignition = crossing(t, T, T[0]+100)
    assert c.min() >= -1e-11 and np.ptp(c[:, m.names.index("N2")]) < 1e-11
    return dict(experiment_id=row.experiment_id, tau=ignition, peak_time=t[rate.argmax()],
                peak_rate=rate.max(), peak_heat=heat.max(), peak_H=y[:, m.names.index("H")].max(),
                final_T=T[-1], final_p=R*T[-1]*c[-1].sum(), minimum_c=c.min(),
                seconds=stats[0], mass=stats[1], atoms=stats[2], energy=stats[3],
                steps=len(t)-1, rejected=stats[4])


def parallel(function, jobs):
    with ThreadPoolExecutor(workers) as pool:
        return pd.DataFrame(pool.map(function, jobs))


def sensitivity(rows, h=0.02, tol=1e-7):
    reactor = Reactor(full)
    def pair(job):
        row, j = job
        minus, plus = [reactor.diagnostics(row, {j: np.exp(sign*h)}, tol) for sign in (-1, 1)]
        result = dict(experiment_id=row.experiment_id, reaction=j)
        for key in ["tau", "peak_rate", "peak_heat", "peak_H"]:
            if not minus[key] or not plus[key]:
                raise ValueError(f"Не определена характеристика {key}")
            result[key] = np.log(plus[key] / minus[key]) / (2*h)
        return result
    return parallel(pair, [(row, j) for j in all_ids for row in rows])

skeletal = [1, 2, 3, 4, 7, 8, 9, 10, 11]
adjustable = [1, 7, 9, 10]


def reference(row, columns):
    file = d.root / "trajectories" / row.split / (row.experiment_id + ".parquet")
    return pd.read_parquet(file, columns=columns)


def targets(rows):
    result = []
    for row in rows:
        ref = reference(row, ["dTdt_K_s", "heat_release_u_W_m3"])
        result.append([row.ignition_time_s, row.peak_Y_H, ref.dTdt_K_s.max(),
                       ref.heat_release_u_W_m3.max()])
    return np.array(result)


def calibrate(rows, h=0.003, penalty=0.01):
    # Один шаг регуляризованного МНК в логарифмах A. Все опыты имеют равный вес.
    folder = out / "base9"
    export(folder, skeletal)
    reactor = Reactor(folder)
    truth = targets(rows)
    def evaluate(scale):
        solutions = parallel(lambda row: reactor.diagnostics(row, scale), rows)
        values = solutions[["tau", "peak_H", "peak_rate", "peak_heat"]].to_numpy()
        return np.log(values / truth).ravel()

    residual = evaluate({})
    columns = []
    for j in adjustable:
        plus = evaluate({j: np.exp(h)})
        minus = evaluate({j: np.exp(-h)})
        columns.append((plus - minus) / (2*h))
    J = np.column_stack(columns)
    design = np.vstack([J, np.sqrt(penalty*len(rows))*np.eye(len(adjustable))])
    rhs = np.r_[-residual, np.zeros(len(adjustable))]
    step = np.linalg.lstsq(design, rhs, rcond=None)[0]
    scale = dict(zip(adjustable, map(float, np.exp(step))))
    after = evaluate(scale)
    assert np.isfinite(after).all() and np.linalg.norm(after) < np.linalg.norm(residual)
    np.savez(out / "fit.npz", J=J, before=residual, after=after, step=step)
    export(out / "fit9", skeletal, scale)
    return scale


def select(rows):
    truth = targets(rows)
    scores = []
    for name in ["base9", "fit9"]:
        reactor = Reactor(out / name)
        frame = parallel(reactor.diagnostics, rows)
        values = frame[["tau", "peak_H", "peak_rate", "peak_heat"]].to_numpy()
        err = np.log(values / truth)
        if not np.isfinite(err).all():
            raise RuntimeError("Требуется разбор опытов без воспламенения")
        frame.to_csv(out / f"{name}_validation.csv", index=False)
        scores.append([name, np.sqrt(np.mean(err**2)), *np.sqrt(np.mean(err**2, axis=0))])
    result = pd.DataFrame(scores, columns=["name", "score", "tau", "H", "dTdt", "heat"])
    result.to_csv(out / "selection.csv", index=False)
    best = result.loc[result.score.idxmin(), "name"]
    # Повторная калибровка не заменяет пользовательские условия в data/reduced.
    destination = out / "selected"
    destination.mkdir(exist_ok=True, parents=True)
    for file in ["species.yaml", "reactions.yaml", "initial.yaml"]:
        shutil.copyfile(out / best / file, destination / file)
    return result


def relative_l2(t, actual, expected):
    # Общая физическая шкала времени, без сдвига фронтов.
    def norm2(x):
        a, b = x[:-1], x[1:]
        return np.dot(np.diff(t), (a*a + a*b + b*b)/3)
    return 100*np.sqrt(norm2(actual-expected) / norm2(expected))


def compare(reactor, row):
    values, stats = reactor.run(row)
    metrics = diagnostics(row, values, stats, reactor.m)
    metrics["split"] = row.split
    t, T, rate, heat = values[:, :4].T
    names = reactor.m.names
    c = values[:, 4:4+len(names)]
    y = c * reactor.m.mass / row.density_kg_m3
    signals = {"temperature_K": T, "heat_release_u_W_m3": heat, "dTdt_K_s": rate}
    for name in d.species:
        if name == "N2":
            continue
        if name in names:
            i = names.index(name)
            signals["Y_"+name] = y[:, i]
            signals[f"source_{name}_kg_m3_s"] = values[:, 4+len(names)+i]*reactor.m.mass[i]
        else:
            signals["Y_"+name] = np.zeros_like(t)
            signals[f"source_{name}_kg_m3_s"] = np.zeros_like(t)
    ref = reference(row, ["time_s", *signals])
    grid = np.union1d(t, ref.time_s)
    assert t[0] == ref.time_s.iloc[0] and t[-1] == ref.time_s.iloc[-1]
    for name, signal in signals.items():
        actual = np.interp(grid, t, signal)
        target = np.interp(grid, ref.time_s, ref[name])
        if name == "temperature_K":
            metrics["max_delta_K"] = abs(actual-target).max()
            actual, target = actual-T[0], target-T[0]
        metrics["L2_"+name] = relative_l2(grid, actual, target)
    targets = dict(tau=row.ignition_time_s, peak_time=row.temperature_rate_peak_time_s,
                   peak_H=row.peak_Y_H, peak_rate=ref.dTdt_K_s.max(),
                   peak_heat=ref.heat_release_u_W_m3.max(), final_p=row.final_pressure_Pa)
    for key, truth in targets.items():
        metrics["err_"+key] = 100*abs(metrics[key]/truth-1) if metrics[key] is not None else np.nan
    metrics["err_K"] = abs(T[-1]-row.final_temperature_K)
    return metrics


def validate(split, folder=model):
    reactor = Reactor(folder)
    rows = cases(split)
    chunks = []
    for start in range(0, len(rows), 64):
        group = rows[start:start+64]
        chunks.append(parallel(lambda row: compare(reactor, row), group))
        print(split, start+len(group), flush=True)
    results = pd.concat(chunks, ignore_index=True)
    results.to_csv(out / f"{split}.csv", index=False)
    return results


def gross_check(row, B, m):
    """Доля квадрата восстановленной скорости с термодинамически неверным знаком."""
    fields = ["time_s", "temperature_K"]
    fields += [f"c_{s}_mol_m3" for s in m.names]
    fields += [f"source_{s}_kg_m3_s" for s in m.names]
    ref = reference(row, fields).to_numpy()
    t, T = ref[:, 0], ref[:, 1]
    c = ref[:, 2:2+len(m.names)]
    source = ref[:, 2+len(m.names):] / m.mass
    q = source @ np.linalg.pinv(B).T
    h, _, entropy, _ = m.thermo(T)
    RT = R*T[:, None]
    log_Kc = -((h - T[:, None]*entropy) @ B)/RT + B.sum(axis=0)*np.log(P_STD/RT)
    left = np.maximum(-B, 0)
    right = np.maximum(B, 0)
    forward = np.prod(c[:, :, None]**left, axis=1)
    reverse = np.prod(c[:, :, None]**right, axis=1)*np.exp(-log_Kc)
    drive = forward - reverse
    # Игнорируем знак в пределах ошибки вычитания при равновесии.
    resolved = abs(drive) > 1e-10*(forward + reverse)
    wrong = resolved & (q*drive < 0)
    weights = np.diff(t)[:, None] / 2
    def integral(values):
        return (weights*(values[1:]+values[:-1])).sum(axis=0)
    return 100*integral(q*q*wrong)/integral(q*q)


def check_structure(rows):
    import json
    choice = json.loads((d.out / "selected.json").read_text(encoding="utf8"))
    B = np.array(choice["matrix"])
    assert choice["species"] == d.species and not (d.atoms @ B).any()
    m = Reactor(full).m
    result = pd.DataFrame([gross_check(row, B, m) for row in rows],
                          columns=choice["codes"], index=[row.experiment_id for row in rows])
    result.to_csv(out / "gross.csv")
    return result


def benchmark(rows, folder=model):
    # Меняем порядок запусков в каждой паре, чтобы уменьшить влияние прогрева.
    reactors = {"detail": Reactor(full), "reduced": Reactor(folder)}
    records = []
    for i, row in enumerate(rows):
        for name in (list(reactors) if i % 2 == 0 else list(reversed(reactors))):
            result = reactors[name].diagnostics(row)
            result["mechanism"] = name
            result["reference_tau"] = row.ignition_time_s
            records.append(result)
    frame = pd.DataFrame(records)
    frame.to_csv(out / "benchmark.csv", index=False)
    return frame


def screen(rows):
    candidates = [skeletal, [*skeletal, 12, 13], [*range(1, 12), 13], list(range(1, 14))]
    for ids in candidates:
        folder = out / f"trial{len(ids)}"
        export(folder, ids)
        reactor = Reactor(folder)
        table = parallel(lambda row: reactor.diagnostics(row, tol=1e-7), rows)
        table.to_csv(folder / "train.csv", index=False)


def reproduce():
    export(full, all_ids)
    rows = cases("train", 16)
    print("Чувствительность 19 реакций", flush=True)
    sensitivity(rows).to_csv(out / "sensitivity.csv", index=False)
    sensitivity(rows[:4], h=0.01, tol=1e-8).to_csv(out / "check.csv", index=False)
    check_structure(cases("train", 64))
    screen(rows)
    print("Множители A", calibrate(rows), flush=True)
    print(select(cases("validation", 64)), flush=True)
    chosen = out / "selected"
    benchmark(cases("test", 16), chosen)
    for split in ["test", "boundary"]:
        validate(split, chosen)


if __name__ == "__main__":
    reproduce()

