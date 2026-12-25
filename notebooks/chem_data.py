"""Чтение CHEMAR и интегрирование по стадиям без изменения файлов raw."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

repo = Path(__file__).resolve().parents[1]
root = repo / "datasets/raw/hydrogen_oxygen_nitrogen_v1_calibrated"
out = repo / "output/stoichiometry"
out.mkdir(parents=True, exist_ok=True)
meta = root / "metadata"
info = json.loads((meta / "stoichiometry.json").read_text(encoding="utf8"))
species = info["species"]
elements = info["elements"]
nu = np.array(info["stoichiometric_matrix"], dtype=int)
atoms = np.array(info["atom_matrix"]).T
reactions = yaml.safe_load((meta / "reactions.yaml").read_bytes())["reactions"]
assert [r["id"] for r in reactions] == info["reaction_ids"]
labels = [f"R{r['id']}" for r in reactions]
thermo = {s["name"]: s for s in yaml.safe_load((meta / "species.yaml").read_bytes())["species"]}
mass = np.array([thermo[s]["molar_mass_kg_mol"] for s in species])
phases = ["Индукция", "Фронт", "Релаксация"]
splits = ["train", "validation", "test", "boundary"]


def side(counts):
    return " + ".join((str(n) if n > 1 else "") + s for s, n in counts.items() if n > 0)


def equation(v):
    """Сокращённая запись нетто-превращения без третьих тел."""
    return side(dict(zip(species, -v))) + " ⇌ " + side(dict(zip(species, v)))


def detailed(r):
    m = " + M" if "third_body" in r else ""
    return side(r["reactants"]) + m + " ⇌ " + side(r["products"]) + m


def index():
    fields = ["experiment_id", "split", "status", "temperature_K", "p0_Pa", "phi", "x_N2"]
    table = pd.read_parquet(root / "experiments.parquet", columns=fields)
    table = table[table.split.isin(splits)]
    times = ["experiment_id", "progress_10_s", "progress_90_s"]
    diag = pd.read_parquet(root / "diagnostics.parquet", columns=times)
    rows = table.merge(diag, on="experiment_id", how="left", validate="one_to_one")
    assert rows.split.value_counts().reindex(splits).tolist() == [2048, 512, 512, 544]
    assert rows.status.eq("ok").all() and not rows[times].isna().any().any()
    return rows


def read_case(row):
    path = Path(row.split) / (row.experiment_id + ".parquet")
    keys = ["experiment_id", "point_id"]
    sources = [f"source_{s}_kg_m3_s" for s in species]
    rates = [f"reaction_{j}_net_mol_m3_s" for j in info["reaction_ids"]]
    tr = pq.ParquetFile(root / "trajectories" / path).read(keys + ["time_s"] + sources, use_threads=False)
    rr = pq.ParquetFile(root / "reaction_rates" / path).read(keys + rates, use_threads=False)
    assert tr.select(keys).equals(rr.select(keys)), path
    assert tr["experiment_id"].unique().to_pylist() == [row.experiment_id], path
    t = tr["time_s"].to_numpy()
    s = np.column_stack([tr[c].to_numpy() for c in sources]) / mass
    r = np.column_stack([rr[c].to_numpy() for c in rates])
    assert np.isfinite(t).all() and (np.diff(t) > 0).all(), path
    assert np.isfinite(s).all() and np.isfinite(r).all(), path
    assert (s[:, species.index("N2")] == 0).all(), path
    return t, s, r


def segment(t, x, a, b):
    """Добавляем границы только в оперативной памяти, без экстраполяции."""
    inside = (t > a) & (t < b)
    left = [np.interp(a, t, col) for col in x.T]
    right = [np.interp(b, t, col) for col in x.T]
    return np.r_[a, t[inside], b], np.vstack([left, x[inside], right])


def weighted(t, x):
    """Для линейных отрезков W.T @ W = интеграл x xᵀ dt."""
    h = np.sqrt(np.diff(t))[:, None]
    return np.vstack([h * (x[1:] + x[:-1]) / 2, h * np.diff(x, axis=0) / np.sqrt(12)])


def turnover(t, r):
    """Интегралы положительной и отрицательной частей net с точным переходом через 0."""
    a, b = r[:-1], r[1:]
    h = np.diff(t)[:, None]
    cross = a * b < 0
    # При смене знака основание треугольника занимает только часть шага.
    def positive(x, y):
        height = np.maximum(x, 0) + np.maximum(y, 0)
        area = h * height / 2
        area[cross] *= height[cross] / (abs(x[cross]) + abs(y[cross]))
        return area.sum(axis=0)
    return np.stack([positive(a, b), positive(-a, -b)])


def summarize(row):
    t, s, r = read_case(row)
    err = np.max(abs(s - r @ nu.T)) / np.max(abs(s))
    assert err < 1e-10, row.experiment_id
    bounds = [t[0], row.progress_10_s, row.progress_90_s, t[-1]]
    assert min(np.diff(bounds)) > 0, row.experiment_id
    flow, source_qr, rate_qr = [], [], []
    signals = np.column_stack([s, r])
    for a, b in zip(bounds, bounds[1:]):
        time, data = segment(t, signals, a, b)
        rates = data[:, len(species):]
        flow.append(turnover(time, rates))
        w = weighted(time, data)
        source_qr.append(np.linalg.qr(w[:, :len(species)], mode="r"))
        rate_qr.append(np.linalg.qr(w[:, len(species):], mode="r"))
    return flow, source_qr, rate_qr, np.diff(bounds), err


def collect(rows):
    records = []
    for i, row in enumerate(rows.itertuples(), 1):
        records.append(summarize(row))
        if i % 1000 == 0 or i == len(rows):
            print(f"Обработано {i} из {len(rows)}")
    flow, source, rate, duration, error = map(np.array, zip(*records))
    np.savez(out / "stages.npz", ids=rows.experiment_id.to_numpy(dtype=str),
             flow=flow, source=source, rate=rate, duration=duration, error=error, nu=nu, mass=mass)


def load(rows):
    with np.load(out / "stages.npz") as data:
        assert np.array_equal(rows.experiment_id, data["ids"])
        assert np.array_equal(nu, data["nu"]) and np.array_equal(mass, data["mass"])
        return dict(data)

