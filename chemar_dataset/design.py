"""Воспроизводимый план Соболя и геометрическая граница области."""

from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import qmc
import yaml

AXES = ("temperature_K", "density_kg_m3", "phi", "x_N2")


def configuration(path):
    cfg = yaml.safe_load(path.read_bytes())
    for key, value in cfg["inputs"].items():
        cfg["inputs"][key] = str((path.parent / value).resolve(strict=True))
    limits = np.array([cfg["sampling"]["bounds"][axis] for axis in AXES], dtype=float)
    if limits.shape != (4, 2) or not np.isfinite(limits).all() or np.any(limits[:, 1] <= limits[:, 0]):
        raise ValueError("Ожидались четыре непустых конечных диапазона")
    if np.min(limits[:3]) <= 0 or not 0 <= limits[3, 0] < limits[3, 1] < 1:
        raise ValueError("Недопустимый физический диапазон")
    integration = cfg["integration"]
    if not 0 < integration["time_end_s"] <= integration["maximum_time_s"] or integration["extension_factor"] <= 1:
        raise ValueError("Некорректный горизонт или множитель продолжения")
    return cfg


def sobol_points(size, seed, limits):
    if type(size) is not int or size < 1 or size & (size - 1):
        raise ValueError("Размер выборки Соболя должен быть степенью двух")
    unit = qmc.Sobol(d=4, scramble=True, seed=seed).random_base2(size.bit_length() - 1)
    return qmc.scale(unit, limits[:, 0], limits[:, 1])


def grid(limits, axis_size, corners=False):
    if axis_size < 2:
        raise ValueError("На каждой оси нужны хотя бы две точки")
    axes = [np.linspace(lo, hi, axis_size) for lo, hi in limits]
    for index in product(range(axis_size), repeat=4):
        boundary = [i in (0, axis_size - 1) for i in index]
        if (all if corners else any)(boundary):
            yield tuple(axis[i] for axis, i in zip(axes, index))


def mole_fractions(phi, nitrogen):
    oxygen = (1 - nitrogen) / (1 + 2*phi)
    return {"H2": 2*phi*oxygen, "O2": oxygen, "N2": nitrogen}


def design(cfg):
    settings = cfg["sampling"]
    limits = np.array([settings["bounds"][axis] for axis in AXES], dtype=float)
    sizes, seeds = settings["sizes"], settings["seeds"]
    if len(set(seeds.values())) != len(seeds.values()):
        raise ValueError("Seed выборок должны различаться")
    if sizes["pilot"] > sizes["train"] or sizes["pilot"] not in settings["train_prefixes"]:
        raise ValueError("Пилот должен быть одним из префиксов train")
    if any(type(n) is not int or n < 1 or n & (n - 1) or n > sizes["train"]
           for n in settings["train_prefixes"]):
        raise ValueError("Недопустимые префиксы train")

    def rows(split, points, tag=None):
        records = []
        for index, point in enumerate(points, start=1):
            record = dict(zip(AXES, map(float, point)))
            record.update(experiment_id=f"{tag or split}-{index:05d}", split=split,
                          split_index=index, control=tag,
                          pilot=split == "train" and index <= sizes["pilot"])
            records.append(record)
        return records

    records = []
    for name in ("train", "validation", "test"):
        records.extend(rows(name, sobol_points(sizes[name], seeds[name], limits)))
    records.extend(rows("boundary", grid(limits, settings["boundary_axis_size"])))
    points = [tuple(row[name] for name in AXES) for row in records]
    if len(set(points)) != len(points):
        raise ValueError("Обнаружены совпадающие начальные состояния")

    controls = settings["controls"]
    for dim, axis in enumerate(AXES):
        fixed = sobol_points(controls["size"], seeds["controls"] + dim, limits)
        fixed[:, dim] = controls[f"fixed_{axis}"]
        records.extend(rows("controls", fixed, f"fixed_{axis}"))
    zero = sobol_points(controls["size"], seeds["controls"] + 4, limits)
    zero[:, 3] = 0
    records.extend(rows("controls", zero, "no_nitrogen"))
    air = sobol_points(controls["size"], seeds["controls"] + 5, limits)
    air_n = controls["air_nitrogen_to_oxygen"]
    air[:, 3] = air_n / (1 + 2*air[:, 2] + air_n)
    records.extend(rows("controls", air, "hydrogen_air"))
    return records


def convergence_states(cfg, records):
    selected = [r for r in records if r["split"] == "train"][:cfg["convergence"]["train_states"]]
    if cfg["convergence"]["corners"]:
        bounds = np.array([cfg["sampling"]["bounds"][axis] for axis in AXES])
        corners = set(grid(bounds, 2, corners=True))
        selected += [r for r in records if r["split"] == "boundary"
                     and tuple(r[axis] for axis in AXES) in corners]
    return selected
