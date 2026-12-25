"""Перенос предоставленных буферов по формату chemar_dataset/legacy.py (63a81e8)."""

from collections import Counter
from pathlib import Path
import shlex

import numpy as np
import yaml

R = 8.3144
P_STD = 101325.0


def read_fields(line, size):
    fields = line.split()
    if len(fields) != size:
        raise ValueError(f"Неверное число полей: {line}")
    return fields


def number(value):
    result = float(value.upper().replace("D", "E"))
    if not np.isfinite(result):
        raise ValueError(f"Неконечное число: {value}")
    return result


def read_species(path):
    rows = iter(path.read_text(encoding="utf-8-sig").splitlines())
    count, elements = map(int, read_fields(next(rows), 2))
    if (count, elements) != (8, 2):
        raise ValueError("Ожидалась исходная H/O термобаза из восьми веществ")
    species = []
    for _ in range(count):
        code, name, mass = shlex.split(next(rows))
        atoms = dict(zip("HO", map(int, read_fields(next(rows), 2))))
        header = list(map(number, read_fields(next(rows), 3)))
        intervals = []
        for _ in range(int(next(rows))):
            values = list(map(number, read_fields(next(rows), 10)))
            intervals.append(dict(T_min=values[8], T_max=values[9],
                                  coefficients=[0.0, *header, *values[:8]]))
        species.append(dict(name=name.strip(), legacy_id=int(code),
                            molar_mass_kg_mol=number(mass) * 1e-3,
                            atoms={key: value for key, value in atoms.items() if value},
                            thermo=intervals))
    if any(row.strip() for row in rows):
        raise ValueError("Лишние записи в термобазе")
    return dict(model="Glushko_Gurvich", species=species)


def read_reactions(path, species):
    head, *rows = path.read_text(encoding="utf-8-sig").splitlines()
    if len(rows) != int(head.split()[0]) or len(rows) != 19:
        raise ValueError("Ожидалось 19 записей buferk.h2")
    names = {entry["legacy_id"]: entry["name"] for entry in species["species"]}
    reactions = []
    for id_, row in enumerate(rows, start=1):
        fields = read_fields(row.partition("<")[0], 13)
        kind, flag, *slots = map(int, fields[:8])
        if kind not in (4, 7, 8) or flag != 0:
            raise ValueError(f"Неподдерживаемый тип реакции {id_}: {kind}/{flag}")
        left, right = slots[:3], slots[3:]
        third_body = -1 in slots
        if third_body and (left.count(-1) != 1 or right.count(-1) != 1):
            raise ValueError(f"Некорректная запись M: реакция {id_}")
        reactants, products = (dict(Counter(names[i] for i in side if i not in (0, -1)))
                               for side in (left, right))
        a, n, e, first, second = map(number, fields[8:])
        reaction = dict(id=id_, legacy_type=kind, reactants=reactants, products=products,
                        reversible=True, forward=dict(A=a, n=n, activation_temperature_K=e / R),
                        legacy_activation_energy_J_mol=e, legacy_trailing_values=[first, second])
        if third_body:
            # FIMBR: Y(KM+1)=1/VM; после умножения на плотность получается sum(c_i).
            reaction["third_body"] = dict(default_efficiency=1.0, efficiencies={})
        reactions.append(reaction)
    return dict(units="SI_mol_m_s_K", source_file=path.name, reactions=reactions)


def load_mechanism(paths):
    species = yaml.safe_load(Path(paths["species"]).read_bytes())
    nitrogen, = [entry for entry in species["species"] if entry["name"] == "N2"]
    if species["model"] != "Glushko_Gurvich" or nitrogen["atoms"] != {"N": 2}:
        raise ValueError("Несовместимая термозапись N2")
    return species, read_reactions(Path(paths["legacy_reactions"]), species)


def branch_values(coefficients, temperature):
    b = np.asarray(coefficients, dtype=np.float64)
    x = np.asarray(temperature, dtype=np.float64) * 1e-4
    h = b[2] - b[3] - 1e4*b[7] - 2e4*b[6]/x + x*(1e4*b[5] + x*(1e4*b[8] + x*(2e4*b[9] + x*3e4*b[10])))
    cp = b[5] + 2*b[6]/(x*x) + x*(2*b[8] + x*(6*b[9] + x*12*b[10]))
    s = b[4] + b[5] + b[5]*np.log(x) - b[6]/(x*x) + x*(2*b[8] + x*(3*b[9] + x*4*b[10]))
    return h, s, cp


class Mechanism:
    def __init__(self, species, reactions):
        self.species = species["species"]
        self.reactions = reactions["reactions"]
        self.names = [entry["name"] for entry in self.species]
        self.mass = np.array([entry["molar_mass_kg_mol"] for entry in self.species])
        self.atoms = np.array([[entry["atoms"].get(element, 0) for element in "HON"]
                               for entry in self.species])
        self.left, self.right = (
            np.array([[reaction[side].get(name, 0) for reaction in self.reactions]
                      for name in self.names])
            for side in ("reactants", "products")
        )
        self.nu = self.right - self.left
        if np.any(self.atoms.T @ self.nu) or np.any(self.nu[self.names.index("N2")]):
            raise ValueError("Нарушен баланс элементов или инертность N2")
        self.third_body = np.array(["third_body" in r for r in self.reactions])
        self.tmin = max(entry["thermo"][0]["T_min"] for entry in self.species)
        self.tmax = min(entry["thermo"][-1]["T_max"] for entry in self.species)

    def thermo(self, temperature):
        temperature = np.atleast_1d(temperature)
        if np.any(temperature < self.tmin) or np.any(temperature > self.tmax):
            raise ValueError("Температура вне общего диапазона термобазы")
        h, s, cp = [np.empty((len(temperature), len(self.names))) for _ in range(3)]
        for index, entry in enumerate(self.species):
            low = -np.inf
            for branch in entry["thermo"]:
                high = branch["T_max"]
                mask = (temperature > low) & (temperature <= high)
                h[mask, index], s[mask, index], cp[mask, index] = branch_values(
                    branch["coefficients"], temperature[mask])
                low = high
        return h, h - R*temperature[:, None], s, cp

    def thermo_audit(self):
        joins = []
        cv = []
        for entry in self.species:
            for interval in entry["thermo"]:
                lower = max(self.tmin, interval["T_min"])
                upper = min(self.tmax, interval["T_max"])
                cv.extend(branch_values(interval["coefficients"], np.linspace(lower, upper, 401))[2] - R)
            for left, right in zip(entry["thermo"], entry["thermo"][1:]):
                temperature = right["T_min"]
                before = branch_values(left["coefficients"], temperature)
                after = branch_values(right["coefficients"], temperature)
                joins.append(dict(species=entry["name"], temperature_K=temperature,
                                  delta_h_J_mol=float(after[0] - before[0]),
                                  delta_s_J_mol_K=float(after[1] - before[1])))
        return dict(temperature_range_K=[self.tmin, self.tmax],
                    minimum_sampled_cv_J_mol_K=float(min(cv)), joins=joins)
