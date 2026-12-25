"""Локальные моды и проверка квазистационарности вдоль траекторий CHEMAR."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

import chem_data as d

sys.path.insert(0, str(d.repo))
from chemar_dataset.mechanism import Mechanism, P_STD, R

m = Mechanism(*(yaml.safe_load((d.meta / f"{name}.yaml").read_bytes())
                for name in ("species", "reactions")))
assert m.names == d.species
U, singular, _ = np.linalg.svd(m.nu, full_matrices=False)
rank = np.linalg.matrix_rank(m.nu)
Q = U[:, :rank]
candidates = ["H", "O", "OH", "HO2", "H2O2"]
indices = [m.names.index(name) for name in candidates]
parameters = [r["forward"] for r in m.reactions]
A, n, Ta = (np.array([a[key] for a in parameters])
            for key in ("A", "n", "activation_temperature_K"))
eff = np.array([[r["third_body"]["efficiencies"].get(name, r["third_body"]["default_efficiency"])
                 if "third_body" in r else 0. for r in m.reactions] for name in m.names])


def product(c, powers):
    return np.prod(c[:, :, None]**powers, axis=1)


def product_gradient(c, powers):
    # Вычисляем произведения без деления на концентрации, включая c_i = 0.
    gradient = np.zeros((len(c), len(m.reactions), len(m.names)))
    for i, j in zip(*np.nonzero(powers)):
        reduced = powers[:, j].copy()
        reduced[i] -= 1
        gradient[:, j, i] = powers[i, j]*np.prod(c**reduced, axis=1)
    return gradient


def rates(c, temperature, jacobian=False):
    h, u, entropy, cp = m.thermo(temperature)
    T = temperature[:, None]
    cv = np.sum(c*(cp - R), axis=1)
    kf = A*T**n*np.exp(-Ta/T)
    logK = -(h-T*entropy) @ m.nu/(R*T) + m.nu.sum(axis=0)*np.log(P_STD/(R*T))
    kr = kf*np.exp(-logK)
    f = kf*product(c, m.left)
    b = kr*product(c, m.right)
    M = c @ eff + (~m.third_body)
    net = (f-b)*M
    source = net @ m.nu.T
    if not jacobian:
        return source

    gradient = kf[:, :, None]*product_gradient(c, m.left)
    gradient -= kr[:, :, None]*product_gradient(c, m.right)
    J_T = M[:, :, None]*gradient + (f-b)[:, :, None]*eff.T
    dlogkf = n/T + Ta/T**2
    dlogkr = dlogkf - (u @ m.nu)/(R*T**2)
    drdT = M*(f*dlogkf - b*dlogkr)
    dTdc = -u/cv[:, None]
    J_energy = m.nu @ (J_T + drdT[:, :, None]*dTdc[:, None, :])
    turnover = ((f+b)*M) @ abs(m.nu).T
    Tdot = -np.sum(source*u, axis=1)/cv
    return source, J_energy, turnover, Tdot


def state_at_energy(c, guess, energy):
    """Восстанавливаем T из заданной объёмной внутренней энергии."""
    T = guess.copy()
    for _ in range(12):
        _, u, _, cp = m.thermo(T)
        error = np.sum(c*u, axis=1)-energy
        correction = error/np.sum(c*(cp-R), axis=1)
        T -= correction
        if np.max(abs(correction)) < 1e-9:
            return T
    raise RuntimeError("Не сошлось восстановление T при постоянной энергии")


def spectrum(J):
    reduced = Q.T @ J @ Q
    lam, right = np.linalg.eig(reduced)
    # Порядок по модулю вещественной части. Знак сохраняем отдельно.
    order = np.argsort(-abs(lam.real), axis=1)
    lam = np.take_along_axis(lam, order, axis=1)
    right = np.take_along_axis(right, order[:, None, :], axis=2)
    condition = np.linalg.cond(right)
    # Левые строки двойственны правым столбцам. Здесь нет сопряжения V^{-1}.
    left = np.linalg.inv(right)
    v = Q @ right
    w = left @ Q.T
    participation = abs(v * w.transpose(0, 2, 1))
    participation /= participation.sum(axis=1, keepdims=True)
    tolerance = 1e-10*np.max(abs(lam), axis=1, keepdims=True)
    resolved = abs(lam.real) > tolerance
    tau = np.divide(1., abs(lam.real), out=np.full(lam.shape, np.nan), where=resolved)
    sign = np.where(resolved, np.sign(lam.real), 0).astype(int)
    gap = abs(lam.real[:, :-1])/np.maximum(abs(lam.real[:, 1:]), tolerance)
    residual = reduced @ right - right*lam[:, None, :]
    err = np.linalg.norm(residual, axis=(1, 2))/np.linalg.norm(reduced, axis=(1, 2))
    return lam, tau, sign, gap, participation, condition, err


def directions():
    # При изменении одного радикала компенсируем H и O через H2 и O2.
    D = np.eye(len(m.names))[:, indices]
    D[m.names.index("H2")] -= m.atoms[indices, 0]/2
    D[m.names.index("O2")] -= m.atoms[indices, 1]/2
    np.testing.assert_array_equal(m.atoms.T @ D, 0)
    return D


def qss(c, T, source, J, turnover, Tdot):
    D = directions()
    _, u, _, _ = m.thermo(T)
    energy = np.sum(c*u, axis=1)
    answer = {}
    for j, name, direction in zip(indices, candidates, D.T):
        active = c[:, j] >= 1e-9
        balance = np.divide(abs(source[:, j]), turnover[:, j],
                            out=np.full(len(c), np.nan), where=turnover[:, j] > 0)
        slope = J[:, j] @ direction
        # Удерживаем исходную энергию. В верхней точке ограничиваем шаг запасом H2/O2.
        consumes = direction < 0
        available = np.min(c[:, consumes]/-direction[consumes], axis=1)
        minus = -0.1*c[:, j]
        plus = np.minimum(0.1*c[:, j], available)
        lower = c + minus[:, None]*direction
        upper = c + plus[:, None]*direction
        s_lower = rates(lower, state_at_energy(lower, T, energy))[:, j]
        s_upper = rates(upper, state_at_energy(upper, T, energy))[:, j]
        # Для устойчивого корня предполагаем переход от образования к расходу.
        nearby = (s_lower >= 0) & (s_upper <= 0) & (plus > minus)
        # Сравниваем с наблюдаемым дрейфом оставшихся веществ и температуры.
        keep = np.arange(c.shape[1]) != j
        c_norm = np.linalg.norm(c[:, keep], axis=1)
        flow_norm = np.linalg.norm(source[:, keep], axis=1)
        drift = np.maximum(flow_norm/c_norm, abs(Tdot)/T)
        ratio = np.divide(drift, -slope, out=np.full(len(c), np.nan), where=slope < 0)
        passes = active & (balance <= 0.1) & nearby & (ratio <= 0.1)
        for key, x in [("active", active), ("balance", balance), ("stable", slope < 0),
                       ("nearby", nearby), ("ratio", ratio), ("pass", passes)]:
            answer[f"{name}_{key}"] = x
    return answer


def read(row):
    file = d.root / "trajectories" / row.split / (row.experiment_id + ".parquet")
    cols = ["time_s", "temperature_K", *[f"c_{s}_mol_m3" for s in m.names],
            *[f"source_{s}_kg_m3_s" for s in m.names]]
    return pq.ParquetFile(file).read(cols, use_threads=False).to_pandas()


def sample(t, cuts, count):
    # Равномерно по физическому времени внутри фазы; берём ближайший сохранённый узел.
    ids, phases = [], []
    for i, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        section = np.flatnonzero((t >= lo) & ((t < hi) if i < 2 else (t <= hi)))
        assert len(section) > 1
        times = lo + (hi-lo)*(np.arange(count)+0.5)/count
        after = np.searchsorted(t[section], times).clip(1, len(section)-1)
        earlier = abs(t[section[after-1]]-times) < abs(t[section[after]]-times)
        ids.extend(section[after-earlier])
        phases.extend([i]*count)
    return np.array(ids), np.array(phases)


def analyze(row, count=16, full=False):
    data = read(row)
    t = data.time_s.to_numpy()
    cuts = [t[0], row.progress_10_s, row.progress_90_s, t[-1]]
    idx, phase = sample(t, cuts, count)
    if full:
        idx = np.arange(len(t))
        phase = np.searchsorted(cuts[1:3], t, side="right")
    data = data.iloc[idx]
    T, c = data.iloc[:, 1].to_numpy(), data.iloc[:, 2:11].to_numpy()
    reference = data.iloc[:, 11:].to_numpy()/m.mass
    s, J, turnover, Tdot = rates(c, T, jacobian=True)
    assert np.max(abs(s-reference)) < 1e-9*np.max(abs(reference)), row.experiment_id
    lam, tau, sign, gap, p, cond, residual = spectrum(J)
    assert residual.max() < 1e-12
    record = dict(experiment_id=row.experiment_id, split=row.split, phase=phase,
                  time_s=t[idx], temperature_K=T, positive=(sign > 0).sum(axis=1),
                  neutral=(sign == 0).sum(axis=1), complex=(abs(lam.imag) > 1e-10*abs(lam)).any(axis=1),
                  cond=cond, fast2_stable=(sign[:, :2] < 0).all(axis=1))
    for i in range(rank):
        record[f"tau{i+1}"] = tau[:, i]
        record[f"real{i+1}"] = lam[:, i].real
        record[f"imag{i+1}"] = lam[:, i].imag
    for i in range(rank-1):
        record[f"gap{i+1}"] = gap[:, i]
    for j, name in enumerate(m.names):
        record[f"fast_{name}"] = p[:, j, :2].mean(axis=1)
        record[f"slow_{name}"] = p[:, j, -2:].mean(axis=1)
    record.update(qss(c, T, s, J, turnover, Tdot))
    return pd.DataFrame(record)


def finite_difference(row):
    data = read(row)
    idx, _ = sample(data.time_s.to_numpy(),
                    [0., row.progress_10_s, row.progress_90_s, data.time_s.iloc[-1]], 2)
    T = data.iloc[idx, 1].to_numpy()
    c = data.iloc[idx, 2:11].to_numpy()
    _, u, _, _ = m.thermo(T)
    E = np.sum(c*u, axis=1)
    _, J, _, _ = rates(c, T, jacobian=True)
    # Проверяем допустимые возмущения по пяти промежуточным веществам.
    # Для центральной разности оставляем только физически допустимые пары.
    D = directions()
    steps = [1e-5, 1e-6, 1e-7]
    rows = []
    for step in steps:
        errors = []
        for direction in D.T:
            plus = c + step*direction
            minus = c - step*direction
            valid = (plus >= 0).all(axis=1) & (minus >= 0).all(axis=1)
            if not valid.any():
                continue
            f = rates(plus[valid], state_at_energy(plus[valid], T[valid], E[valid]))
            b = rates(minus[valid], state_at_energy(minus[valid], T[valid], E[valid]))
            exact = J[valid] @ direction
            errors.extend(np.linalg.norm((f-b)/(2*step)-exact, axis=1)/
                          np.linalg.norm(exact, axis=1))
        rows.append((step, len(errors), max(errors)))
    conservation = np.max(abs(m.atoms.T @ J))/np.max(abs(J))
    return rows, conservation


def collect(rows, count=16):
    """Обрабатываем по одному файлу и оставляем только компактные диагностические строки."""
    records = []
    for i, row in enumerate(rows.itertuples(), 1):
        records.append(analyze(row, count))
        if i % 500 == 0 or i == len(rows):
            print(f"{i} / {len(rows)}", flush=True)
    return pd.concat(records, ignore_index=True)


def confirm_roots(row, count=16):
    """На прошедших состояниях явно решаем скалярное условие s_i=0."""
    data = read(row)
    t = data.time_s.to_numpy()
    idx, phase = sample(t, [0., row.progress_10_s, row.progress_90_s, t[-1]], count)
    T = data.iloc[idx, 1].to_numpy()
    c = data.iloc[idx, 2:11].to_numpy()
    _, u, _, _ = m.thermo(T)
    energy = np.sum(c*u, axis=1)
    source, J, turnover, Tdot = rates(c, T, jacobian=True)
    flags = qss(c, T, source, J, turnover, Tdot)
    result = []
    for j, name, direction in zip(indices, candidates, directions().T):
        mask = flags[f"{name}_pass"]
        if not mask.any():
            continue
        base = c[mask]
        guess = T[mask]
        E = energy[mask]
        consumes = direction < 0
        available = np.min(base[:, consumes]/-direction[consumes], axis=1)
        low = -0.1*base[:, j]
        high = np.minimum(0.1*base[:, j], available)
        for _ in range(48):
            mid = (low+high)/2
            state = base + mid[:, None]*direction
            temp = state_at_energy(state, guess, E)
            positive = rates(state, temp)[:, j] > 0
            low = np.where(positive, mid, low)
            high = np.where(positive, high, mid)
        # При машинном округлении выбираем узел с минимальной невязкой.
        shifts = np.stack([low, high, np.zeros_like(low)], axis=1)
        errors = []
        for shift in shifts.T:
            trial = base + shift[:, None]*direction
            thermal = state_at_energy(trial, guess, E)
            errors.append(abs(rates(trial, thermal)[:, j]))
        mid = shifts[np.arange(len(base)), np.argmin(errors, axis=0)]
        state = base + mid[:, None]*direction
        temp = state_at_energy(state, guess, E)
        s0 = source[mask]
        s1, J1, flow1, _ = rates(state, temp, jacobian=True)
        root_residual = abs(s1[:, j])/flow1[:, j]
        relative_shift = abs(mid)/base[:, j]
        active = np.arange(base.shape[1]) != j
        shift = np.linalg.norm((s1-s0)[:, active], axis=1)
        reference = np.linalg.norm(s0[:, active], axis=1)
        change = np.divide(shift, reference, out=np.full_like(shift, np.nan), where=reference > 0)
        result.append(pd.DataFrame(dict(experiment_id=row.experiment_id, phase=phase[mask], species=name,
            residual=root_residual, stable=(J1[:, j] @ direction < 0), dc=relative_shift,
            other_source_change=change, other_source_absolute=shift, dT=abs(temp-guess))))
    return pd.concat(result, ignore_index=True)
