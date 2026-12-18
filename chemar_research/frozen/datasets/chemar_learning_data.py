"""Build compact CHEMAR profiles for the learning-curve and boundary ablation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from itertools import product
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from scipy.stats import qmc
import yaml

from chemar_independent_reference import DUPLICATE_TOLERANCE, frozen_paths, read_existing
from pilot_dissociation_fit import EquilibriumThermo
from pilot_heat_release_fit import first_passage, inputs
from chemar_dataset.analysis import ignition_time, trajectory_path
from chemar_dataset.config import PARAMETERS, composition, initial_for_run, load_yaml
from chemar_dataset.pipeline import read_plan
from chemar_dataset.storage import atomic_json, read_json, sha256


DEFAULT_ROOT = Path('output/dataset_chemar_learning_v1')
N_TRAIN = 920
N_BOUNDARY = 24
N_VALIDATE = 32
SEED = 20261229
STRICT = dict(relative_tolerance=1e-9, absolute_tolerance_mol_m3=1e-14,
              nonlinear_tolerance=1e-3, max_step_s=1e-6)
WORKER = {}


def initialise(bundle):
    global WORKER
    _, paths = frozen_paths()
    thermo = EquilibriumThermo(load_yaml(paths['species']))
    registry = read_json(paths['registry']); arr = np.load(paths['coefficients'])
    WORKER = dict(paths=paths, thermo=thermo, grid=arr['grid'], baseline=registry, root=bundle,
                  template=load_yaml(paths['initial']), log_rate=float(arr['induction_log_rate']),
                  slopes=arr['induction_slopes'], columns=['time_s', 'temperature_K', 'pressure_Pa',
                      *(f'c_{name}_mol_m3' for name in thermo.names), 'specific_internal_energy_J_kg'])


def design(root, artifacts):
    prior, archive = read_existing(artifacts, root)
    pilot_root = artifacts / 'dataset_pilot_42'
    pilot = list(read_plan(pilot_root))
    manifest = read_json(pilot_root / 'manifest.json')
    bounds = np.array([manifest['identity']['sampling']['ranges'][name]['bounds'] for name in PARAMETERS])
    low, high = bounds.T
    span = high - low
    tree = cKDTree((prior-low)/span)
    normalized = []
    groups = {}

    def available(point):
        nearest = float(tree.query(point, p=np.inf)[0]); own = min((np.max(abs(point-other)) for other in normalized), default=np.inf)
        return min(nearest, own) > DUPLICATE_TOLERANCE

    def entries(points, group, count):
        result = []
        for point in points:
            if available(point):
                normalized.append(point)
                physical = (low + span * point).tolist()
                params = dict(zip(PARAMETERS, physical))
                result.append(dict(experiment_id=len(result), split=group, parameters=params,
                                   mole_fractions=composition(physical[2])))
                if len(result) == count:
                    return result
        raise ValueError(f'Missing disjoint states for {group}')

    for group, split in (('pilot_train','train'), ('pilot_validation','validation')):
        groups[group] = [{**exp, 'group':group, 'source': (pilot_root / trajectory_path(Path(), exp)).as_posix()}
                         for exp in pilot if exp['split'] == split]
    sequence = qmc.Sobol(3, scramble=True, seed=SEED).random_base2(10)
    groups['interior'] = entries(sequence, 'interior', N_TRAIN)
    faces, edges = [], []
    for pattern in product((0., .5, 1.), repeat=3):
        free = np.flatnonzero(np.array(pattern)==.5)
        if len(free) in (1, 2):
            (faces if len(free)==2 else edges).append((np.array(pattern),free))
    boundary_rng = np.random.default_rng(SEED+1)

    def boundary_points(patterns, repeat):
        for i in range(repeat):
            for pattern, free in patterns:
                candidate = pattern.copy(); candidate[free] = boundary_rng.uniform(.07,.93,len(free)); yield candidate

    groups['boundary_train'] = entries(boundary_points(faces, 2), 'boundary_train', 12)
    extra = entries(boundary_points(edges, 1), 'boundary_train', N_BOUNDARY-12)
    groups['boundary_train'] += [{**e, 'experiment_id':e['experiment_id']+12} for e in extra]
    val = qmc.Sobol(3,scramble=True,seed=SEED+2).random_base2(6)
    groups['new_validation'] = entries(val, 'new_validation', N_VALIDATE-12)
    extra = entries(boundary_points(faces+edges[::2], 1), 'new_validation', 12)
    groups['new_validation'] += [{**e,'experiment_id':e['experiment_id']+N_VALIDATE-12} for e in extra]
    independent = read_json(artifacts / 'dataset_chemar_independent_v1/independent_design.json')
    cases = {e['experiment_id']:e for e in independent['cases']}
    # Highest front MAE within each cohort in the published, frozen evaluation.
    groups['strict_diagnostics'] = [{**cases[i],'group':'strict_diagnostics','strict':True,'retain_full':True}
                                    for i in (109,108,45,13)]
    plan = []
    retain = {'interior': {0, 103, 415, 719, 919}, 'boundary_train': {0,23}, 'new_validation': {0,31}}
    for group, rows in groups.items():
        plan.extend({**row,'group':group,'retain_full':row.get('retain_full',row['experiment_id'] in retain.get(group,set()))}
                    for row in rows)
    return dict(seed=SEED, bounds=bounds.tolist(), overlap_prior_unique=len(prior), overlap_catalogue=archive, cases=plan,
                interior_count=N_TRAIN, boundary_count=N_BOUNDARY, new_validation_count=N_VALIDATE,
                sizes=[80,200,500,1000], boundary_replacements=N_BOUNDARY)


def read_curve(path, columns, parquet=False):
    if parquet:
        table = pq.read_table(path, columns=columns, use_threads=False)
    else:
        table = arrow_csv.read_csv(path, read_options=arrow_csv.ReadOptions(use_threads=False),
                                   convert_options=arrow_csv.ConvertOptions(include_columns=columns))
    return np.column_stack([table[name].to_numpy() for name in columns])


def compact(trajectory, case):
    thermo = WORKER['thermo']; q = WORKER['grid']
    first = trajectory[0]
    temperature = trajectory[:,1]; composition_history = trajectory[:,3:11]
    if not np.isfinite(trajectory).all() or not np.all(np.diff(trajectory[:,0])>0) or trajectory[-1,0] != 1e-3:
        raise ValueError('Invalid or incomplete CHEMAR trajectory')
    t0 = first[1:2]; c0 = first[None,3:11]
    rho0 = case['parameters']['density_kg_m3']; atoms0 = c0 @ thermo.atoms
    energy = trajectory[:,-1] * rho0
    u, _ = thermo.energies(t0)
    end, _ = thermo.uv(t0, atoms0, np.sum(u*c0,axis=1))
    if abs(temperature[-1]-end[0]) > 1e-4:
        raise ValueError('Reference at 1 ms is not near its UV equilibrium')
    target = t0[0] + (end[0]-t0[0])*q
    time = np.r_[0., first_passage(trajectory,target[1:-1]),trajectory[-1,0]]
    output = np.column_stack([np.interp(time,trajectory[:,0],series) for series in trajectory[:,2:11].T])
    model_induction = float(np.exp(-WORKER['log_rate']-inputs([case])[0]@WORKER['slopes']))
    reference_ignition = ignition_time(trajectory[:,0],temperature)
    if reference_ignition is None:
        raise ValueError('The reference never reached the ignition criterion')
    return dict(q=q,time_s=time,temperature_K=target,pressure_Pa=output[:,0],concentrations=output[:,1:],
                t_uv_K=float(end[0]),t_ind_model_s=model_induction,t_ignition_s=reference_ignition,
                raw_rows=len(trajectory), minimum_concentration=float(composition_history.min()),
                relative_energy_max=float(np.max(abs(energy-energy[0]))/max(1,abs(energy[0]))),
                relative_atom_max=float(np.max(abs((composition_history@thermo.atoms)-atoms0)/np.maximum(1,abs(atoms0)))),
                relative_eos_max=float(np.max(abs(trajectory[:,2]/(8.3144*temperature*composition_history.sum(1))-1))))


def process(case):
    root=WORKER['root']; group=case['group']; key=case['experiment_id']; folder=root/'compact'/group
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f'{key:04}.npz'; meta=dest.with_suffix('.json')
    settings=copy.deepcopy(WORKER['template'])
    if case.get('strict'):
        settings['solver'].update(STRICT)
    settings['solver'].update(case.get('solver_overrides', {}))
    stride = case.get('save_every', 1)
    if dest.exists() and meta.exists():
        info=read_json(meta)
        if (info['parameters'], info['solver'], info.get('save_every', 1)) != (case['parameters'], settings['solver'], stride):
            raise ValueError(f'Existing compact output does not match the requested case: {group}/{key}')
        if info['sha256']==sha256(dest):
            return info
    elapsed=0.
    read_time=0.
    if 'source' in case:
        raw=read_curve(Path(case['source']), WORKER['columns'], parquet=True)
    else:
        scratch=(root/'scratch').resolve(); scratch.mkdir(exist_ok=True)
        if scratch.parent != root.resolve():
            raise ValueError('The worker scratch path escaped the output directory')
        with TemporaryDirectory(prefix=f'{group}-{key:04}-',dir=scratch) as temporary:
            directory=Path(temporary)
            shutil.copy2(WORKER['paths']['species'],directory/'species.yaml')
            shutil.copy2(WORKER['paths']['reactions'],directory/'reactions.yaml')
            initial=initial_for_run(settings,case)
            initial['output']['save_every']=stride
            (directory/'initial.yaml').write_text(yaml.safe_dump(initial,sort_keys=False),encoding='utf-8')
            start=perf_counter()
            result=subprocess.run([str(WORKER['paths']['solver'].resolve()),'.'],cwd=directory,
                                  capture_output=True,timeout=180)
            elapsed=perf_counter()-start
            if result.returncode:
                raise RuntimeError(result.stderr.decode('utf-8',errors='replace'))
            started=perf_counter()
            raw=read_curve(directory/'trajectory.csv',WORKER['columns'])
            read_time=perf_counter()-started
    emit_time=0.
    if case.get('benchmark'):
        shared_grid=np.linspace(0,1e-3,2049)
        shared=root/'benchmark'; shared.mkdir(exist_ok=True)
        started=perf_counter()
        sampled=np.column_stack((shared_grid,*(np.interp(shared_grid,raw[:,0],col) for col in raw[:,1:11].T)))
        np.savetxt(shared/f'{key:04}_chemar.csv',sampled,fmt='%.16e',delimiter=',',header=','.join(WORKER['columns'][:11]),comments='')
        emit_time=perf_counter()-started
    data=compact(raw,case)
    number={k:v for k,v in data.items() if np.ndim(v)==0}
    if max(number['relative_energy_max'],number['relative_atom_max'],number['relative_eos_max'])>1e-8 or number['minimum_concentration']<0:
        raise ValueError(f'Physical check failed for {group}/{key}: {number}')
    temporary=dest.with_suffix('.tmp.npz')
    np.savez_compressed(temporary,**data); temporary.replace(dest)
    if case['retain_full']:
        full=root/'full_diagnostics'/group;full.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(full/f'{key:04}.npz',raw=raw,columns=WORKER['columns'])
    if case.get('retain_front'):
        profiles=root/'reference_profiles'; profiles.mkdir(exist_ok=True)
        rise=float(data['t_uv_K'])-raw[0,1]
        start,end=first_passage(raw,raw[0,1]+np.array([.001,.99999])*rise)
        times=np.unique(np.r_[np.linspace(0,start,129),np.linspace(start,end,2049),1e-3,data['time_s']])
        values=np.column_stack((times,*(np.interp(times,raw[:,0],col) for col in raw[:,1:11].T)))
        np.savez_compressed(profiles/f'{key:04}.npz',trajectory=values)
    info=dict(group=group,experiment_id=key,solver_s=elapsed,parameters=case['parameters'],
              solver=settings['solver'],save_every=stride,common_read_s=read_time,common_export_s=emit_time,
              sha256=sha256(dest),**number)
    atomic_json(meta,info)
    return info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--phase',choices=('training','strict','nominal','all'),default='all')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    plan=args.output/'plan.json'
    if not plan.exists():
        spec=design(args.output,Path('output'))
        disk=shutil.disk_usage(args.output)
        spec['disk_preflight_free_bytes']=disk.free
        if disk.free<2*1024**3:
            raise OSError('Insufficient space for six raw solver files and retained diagnostics')
        atomic_json(plan,spec)
    spec=read_json(plan)
    if args.phase=='nominal':
        selected=[{**case,'group':'nominal_diagnostics','strict':False} for case in spec['cases']
                  if case['group']=='strict_diagnostics']
    else:
        categories={'strict_diagnostics'} if args.phase=='strict' else {c['group'] for c in spec['cases'] if c['group']!='strict_diagnostics' or args.phase=='all'}
        selected=[case for case in spec['cases'] if case['group'] in categories]
    print(f'Free at preflight: {spec["disk_preflight_free_bytes"]/1e9:.1f} GB; {len(selected)} requested records',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialise,initargs=(args.output,)) as pool:
        results=[]
        for index,item in enumerate(pool.map(process,selected),1):
            results.append(item)
            if index%50==0 or index==len(selected): print(f'{index}/{len(selected)} compact records ready',flush=True)
    atomic_json(args.output/f'summary_{args.phase}.json',dict(records=results,ready=len(results),
                     solver_seconds=sum(r['solver_s'] for r in results),stored_compact_bytes=sum(p.stat().st_size for p in (args.output/'compact').glob('*/*.npz'))))


if __name__=='__main__':
    main()
