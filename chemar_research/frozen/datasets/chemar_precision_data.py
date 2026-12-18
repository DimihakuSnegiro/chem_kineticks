"""Paired CHEMAR training sets and a common stricter independent reference."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import shutil

from chemar_learning_data import initialise, process
from chemar_dataset.config import PARAMETERS
from chemar_dataset.storage import atomic_json, read_json, sha256


ROOT=Path('output/dataset_chemar_precision_v1')
LEARNING=Path('output/dataset_chemar_learning_v1')
HOLDOUT=Path('output/dataset_chemar_independent_v1')
LEVELS={'D1':(1e-6,1e-11,1),'D2':(1e-7,1e-12,2),
        'D3':(1e-8,1e-13,6),'D4':(1e-9,1e-14,16)}
BENCHMARK_IDS=(0,14,42,57,85,99)
CHECK_IDS=(0,109)


def settings(name):
    rtol,atol,stride=LEVELS[name]
    return dict(relative_tolerance=rtol,absolute_tolerance_mol_m3=atol,
                nonlinear_tolerance=1e-3,max_step_s=1e-6),stride


def case_for(row,group,name,*,id=None,stride=None,full=False,front=False,benchmark=False):
    tolerances,native_stride=settings(name)
    return dict(experiment_id=row['experiment_id'] if id is None else id,group=group,split=row['split'],
                parameters=row['parameters'],mole_fractions=row['mole_fractions'],solver_overrides=tolerances,
                save_every=native_stride if stride is None else stride,retain_full=full,retain_front=front,
                benchmark=benchmark)


def state(case):
    return tuple(case['parameters'][key] for key in PARAMETERS)


def build_plan(root):
    learning_path=LEARNING/'plan.json'; test_path=HOLDOUT/'independent_design.json'
    archived=read_json(learning_path)['cases']
    original=[row for row in archived if row['group']=='pilot_train']
    interior=[row for row in archived if row['group']=='interior'][:96]
    boundary=[row for row in archived if row['group']=='boundary_train']
    train=original+interior+boundary
    independent=read_json(test_path)['cases']
    if len(train)!=200 or len({state(row) for row in train})!=200 or len(independent)!=118 or set(map(state,train))&set(map(state,independent)):
        raise ValueError('The paired training design and independent reference do not match the frozen plans')
    tagged=[dict(original_group=case['group'],original_id=case['experiment_id'],case=case) for case in train]
    training={name:[case_for(row,name,name,id=i) for i,row in enumerate(train)] for name in LEVELS}
    test=[]
    for row in independent:
        benchmark=row['experiment_id'] in BENCHMARK_IDS
        selected=case_for(row,'reference','D4',stride=1 if benchmark else None,
                          front=True,full=benchmark,benchmark=benchmark)
        selected['cohort']=row['group']; test.append(selected)
    checks=[]
    # Pair each stride with a full-output run of a Sobol interior point and a cold edge point.
    for name in ('D2','D3','D4'):
        for id in CHECK_IDS:
            row=independent[id]
            checks.extend((case_for(row,f'{name}_cadence_full',name,stride=1,full=True),
                           case_for(row,f'{name}_cadence_sparse',name,full=True)))
    free=shutil.disk_usage(root).free
    if free < 3*1024**3:
        raise OSError('Not enough free space for the known concurrent temporary CSVs')
    return dict(train_sources=tagged,training=training,reference=test,cadence_checks=checks,free_bytes_before=free,
                levels={name:dict(settings=settings(name)[0],save_every=settings(name)[1]) for name in LEVELS},
                learning_plan_sha256=sha256(learning_path),independent_design_sha256=sha256(test_path),
                train_size=200,holdout_size=118,benchmark_ids=list(BENCHMARK_IDS))


def execute(root, jobs, workers, phase):
    complete=[]; totals=Counter(j['group'] for j in jobs); counts=Counter()
    with ProcessPoolExecutor(max_workers=workers,initializer=initialise,initargs=(root,)) as pool:
        pending={pool.submit(process,case):case for case in jobs}
        errors=[]
        for future in as_completed(pending):
            case=pending[future]
            try:
                item=future.result()
            except Exception as error:
                errors.append(dict(group=case['group'],id=case['experiment_id'],error=str(error)))
                print(f"{case['group']}/{case['experiment_id']}: {error}",flush=True)
                continue
            complete.append(item);counts[case['group']]+=1
            if len(complete)%20==0 or len(complete)==len(jobs):
                print(f'{phase} {len(complete)}/{len(jobs)} '+', '.join(f'{k}={counts[k]}/{totals[k]}' for k in totals),flush=True)
                atomic_json(root/f'progress_{phase}.json',dict(done=dict(counts),planned=dict(totals),errors=errors))
    atomic_json(root/f'run_{phase}.json',dict(records=sorted(complete,key=lambda r:(r['group'],r['experiment_id'])),errors=errors))
    if errors:
        raise RuntimeError(f'{len(errors)} failed jobs in {phase}; rerun uses existing checked compact results')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--phase',choices=('all','data','timing'),default='all')
    args=parser.parse_args();root=args.root
    if args.workers<1: parser.error('--workers must be positive')
    root.mkdir(parents=True,exist_ok=True)
    path=root/'plan.json'
    if not path.exists(): atomic_json(path,build_plan(root))
    plan=read_json(path)
    if (plan['learning_plan_sha256'],plan['independent_design_sha256']) != (
            sha256(LEARNING/'plan.json'),sha256(HOLDOUT/'independent_design.json')):
        raise ValueError('The archived training or independent validation plan changed')
    print(f'Preflight {plan["free_bytes_before"]/1e9:.1f} GB; 4 by 200 training and 118 independent reference cases',flush=True)
    # Finish the two cheaper levels first, then share workers between the strict training and test cases.
    if args.phase in ('all','data'):
        execute(root,plan['training']['D1']+plan['training']['D2']+plan['training']['D3'],args.workers,'d1_d3')
        refs=[r for r in plan['reference'] if not r['benchmark']]
        tail=[]
        for i,row in enumerate(plan['training']['D4']):
            tail.append(row)
            if i<len(refs): tail.append(refs[i])
        execute(root,tail+plan['cadence_checks'],args.workers,'d4_reference')
    if args.phase in ('all','timing'):
        execute(root,[r for r in plan['reference'] if r['benchmark']],1,'serial_benchmark')
    phases=('d1_d3','d4_reference','serial_benchmark')
    if all(path.exists() and not read_json(path)['errors'] for path in (root/f'run_{phase}.json' for phase in phases)):
        atomic_json(root/'generation_done.json',dict(phase_files=['run_d1_d3.json','run_d4_reference.json','run_serial_benchmark.json'],
                                                    free_bytes_after=shutil.disk_usage(root).free))


if __name__=='__main__':
    main()
