"""Fit and compare polynomial, RBF and MLP clocks and species profiles."""

import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
from time import perf_counter
import warnings

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import joblib
import numpy as np
from scipy.interpolate import PchipInterpolator, RBFInterpolator
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from chemar_independent_evaluate import FrozenSurrogate, interpolate, write_csv
from chemar_learning_data import DEFAULT_ROOT, read_curve
from pilot_heat_release_fit import FrontStates, TIMING_NODES, first_passage, inputs
from chemar_dataset.analysis import ignition_time, trajectory_path
from chemar_dataset.storage import atomic_json, read_json, sha256


METHODS=('polynomial','rbf','mlp')
SHAPE_Q=np.linspace(.10,.90,33)
FEATURE_SCALE=np.array([1.,.17,.2])


def compact_path(root,case):
    return root/'compact'/case['group']/f"{case['experiment_id']:04}.npz"


def compact_cases(root,cases):
    records=[]
    for case in cases:
        with np.load(compact_path(root,case),allow_pickle=False) as payload:
            records.append(dict(payload))
    return records


class TargetTransform:
    def __init__(self, records, atoms):
        self.atom_counts=atoms.sum(axis=1)
        concentrations=np.stack([r['concentrations'] for r in records])
        normalization=concentrations[:,0]@self.atom_counts
        normalized=concentrations[:,1:-1]/normalization[:,None,None]
        self.species_scale=np.maximum(normalized.max(axis=(0,1)),1e-12)
        self.composition_shape=normalized.shape[1:]
        normalized=(normalized/self.species_scale).reshape(len(records),-1)
        self.pca=PCA(n_components=16,svd_solver='randomized',random_state=512)
        scores=self.pca.fit_transform(normalized)
        clock=[]
        for r in records:
            times=np.interp(TIMING_NODES[1:],r['q'],r['time_s'])
            clock.append(np.log(np.r_[times[0],np.diff(times)]))
        self.clock_size=len(clock[0]); targets=np.column_stack((clock,scores))
        self.offset=targets.mean(axis=0)
        self.scale=np.maximum(targets.std(axis=0),1e-6)
        self.y=(targets-self.offset)/self.scale

    def decode(self,y):
        raw=y*self.scale+self.offset
        steps=np.exp(raw[:,:self.clock_size])
        concentration=self.pca.inverse_transform(raw[:,self.clock_size:]).reshape((-1,*self.composition_shape))*self.species_scale
        return steps,concentration


def initial_sample(model,case):
    x=np.array([case['mole_fractions'].get(s,0.) for s in model.thermo.names]); p=case['parameters']; t=p['temperature_K']
    c=p['density_kg_m3']*x/(x@model.masses)
    return np.array([[0.,t,8.3144*t*c.sum(),*c]])


class Geometry:
    def __init__(self,cases,model):
        self.cases=cases
        self.states=FrontStates([(c,initial_sample(model,c)) for c in cases],model.thermo,model.coefficients['grid'])
        self.features=inputs(cases)/FEATURE_SCALE
        self.onset=np.exp(-model.coefficients['induction_log_rate']-self.states.inputs@model.coefficients['induction_slopes'])

    def predict(self,fit,transform):
        steps,c=transform.decode(fit.predict(self.features) if hasattr(fit,'predict') else fit(self.features))
        self.states.set_composition(c)
        steps[:,0]=np.maximum(steps[:,0]-self.onset,1e-9)
        knots=self.onset[:,None]+np.column_stack((np.zeros(len(steps)),np.cumsum(steps,axis=1)))
        q=self.states.grid; last=TIMING_NODES[-1]
        central=q<=last; tail=q[(q>last)&(q<1)]
        rate=steps[:,-1]/np.log((1-TIMING_NODES[-2])/(1-last))
        central_t=PchipInterpolator(TIMING_NODES,knots,axis=1)(q[central])
        time=np.column_stack((central_t,knots[:,-1:]+rate[:,None]*np.log((1-last)/(1-tail))[None,:],knots[:,-1]+18*rate))
        return [np.vstack((self.states.full_reference[i],np.column_stack((time[i],self.states.temperature[i],
                           self.states.pressure[i],self.states.full_concentrations[i])))) for i in range(len(time))]


def ref_curve(data):
    return np.column_stack((data['time_s'],data['temperature_K'],data['pressure_Pa'],data['concentrations']))


def reference_profiles(cases,curves,geometry):
    rows=[]
    for i,(case,curve) in enumerate(zip(cases,curves)):
        rise=geometry.states.rise[i]; targets=curve[0,1]+SHAPE_Q*rise
        time_at=first_passage(curve,targets); time=np.linspace(time_at[0],time_at[-1],257)
        rows.append(dict(case=case,rise=rise,targets=targets,time_at=time_at,time=time,values=interpolate(curve,time),
                         at_q=interpolate(curve,time_at),ignition=ignition_time(curve[:,0],curve[:,1]),
                         final_T=curve[-1,1],width=time_at[-1]-time_at[0],rate=np.max(np.diff(targets)/np.diff(time_at)),
                         scales=np.maximum(1e-8,curve[:,3:].max(axis=0))))
    return rows


def evaluation(predicted, ref, thermo):
    rows=[]; water=thermo.names.index('H2O')
    for curve, r in zip(predicted,ref):
        case=r['case']; t=curve[:,0]; q_t=first_passage(curve,r['targets']); bias=q_t-r['time_at']
        delta=interpolate(curve,r['time'])[:,1:]-r['values'][:,1:]
        # Shift used only for diagnosing shape and never for physical-time scores.
        aligned=interpolate(curve,r['time']+np.median(bias))[:,1]-r['values'][:,1]
        shape=(interpolate(curve,q_t)[:,3:]-r['at_q'][:,3:])/r['scales']
        t_ign=ignition_time(t,curve[:,1]); width=q_t[-1]-q_t[0]; rate=np.max(np.diff(r['targets'])/np.diff(q_t))
        row=dict(experiment_id=case['experiment_id'],group=case.get('group',case['split']),**case['parameters'],
                 front_T_mae_K=float(np.mean(abs(delta[:,0]))),front_T_mae_normalized=float(np.mean(abs(delta[:,0]))/r['rise']),
                 front_T_max_K=float(np.max(abs(delta[:,0]))),front_H2O_mae_pct=float(100*np.mean(abs(delta[:,water+2]))/r['scales'][water]),
                 ignition_pct=float(100*(t_ign/r['ignition']-1)),phase_shift_ns=float(np.median(bias)*1e9),
                 phase_aligned_T_mae_K=float(np.mean(abs(aligned))),
                 front_width_pct=float(100*(width/r['width']-1)),peak_bin_heating_rate_pct=float(100*(rate/r['rate']-1)),
                 final_T_error_K=float(np.interp(1e-3,t,curve[:,1])-r['final_T']))
        row.update({f'same_q_{name}_mae_pct':float(100*np.mean(abs(shape[:,j]))) for j,name in enumerate(thermo.names)})
        rows.append(row)
    return rows


def criterion(rows):
    return np.mean([(r['front_T_mae_normalized']+r['front_H2O_mae_pct']/100)/2 for r in rows])


def candidates(method):
    if method=='polynomial':
        return [dict(degree=d,alpha=a) for d in (2,3,4,5) for a in (.001,1e-5)]
    if method=='rbf':
        return [dict(kernel='thin_plate_spline',smoothing=a,degree=1) for a in (0.,1e-5,.001)]+[
            dict(kernel='gaussian',epsilon=e,smoothing=1e-7,degree=1) for e in (.65,1.15,2.)]
    return [dict(hidden_layer_sizes=s,alpha=a,random_state=k)
            for s,a in [((32,32),.00001),((64,32),.0001)] for k in (7,19)]


def fit_model(method,cfg,x,y,mlp_max_iter):
    if method=='polynomial':
        fit=make_pipeline(PolynomialFeatures(degree=cfg['degree'],include_bias=False),Ridge(alpha=cfg['alpha']))
    elif method=='rbf':
        return RBFInterpolator(x,y,**cfg),False
    else:
        fit=MLPRegressor(**cfg,activation='tanh',solver='lbfgs',max_iter=mlp_max_iter,
                         max_fun=mlp_max_iter*6,tol=1e-7)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always',ConvergenceWarning)
        fit.fit(x,y)
    return fit,any(issubclass(w.category,ConvergenceWarning) for w in seen)


def prepare_test(model):
    holdout=Path('output/dataset_chemar_independent_v1'); cases=read_json(holdout/'independent_design.json')['cases']
    serial=set(read_json(holdout/'independent_design.json')['benchmark_ids'])
    curves=[read_curve(trajectory_path(holdout/('reference_serial' if e['experiment_id'] in serial else 'reference_parallel'),e),
                       model.columns,parquet=True) for e in cases]
    geometry=Geometry(cases,model)
    return cases,geometry,reference_profiles(cases,curves,geometry)


def summary(rows,method,size,design):
    result=[]
    for group in ('sobol','boundary'):
        subset=[r for r in rows if r['group']==group]
        row=dict(method=method,n_train=size,design=design,group=group,cases=len(subset))
        for name in ('front_T_mae_K','front_H2O_mae_pct','ignition_pct','phase_shift_ns','phase_aligned_T_mae_K',
                     'front_width_pct','peak_bin_heating_rate_pct','same_q_H2O_mae_pct','final_T_error_K'):
            values=abs(np.array([r[name] for r in subset])); row[f'{name}_median']=float(np.median(values));row[f'{name}_p95']=float(np.quantile(values,.95));row[f'{name}_max']=float(values.max())
        result.append(row)
    return result


def finish_neural_optimisation(root,pool,model,v_geom,v_ref,t_geom,t_ref):
    out=root/'study'
    log=read_json(out/'selection.json')
    with (out/'per_experiment.csv').open(newline='',encoding='utf-8') as stream:
        all_rows=list(csv.DictReader(stream))
    with (out/'matrix.csv').open(newline='',encoding='utf-8') as stream:
        matrix=list(csv.DictReader(stream))
    checks=[]
    pending=[entry for entry in log if entry.get('selected') and entry['method']=='mlp' and entry['convergence_warning']]
    for original in pending:
        n=original['n_train']; name=original['design']
        training=pool['pilot_train']+pool['interior'][:n-80-(24 if name=='boundary_mix' else 0)]
        if name=='boundary_mix': training+=pool['boundary_train']
        path=out/f'{name}_{n}_mlp.joblib'; saved=joblib.load(path); fit=saved['fit']
        transform=TargetTransform(compact_cases(root,training),model.thermo.atoms)
        if not np.allclose(transform.pca.components_,saved['transform_state']['pca'].components_,rtol=0,atol=1e-12):
            raise ValueError('The original neural targets were not reproduced')
        fit.set_params(warm_start=True,max_iter=14000,max_fun=85000,tol=1e-6)
        start=perf_counter()
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter('always',ConvergenceWarning)
            fit.fit(inputs(training)/FEATURE_SCALE,transform.y)
        val=float(criterion(evaluation(v_geom.predict(fit,transform),v_ref,model.thermo)))
        entry=dict(method='mlp',n_train=n,design=name,config=original['config'],
                   validation_loss=val,validation_before=original['validation_loss'],
                   convergence_warning=any(issubclass(w.category,ConvergenceWarning) for w in seen),elapsed_s=perf_counter()-start,
                   iterations=fit.n_iter_,iteration_limit=14000,warm_start=True,scaled_train_loss=float(fit.loss_))
        adopted=val<original['validation_loss']
        checks.append(dict(**entry,adopted=adopted));log.append(entry)
        if adopted:
            original['selected']=False;entry['selected']=True
            scores=evaluation(t_geom.predict(fit,transform),t_ref,model.thermo)
            def is_original(row):
                return row['method']=='mlp' and int(row['n_train'])==n and row['design']==name
            all_rows=[row for row in all_rows if not is_original(row)]
            all_rows.extend(dict(method='mlp',n_train=n,design=name,**row) for row in scores)
            matrix=[row for row in matrix if not is_original(row)]+summary(scores,'mlp',n,name)
            joblib.dump(dict(transform_state=saved['transform_state'],fit=fit,config=entry),path,compress=2)
        print(f'{name}/{n}/mlp continuation: validation {val:.6g}, accepted={adopted}',flush=True)
        write_csv(out/'per_experiment.csv',all_rows);write_csv(out/'matrix.csv',matrix);atomic_json(out/'selection.json',log)
        atomic_json(out/'mlp_optimisation_check.json',checks)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--sizes',type=int,nargs='+',default=[80,200,500,1000]);p.add_argument('--screen',action='store_true')
    p.add_argument('--mlp-max-iter',type=int,default=5000)
    p.add_argument('--continue-mlp',action='store_true')
    p.add_argument('--study-folder',default='study')
    args=p.parse_args();root=args.root;plan=read_json(root/'plan.json'); model=FrozenSurrogate()
    pool=defaultdict(list)
    for row in plan['cases']: pool[row['group']].append(row)
    validation=pool['pilot_validation']+pool['new_validation']
    if args.screen: validation=pool['pilot_validation']
    v_data=compact_cases(root,validation);v_geom=Geometry(validation,model)
    v_ref=reference_profiles(validation,[ref_curve(r) for r in v_data],v_geom)
    test,t_geom,t_ref=prepare_test(model)
    if args.continue_mlp:
        finish_neural_optimisation(root,pool,model,v_geom,v_ref,t_geom,t_ref)
        return
    out=root/('screen' if args.screen else args.study_folder);out.mkdir(exist_ok=True)
    rows_all,all_summaries,log=[],[],[]
    baseline=evaluation([model.predict(e)[0] for e in test],t_ref,model.thermo)
    rows_all.extend(dict(method='frozen_baseline',n_train=80,design='frozen',**r) for r in baseline)
    all_summaries.extend(summary(baseline,'frozen_baseline',80,'frozen'))
    for n in args.sizes:
        if n not in plan['sizes']: p.error('Only 80, 200, 500 and 1000 are defined in the study plan')
        choices=[('interior',pool['pilot_train']+pool['interior'][:n-80])]
        if not args.screen and n in (200,1000):
            choices.append(('boundary_mix',pool['pilot_train']+pool['interior'][:n-80-24]+pool['boundary_train']))
        for name,training in choices:
            x=inputs(training)/FEATURE_SCALE
            transform=TargetTransform(compact_cases(root,training),model.thermo.atoms)
            for method in METHODS:
                viable=[]
                for config in candidates(method):
                    if args.screen: config=dict(config)
                    start=perf_counter()
                    try:
                        fit,warn=fit_model(method,config,x,transform.y,args.mlp_max_iter)
                        val_rows=evaluation(v_geom.predict(fit,transform),v_ref,model.thermo)
                        error=float(criterion(val_rows))
                    except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:
                        log.append(dict(method=method,n_train=n,design=name,config=config,error=str(exc))); continue
                    entry=dict(method=method,n_train=n,design=name,config=config,validation_loss=error,
                               convergence_warning=warn,elapsed_s=perf_counter()-start)
                    if method=='mlp':
                        entry.update(iterations=fit.n_iter_, iteration_limit=args.mlp_max_iter, scaled_train_loss=float(fit.loss_))
                    log.append(entry);viable.append((entry,fit))
                    if args.screen: break
                if not viable: raise RuntimeError(f'No valid candidate for {method} on {name}/{n}')
                entry,fit=min(viable,key=lambda pair:pair[0]['validation_loss'])
                entry['selected']=True
                scores=evaluation(t_geom.predict(fit,transform),t_ref,model.thermo)
                all_summaries.extend(summary(scores,method,n,name))
                rows_all.extend(dict(method=method,n_train=n,design=name,**r) for r in scores)
                transform_state={key:value for key,value in vars(transform).items() if key!='y'}
                joblib.dump(dict(transform_state=transform_state,fit=fit,config=entry),out/f'{name}_{n}_{method}.joblib',compress=2)
                print(f'{name}/{n}/{method}: validation {entry["validation_loss"]:.6g}',flush=True)
                write_csv(out/'per_experiment.csv',rows_all);write_csv(out/'matrix.csv',all_summaries);atomic_json(out/'selection.json',log)


if __name__=='__main__':
    main()
