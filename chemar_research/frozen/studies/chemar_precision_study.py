"""Analyse the paired tolerance ladder, phase regressors and serial timings."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
from time import perf_counter
import warnings

for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'

import joblib
import numpy as np
from scipy.interpolate import RBFInterpolator
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from chemar_independent_evaluate import FrozenSurrogate, error_window, interpolate, measures, write_csv
from chemar_learning_study import (FEATURE_SCALE, Geometry, TargetTransform, compact_cases, evaluation,
                                   fit_model, reference_profiles, summary)
from chemar_precision_data import ROOT, LEVELS
from pilot_edge_correction import correction, input_points
from pilot_heat_release_fit import FrontStates, TIMING_NODES, basis, first_passage, inputs, set_composition, timeline
from chemar_dataset.analysis import ignition_time
from chemar_dataset.storage import atomic_json,read_json,sha256


FULL_CONFIG={
    'polynomial':dict(degree=5,alpha=1e-5),
    'rbf':dict(kernel='gaussian',epsilon=.65,smoothing=1e-7,degree=1),
    'mlp':dict(hidden_layer_sizes=(64,32),alpha=.0001,random_state=7),
}
T03=.03


def encoded(transform,records):
    concentration=np.stack([r['concentrations'] for r in records])
    normal=concentration[:,0]@transform.atom_counts
    normalized=concentration[:,1:-1]/normal[:,None,None]/transform.species_scale
    scores=transform.pca.transform(normalized.reshape(len(records),-1))
    clock=[]
    for row in records:
        event=np.interp(TIMING_NODES[1:],row['q'],row['time_s'])
        clock.append(np.log(np.r_[event[0],np.diff(event)]))
    return (np.column_stack((clock,scores))-transform.offset)/transform.scale


def phase_targets(records):
    return np.array([np.interp(T03,e['q'],e['time_s']) for e in records])


def read_references(root,cases):
    result=[]
    for case in cases:
        id=case['experiment_id']
        with np.load(root/'reference_profiles'/f'{id:04}.npz',allow_pickle=False) as data:
            result.append(data['trajectory'])
    return result


def staged_surrogate(model,case,phase=None):
    """The same frozen state and projection as FrozenSurrogate, with timers and optional phase substitution."""
    p=case['parameters']; coeff=model.coefficients
    start=perf_counter()
    x=np.array([case['mole_fractions'].get(s,0.) for s in model.thermo.names])
    c0=p['density_kg_m3']*x/(x@model.masses); t0=p['temperature_K']
    initial=np.array([[0.,t0,8.3144*t0*c0.sum(),*c0]])
    states=FrontStates([(case,initial)],model.thermo,coeff['grid'])
    state_s=perf_counter()-start
    start=perf_counter()
    set_composition(states,coeff['composition'],model.table['composition_degree'])
    projection_s=perf_counter()-start
    start=perf_counter()
    onset=np.exp(-coeff['induction_log_rate']-states.inputs@coeff['induction_slopes'])
    degree=model.table['clock_degree']; first=np.exp((basis(states.inputs,degree)@coeff['clock'])[:,0])
    shift=(phase-first) if phase is not None else correction(input_points([case]),first,model.core,model.support,model.interpolator,model.scale)
    time=timeline(states,onset,coeff['clock'],degree,'absolute time',anchor_shift=shift)[0]
    values=np.column_stack((time,states.temperature[0],states.pressure[0],states.full_concentrations[0]))
    trajectory=np.vstack((initial,values[(time>0)&(time<1e-3)],interpolate(values,np.array([1e-3]))))
    return trajectory,dict(equilibrium_and_state_s=state_s,physical_projection_s=projection_s,
                           clock_and_interpolation_s=perf_counter()-start)


def full_experiment(root,plan,model,ref_geometry,ref,training):
    transform=TargetTransform(training['D4'],model.thermo.atoms)
    design=inputs(plan['training']['D4'])/FEATURE_SCALE
    output=root/'models';output.mkdir(exist_ok=True)
    case_rows=[]; table=[]; fits={}; logs=[]
    for name in LEVELS:
        y=encoded(transform,training[name])
        for method,config in FULL_CONFIG.items():
            start=perf_counter()
            fit,warn=fit_model(method,config,design,y,5000)
            fit_s=perf_counter()-start
            predictions=ref_geometry.predict(fit,transform)
            scores=evaluation(predictions,ref,model.thermo)
            table.extend(dict(dataset=name,**row) for row in summary(scores,method,200,'paired'))
            case_rows.extend(dict(dataset=name,method=method,**row) for row in scores)
            joblib.dump(dict(config=config,fit=fit,transform={k:v for k,v in vars(transform).items() if k!='y'}),
                        output/f'{name}_{method}.joblib',compress=2)
            log=dict(dataset=name,method=method,config=config,fit_s=fit_s,optimizer_warning=warn)
            if method=='mlp': log['iterations']=fit.n_iter_
            logs.append(log);fits[name,method]=(fit,transform)
            print(f'{name}/{method} evaluated',flush=True)
    write_csv(root/'dataset_model_table.csv',table)
    write_csv(root/'dataset_model_cases.csv',case_rows)
    atomic_json(root/'full_model_training.json',logs)
    paired=[]
    for method in FULL_CONFIG:
        for group in ('sobol','boundary'):
            by_level={name:{row['experiment_id']:row for row in case_rows if
                       (row['dataset'],row['method'],row['group'])==(name,method,group)} for name in ('D1','D4')}
            for metric in ('front_T_mae_K','front_H2O_mae_pct','ignition_pct'):
                d=np.array([abs(by_level['D4'][id][metric])-abs(old[metric]) for id,old in by_level['D1'].items()])
                paired.append(dict(method=method,group=group,quantity=metric,cases=len(d),
                                   median_D4_minus_D1=float(np.median(d)),mean_D4_minus_D1=float(d.mean()),
                                   cases_improved=int(np.sum(d<0))))
    write_csv(root/'paired_model_improvements.csv',paired)
    differences=[]
    high=phase_targets(training['D4'])
    coefs=[]
    high_c=np.array([row['concentrations'] for row in training['D4']])
    scale=np.maximum(high_c.max(axis=1),1e-8)
    q=training['D4'][0]['q']
    active=(q>=.1)&(q<=.9)
    for name in LEVELS:
        y=phase_targets(training[name]);delta=(y-high)*1e9
        values=measures(delta)
        ign=(np.array([float(row['t_ignition_s']) for row in training[name]])-
             np.array([float(row['t_ignition_s']) for row in training['D4']]))*1e9
        differences.append(dict(dataset=name,reference='D4',units='ns',signed_median=float(np.median(delta)),
                                ignition_signed_median_ns=float(np.median(ign)),ignition_rmse_ns=float(np.sqrt(np.mean(ign**2))),**values))
        observed=np.array([row['concentrations'] for row in training[name]])
        error=(observed[:,active]-high_c[:,active])/scale[:,None,:]*100
        for i,species in enumerate(model.thermo.names):
            coefs.append(dict(dataset=name,reference='D4',species=species,units='% D4 peak at matched q',
                              **measures(error[:,:,i].ravel())))
    write_csv(root/'paired_input_phase_differences.csv',differences)
    write_csv(root/'paired_input_composition_differences.csv',coefs)
    return fits


def export_datasets(root,plan,training,model):
    output=root/'datasets';output.mkdir(exist_ok=True)
    columns=('temperature_K','density_kg_m3','equivalence_ratio')
    for name,records in training.items():
        x=np.array([[e['parameters'][col] for col in columns] for e in plan['training'][name]])
        fields={key:np.stack([r[key] for r in records]) for key in records[0] if key!='q'}
        np.savez_compressed(output/f'{name}.npz',initial=x,initial_columns=columns,q=records[0]['q'],
                            species=model.thermo.names,**fields)


def phase_configs(method):
    if method=='polynomial': return [dict(degree=d,alpha=a) for d in (3,4,5,6) for a in (1e-6,1e-4,.001)]
    if method=='rbf': return [dict(kernel='gaussian',epsilon=e,smoothing=a,degree=1) for e in (.35,.6,.9) for a in (1e-8,1e-6,1e-4)]+[dict(kernel='thin_plate_spline',smoothing=.00001,degree=1)]
    if method=='gp': return [dict(kernel=k,alpha=a) for k in ('matern25','matern15','rbf') for a in (1e-10,1e-7)]
    return [dict(hidden_layer_sizes=s,alpha=a,random_state=seed) for s,a in (((24,24),1e-6),((48,32),1e-5)) for seed in (7,19)]


def phase_fit(method,cfg,x,t):
    target=np.log(t)
    if method=='rbf': return RBFInterpolator(x,target,**cfg),False
    if method=='gp':
        k=RBF(np.ones(3),(.1,30)) if cfg['kernel']=='rbf' else Matern(np.ones(3),(.1,30),nu=2.5 if cfg['kernel']=='matern25' else 1.5)
        estimator=GaussianProcessRegressor(kernel=ConstantKernel(1.,(.01,100))*k,alpha=cfg['alpha'],normalize_y=True,random_state=7)
    elif method=='polynomial':
        estimator=make_pipeline(PolynomialFeatures(cfg['degree'],include_bias=False),Ridge(alpha=cfg['alpha']))
    else:
        estimator=TransformedTargetRegressor(regressor=MLPRegressor(**cfg,activation='tanh',solver='lbfgs',max_iter=7000,
                   max_fun=35000,tol=1e-8),transformer=StandardScaler())
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter('always',ConvergenceWarning)
        estimator.fit(x,target)
    return estimator,any(issubclass(w.category,ConvergenceWarning) for w in log)


def predict_time(model,x):
    return np.exp(model.predict(x) if hasattr(model,'predict') else model(x))


def phase_experiment(root,plan,model,test_curves,ref,training):
    truth=np.array([first_passage(curve,np.array([curve[0,1]+T03*r['rise']]))[0]
                    for curve,r in zip(test_curves,ref)])
    cases=plan['reference']; x=inputs(plan['training']['D4'])/FEATURE_SCALE; xt=inputs(cases)/FEATURE_SCALE
    high=phase_targets(training['D4']); nominal=phase_targets(training['D1'])
    stratum=np.array([a['original_group']=='boundary_train' for a in plan['train_sources']])
    folds=list(StratifiedKFold(n_splits=4,shuffle=True,random_state=2901).split(x,stratum))
    details=[]; table=[]; logs=[]; phase_predictions={}
    for method in ('polynomial','rbf','gp','mlp'):
        best=None
        for cfg in phase_configs(method):
            prediction=np.empty(len(x)); flags=[]
            try:
                for training_ids,valid_ids in folds:
                    f,flag=phase_fit(method,cfg,x[training_ids],high[training_ids])
                    prediction[valid_ids]=predict_time(f,x[valid_ids]);flags.append(flag)
                score=float(np.sqrt(np.mean(((prediction-high)*1e9)**2)))
            except (ValueError,np.linalg.LinAlgError) as exc:
                logs.append(dict(method=method,config=cfg,error=str(exc)));continue
            trial=dict(method=method,config=cfg,cv_rmse_ns=score,warning_folds=sum(flags))
            logs.append(trial)
            if best is None or score<best['cv_rmse_ns']: best=trial
        if best is None: raise RuntimeError(f'No valid phase candidate for {method}')
        best['selected']=True
        for name,target in [('D1',nominal),('D4',high)]:
            fitted,warning=phase_fit(method,best['config'],x,target)
            phase_predictions[name,method]=predict_time(fitted,xt)
            joblib.dump(dict(estimator=fitted,config=best['config'],optimizer_warning=warning),
                        root/'models'/f'phase_{name}_{method}.joblib',compress=2)
        print(f'phase {method}: 4-fold CV RMSE {best["cv_rmse_ns"]:.2f} ns',flush=True)
    frozen=[]
    for case,r in zip(cases,ref):
        curve,_=model.predict(case)
        frozen.append(first_passage(curve,np.array([curve[0,1]+T03*r['rise']]))[0])
    phase_predictions['frozen','baseline']=np.array(frozen)
    for (name,method),values in phase_predictions.items():
        delta=(values-truth)*1e9
        for group in ('sobol','boundary'):
            pick=np.array([e['cohort']==group for e in cases])
            table.append(dict(dataset=name,method=method,group=group,units='ns',signed_median=float(np.median(delta[pick])),**measures(delta[pick])))
        details.extend(dict(dataset=name,method=method,experiment_id=case['experiment_id'],group=case['cohort'],
                            reference_t03_s=float(t),model_t03_s=float(a),error_ns=float(d)) for case,t,a,d in zip(cases,truth,values,delta))
    write_csv(root/'phase_table.csv',table);write_csv(root/'phase_cases.csv',details);atomic_json(root/'phase_model_selection.json',logs)
    champion=min((x for x in logs if x.get('selected')),key=lambda r:r['cv_rmse_ns'])['method']
    trajectory=[staged_surrogate(model,e,phase)[0] for e,phase in zip(cases,phase_predictions['D4',champion])]
    legacy=[model.predict(e)[0] for e in cases]
    transfer=summary(evaluation(trajectory,ref,model.thermo),f'{champion}_phase_only',200,'frozen_shape')
    transfer+=summary(evaluation(legacy,ref,model.thermo),'frozen_baseline',80,'frozen_shape')
    write_csv(root/'phase_transfer.csv',transfer)
    return champion,phase_predictions['D4',champion]


def cadence_checks(root,plan,model):
    checks=[]
    for name in ('D2','D3','D4'):
        full=[p for p in plan['cadence_checks'] if p['group']==f'{name}_cadence_full']
        sparse=[p for p in plan['cadence_checks'] if p['group']==f'{name}_cadence_sparse']
        a=compact_cases(root,full); b=compact_cases(root,sparse)
        for case,x,y in zip(full,a,b):
            raw_dir=root/'full_diagnostics'
            with np.load(raw_dir/full[0]['group']/f"{case['experiment_id']:04}.npz") as data: native=data['raw'][:,:11]
            with np.load(raw_dir/sparse[0]['group']/f"{case['experiment_id']:04}.npz") as data: reduced=data['raw'][:,:11]
            start,end=first_passage(native,native[0,1]+np.array([.1,.9])*(x['t_uv_K']-native[0,1]))
            delta,maxima=error_window(reduced,native,start,end,1025)
            checks.append(dict(dataset=name,holdout_id=case['experiment_id'],save_every=sparse[0]['save_every'],
                               native_rows=len(native),written_rows=len(reduced),
                               t03_difference_ns=float((phase_targets([y])[0]-phase_targets([x])[0])*1e9),
                               ignition_difference_ns=float((y['t_ignition_s']-x['t_ignition_s'])*1e9),
                               front_T_mae_K=float(np.mean(abs(delta[:,0]))),front_T_max_K=float(maxima[0]),
                               H2O_mae_pct_peak=float(100*np.mean(abs(delta[:,4]))/max(1e-8,native[:,5].max()))))
    write_csv(root/'cadence_validation.csv',checks)


def benchmark(root,plan,model,phase_name):
    grid=np.linspace(0,1e-3,2049); rr=[]; out=root/'benchmark'; out.mkdir(exist_ok=True)
    phase_model=joblib.load(root/'models'/f'phase_D4_{phase_name}.joblib')['estimator']
    for e in plan['reference']:
        if not e['benchmark']: continue
        id=e['experiment_id']; measured=read_json(root/'compact'/'reference'/f'{id:04}.json')
        detailed=measured['solver_s']+measured['common_export_s']+measured.get('common_read_s',0.)
        trajectory=model.predict(e)[0]
        same,_=staged_surrogate(model,e)
        if not np.array_equal(same,trajectory): raise ValueError(f'Benchmark path differs from frozen baseline for {id}')
        for label,use_phase in (('frozen_baseline',False),(f'{phase_name}_phase_only',True)):
            runs=[]
            for _ in range(5):
                start=perf_counter()
                phase=float(predict_time(phase_model,inputs([e])/FEATURE_SCALE)[0]) if use_phase else None
                inference=perf_counter()-start if use_phase else 0.
                curve,parts=staged_surrogate(model,e,phase)
                start_export=perf_counter()
                sampled=interpolate(curve,grid)
                np.savetxt(out/f'{id:04}_{label}.csv',sampled,fmt='%.16e',delimiter=',',header=','.join(model.columns),comments='')
                elapsed=perf_counter()-start
                runs.append(dict(**parts,phase_regression_s=inference,shared_csv_and_grid_s=perf_counter()-start_export,total_s=elapsed))
            stats={k:float(np.median([s[k] for s in runs])) for k in runs[0]}
            rr.append(dict(experiment_id=id,model=label,detailed_native_s=measured['solver_s'],
                           detailed_csv_read_s=measured.get('common_read_s',0.),detailed_common_export_s=measured['common_export_s'],
                           detailed_total_s=detailed,speedup=detailed/stats['total_s'],same_export_rows=len(grid),**stats))
    write_csv(root/'timing.csv',rr)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=ROOT);args=parser.parse_args();root=args.root
    plan=read_json(root/'plan.json');model=FrozenSurrogate(); cases=plan['reference']
    # A test identifier and the labels come from the frozen plan, never from a fitted model.
    for case in cases: case['group']=case['cohort']
    geometry=Geometry(cases,model);truth=read_references(root,cases);ref=reference_profiles(cases,truth,geometry)
    training={name:compact_cases(root,plan['training'][name]) for name in LEVELS}
    export_datasets(root,plan,training,model)
    full_experiment(root,plan,model,geometry,ref,training)
    champion,_=phase_experiment(root,plan,model,truth,ref,training)
    cadence_checks(root,plan,model); benchmark(root,plan,model,champion)
    atomic_json(root/'analysis_done.json',dict(phase_champion=champion,train_cases=200,test_cases=len(cases),
                                              plan_sha256=sha256(root/'plan.json')))


if __name__=='__main__':
    main()
