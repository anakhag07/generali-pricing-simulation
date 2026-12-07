"""Prepare and run the full-size semisynthetic pilot, with restartable arms."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from optimization import Optimization, FirstOrderGradient
from experiments.provenance import file_record, file_sha256, save_arrays_atomic, write_json_atomic
from scratch.semisynthetic_core import BETA, LOW, HIGH, FLOOR, Functions, TargetSupremum, BandObjective, dual_bound, features

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT/'manifests/semisynthetic-manuscript-target-supremum.json'
METHODS = ['ols','wls-kappa-1','wls-kappa-1.5','wls-kappa-2','wls-kappa-3']


def read(path):
    return json.loads(Path(path).read_text())


def checked(record):
    path = Path(str(record['path']).replace('/orcd/home/002/anakhag/','/home/anakhag/'))
    if file_sha256(path) != record['sha256']:
        raise ValueError(f'Changed input: {path}')
    return path


def transformed(frame,model):
    t = model['covariate_transform']
    x = frame[t['fields']].to_numpy(float)
    return np.clip(2*(x-np.array(t['minimum']))/(np.array(t['maximum'])-np.array(t['minimum']))-1,-1,1)


def make_functions(frame,model):
    x = transformed(frame,model)
    premium = frame.X_policy_premium.to_numpy(float)
    S = np.column_stack([np.ones(len(frame)),x,np.log(premium/model['premium_reference_euros'])])
    theta = np.array(model['acceptance_coefficients'])
    loss = np.column_stack([np.ones(len(frame)),x])@model['loss_coefficients_euros']
    return Functions(premium,loss,S@theta[:4],np.logaddexp(0,S@theta[4:])/.1,.08+.02*x[:,1])


def data(config):
    model = read(config['functions'])
    opt = pd.read_csv(checked(model['provenance']['optimization_rows']),float_precision='round_trip',
        usecols=['source_row_index','id','U','X_policy_premium','X_bonus_malus_rating','X_age'])
    source = checked(model['design_audit']['calibration_source'])
    raw = pd.read_csv(source,sep=';',float_precision='round_trip',
        usecols=['id','split','U','X_policy_premium','X_bonus_malus_rating','X_age'])
    cal = raw.loc[raw.split.eq('held_out')]
    assert len(cal)==config['n'] and len(opt)==config['N']
    np.testing.assert_array_equal(raw.iloc[opt.source_row_index].id,opt.id)
    assert not set(cal.id)&set(opt.id)
    return model,opt,cal,make_functions(opt,model),make_functions(cal,model)


def prepare(config,config_path,output):
    if (output/'contract.json').exists():
        return load(config,output)[0]
    output.mkdir(parents=True,exist_ok=True)
    model,opt,cal,fun,calfun = data(config)
    a = cal.U.to_numpy(float)
    phi = features(calfun.premium,calfun.hinge,a)
    Q,R = np.linalg.qr(phi,mode='reduced')
    leverage = np.sum(Q*Q,axis=1)
    assert np.linalg.matrix_rank(phi)==4
    high_random = np.random.default_rng(config['seeds']['assignment']).choice(len(cal),250,replace=False)
    high_leverage = np.lexsort((cal.index.to_numpy(),-leverage))[:250]
    sd = np.full((3,len(cal)),.1)
    sd[0] = np.sqrt(.0595)
    sd[1,high_random] = 1.
    sd[2,high_leverage] = 1.
    np.testing.assert_allclose(np.mean(sd*sd,axis=1),.0595,atol=1e-15,rtol=0)
    calvalues = calfun.evaluate(a)
    np.testing.assert_allclose(calvalues['truth']-calvalues['nominal'],phi@BETA,atol=1e-12,rtol=0)
    arrays = dict(phi=phi,leverage=leverage,noise_sd=sd,calibration_actions=a,
        calibration_truth=calvalues['truth'],calibration_nominal=calvalues['nominal'],
        calibration_rows=cal.index.to_numpy(),optimization_rows=opt.source_row_index.to_numpy(),
        optimization_ids=opt.id.to_numpy(str),random_high=high_random,leverage_high=high_leverage)
    for name,v in zip(['premium','loss','intercept','slope','hinge'],fun.arrays()):
        arrays[name] = v
    save_arrays_atomic(output/'prepared.npz',**arrays)
    shutil.copy2(config['functions'],output/'functions.json')
    sources = [Path(__file__),ROOT/'scratch/semisynthetic_core.py',ROOT/'scratch/run_semisynthetic_target_supremum.sh',
        *sorted((ROOT/'src/optimization').rglob('*.py')),config_path]
    source_records = []
    for path in sources:
        dest = output/'sources'/path.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,dest)
        source_records.append({'source':file_record(path),'snapshot':file_record(dest)})
    contract = {'config':config,'source_revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'sources':source_records,'prepared':file_record(output/'prepared.npz'),
        'functions':file_record(output/'functions.json'),'calibration_input':file_record(config['calibration_source']),
        'optimization_input':model['provenance']['optimization_rows'],
        'initial_mean_acceptance':float(fun.acceptance(np.full(fun.n,.08)).mean()),
        'coordinate_note':'q_i=expit(alpha_i-k_i*a_i); the inverse maps every repository iterate to a direct price. Same box and portfolio floor.',
        'source_frozen':True}
    assert contract['initial_mean_acceptance']>=FLOOR
    write_json_atomic(output/'contract.json',contract)
    return contract


def load(config,output):
    contract = read(output/'contract.json')
    if contract['config'] != config:
        raise ValueError('Run config differs from the frozen contract')
    for item in contract['sources']:
        checked(item['source'])
        checked(item['snapshot'])
    checked(contract['functions'])
    with np.load(checked(contract['prepared']),allow_pickle=False) as z:
        state = dict(z)
    fun = Functions(*(state[k] for k in ['premium','loss','intercept','slope','hinge']))
    return contract,state,fun


class Progress:
    def __init__(self,folder,objective,label):
        self.folder,self.objective,self.label = folder,objective,label
        self.started = time.perf_counter()
        self.steps = 0

    def log_step(self,method,step,mean_action,value,gradient_norm,**metrics):
        item = dict(step=step,objective=-float(value),gradient_norm=float(gradient_norm),
            seconds=time.perf_counter()-self.started,**metrics)
        with (self.folder/'trace.jsonl').open('a') as stream:
            stream.write(json.dumps(item)+'\n')
        self.steps = step
        if step < 3 or step%100==0:
            print(f'{self.label}: step={step}, value={-value:.9f}, q={metrics["mean_acceptance"]:.10f}, seconds={item["seconds"]:.1f}',flush=True)


def solve(objective,folder,settings,certificate_settings,label):
    summary_path = folder/'summary.json'
    if summary_path.exists():
        summary = read(summary_path)
        checked(summary['allocation'])
        return summary
    folder.mkdir(parents=True,exist_ok=True)
    # An interrupted trace is preserved separately before restarting this arm.
    if (folder/'trace.jsonl').exists():
        stamp = str(time.time_ns())
        (folder/'trace.jsonl').rename(folder/f'trace.interrupted-{stamp}.jsonl')
    fun = objective.functions
    q0 = fun.acceptance(np.full(fun.n,settings['start_price']))
    X = np.zeros((fun.n,1))
    progress = Progress(folder,objective,label)
    optimizer = Optimization(objective,X,FirstOrderGradient(),algorithm='trust-constr',
        t_steps=settings['max_steps'],n_grad_samples=1,sigma=.005,
        grad_norm_tol=settings['gtol'],initial_constr_penalty=1.,step_reporter=progress,
        parameter_bounds=(fun.acceptance(np.full(fun.n,HIGH)),fun.acceptance(np.full(fun.n,LOW))),
        objective_hess=objective.hess,acceptance_hess=objective.acceptance_hess,sparse_constraint_jacobian=True)
    original = optimizer._minimize_fn
    def configured_minimize(*args,**kwargs):
        for key in ['xtol','barrier_tol','initial_barrier_parameter','initial_barrier_tolerance']:
            kwargs['options'][key] = settings[key]
        return original(*args,**kwargs)
    optimizer._minimize_fn = configured_minimize
    final,trace = optimizer.solve(q0)
    optimization_seconds = time.perf_counter()-progress.started
    feasible = np.flatnonzero(np.array(trace.mean_acceptance_values)>=FLOOR+1e-12)
    assert len(feasible)>0
    selected_step = int(min(feasible,key=lambda i:trace.objective_values[i]))
    selected = np.array(trace.theta_values[selected_step])
    selected_a = fun.actions(selected)
    parts = objective.components(selected_a)
    assert np.min(selected_a)>=LOW-1e-12 and np.max(selected_a)<=HIGH+1e-12
    assert parts['q'].mean()>=FLOOR
    selected_value = float(parts['objective'].mean())
    solver_summary = {'success':bool(trace.optimizer_success),'status':int(trace.optimizer_status),
        'message':trace.optimizer_message,'steps':len(trace.steps)-1,
        'optimality':trace.optimizer_optimality,'constraint_violation':trace.constraint_violation,
        'acceptance_multiplier':trace.acceptance_multiplier}
    eta = max(0.,float(trace.acceptance_multiplier or 0.))
    final_a = fun.actions(final)
    save_arrays_atomic(folder/'allocation.npz',selected_actions=selected_a,final_actions=final_a,
        selected_probabilities=selected,final_probabilities=final)
    del trace
    certificate_started = time.perf_counter()
    certificate = dual_bound(objective,eta,tolerance=certificate_settings['fiber_tolerance'],
        max_rounds=certificate_settings['max_rounds'])
    certificate_seconds = time.perf_counter()-certificate_started
    assert certificate['upper_bound'] >= selected_value-5e-7
    gap = max(0.,certificate['upper_bound']-selected_value)
    summary = {'label':label,'status':'complete','optimization_seconds':optimization_seconds,
        'certificate_seconds':certificate_seconds,'total_seconds':time.perf_counter()-progress.started,
        'solver':solver_summary,'selected_step':selected_step,'selected_objective':selected_value,
        'selected_true_profit':float(parts['truth'].mean()),'selected_nominal_profit':float(parts['nominal'].mean()),
        'selected_acceptance':float(parts['q'].mean()),'selected_mean_action':float(selected_a.mean()),
        'selected_min_action':float(selected_a.min()),'selected_max_action':float(selected_a.max()),
        'feasible':True,'global_gap_upper_bound':gap,'global_gap_pass':bool(gap<=settings['global_gap_tolerance']),
        'certificate':certificate,'allocation':file_record(folder/'allocation.npz'),
        'slurm_job_id':os.environ.get('SLURM_JOB_ID')}
    write_json_atomic(summary_path,summary)
    print(f'{label}: COMPLETE solve={optimization_seconds:.2f}s certificate={certificate_seconds:.2f}s gap<={gap:.3g}',flush=True)
    return summary


def polynomial_coverage_audit(target,error,critical):
    """Independent quadratic-sign check for the transferred endpoints."""
    largest = -np.inf
    for segment,piece in enumerate(target.pieces):
        c0,c1,z0,z1,d0,d1,d2,lo,hi = piece
        aa,bb = c0@error,c1@error
        # g>0 on negative prices; g<0 on positive prices. At zero both transfer
        # inequalities hold automatically, while continuity handles the limits.
        if segment == 0:
            aa,bb = -aa,-bb
        left,right = lo.copy(),hi.copy()
        with np.errstate(divide='ignore',invalid='ignore'):
            crossing = -aa/bb
        left = np.where(bb>0,np.maximum(left,crossing),left)
        right = np.where(bb<0,np.minimum(right,crossing),right)
        eligible = (left<=right)&((bb!=0)|(aa>0))
        c = aa*aa-critical*critical*d0
        b = 2*aa*bb-2*critical*critical*d1
        a = bb*bb-critical*critical*d2
        with np.errstate(divide='ignore',invalid='ignore'):
            vertex = -b/(2*a)
        vertex = np.where(np.isfinite(vertex)&(vertex>left)&(vertex<right),vertex,left)
        maximum = np.maximum.reduce([c+b*v+a*v*v for v in [left,right,vertex]])
        if eligible.any():
            largest = max(largest,float(np.max(maximum[eligible])))
    return {'covered':bool(largest<=0),'maximum_quadratic_violation':float(largest)}


def calibrate(state,fun,weight,observations,signs,folder,config):
    started = time.perf_counter()
    phi = state['phi']
    sqrtw = np.sqrt(weight)
    Q,R = np.linalg.qr(sqrtw[:,None]*phi,mode='reduced')
    response = observations-state['calibration_nominal']
    beta = solve_triangular(R,Q.T@(sqrtw*response))
    fitted = phi@beta
    raw_error = response-fitted
    errors = solve_triangular(R,Q.T@(sqrtw[:,None]*raw_error[:,None]*signs.T)).T
    target = TargetSupremum(fun.premium,fun.hinge,R)
    statistic_started = time.perf_counter()
    statistics = target.statistics(errors)
    statistic_seconds = time.perf_counter()-statistic_started
    k = config['bootstrap']['order_statistic']
    critical = float(np.partition(statistics,k-1)[k-1])
    audit = target.audit(errors)
    refit_error = 0.
    for b in [0,len(signs)//2,len(signs)-1]:
        refit = np.linalg.lstsq(sqrtw[:,None]*phi,sqrtw*(fitted+raw_error*signs[b]),rcond=None)[0]
        refit_error = max(refit_error,float(np.max(np.abs(refit-beta-errors[b]))))
    assert refit_error<1e-10
    error = beta-BETA
    transferred_statistic = max(target.statistics(-error,absolute=False,segments=(0,))[0],
        target.statistics(error,absolute=False,segments=(1,2))[0])
    residual_statistic = target.statistics(error)[0]
    coverage_margin = critical-transferred_statistic
    covered = None if abs(coverage_margin)<1e-8 else bool(coverage_margin>0)
    polynomial_audit = polynomial_coverage_audit(target,error,critical)
    if covered is not None and abs(polynomial_audit['maximum_quadratic_violation'])>1e-10:
        assert covered == polynomial_audit['covered']
    folder.mkdir(parents=True,exist_ok=True)
    save_arrays_atomic(folder/'band.npz',beta=beta,triangular=R,critical=np.array(critical),
        bootstrap_statistics=statistics,bootstrap_coefficient_errors=errors,weights=weight)
    Q0 = np.linalg.qr(phi,mode='reduced')[0]
    retention = np.linalg.eigvalsh(Q0.T@(weight[:,None]*Q0)).min()
    diagnostics = {'seconds':time.perf_counter()-started,'statistic_seconds':statistic_seconds,
        'critical':critical,'rank':4,'minimum_information_retention':float(retention),
        'fraction_clipped':float(np.mean(weight<1)),'transferred_coverage':covered,
        'coverage_margin':float(coverage_margin),'residual_coverage':bool(residual_statistic<=critical),
        'residual_coverage_margin':float(critical-residual_statistic),
        'target_audit':audit,'independent_refit_max_error':refit_error,
        'polynomial_coverage_audit':polynomial_audit,'band':file_record(folder/'band.npz')}
    write_json_atomic(folder/'calibration.json',diagnostics)
    return diagnostics,BandObjective(fun,'lower',beta,R,critical)


def run(config,output,repetition):
    total_started = time.perf_counter()
    contract,state,fun = load(config,output)
    references = {}
    reference_started = time.perf_counter()
    for name in ['truth','nominal']:
        references[name] = solve(BandObjective(fun,name),output/'references'/name,
            config['optimizer'],config['certificate'],name)
    reference_seconds = time.perf_counter()-reference_started
    folder = output/'repetitions'/f'{repetition:06d}'
    folder.mkdir(parents=True,exist_ok=True)
    innovation = np.random.default_rng(np.random.SeedSequence([config['seeds']['observations'],repetition])).standard_normal(config['n'])
    rng = np.random.default_rng(np.random.SeedSequence([config['seeds']['multipliers'],repetition]))
    signs = 2*rng.integers(0,2,size=(config['bootstrap']['B'],config['n']),dtype=np.int8).astype(float)-1
    responses = state['calibration_truth'][None,:]+state['noise_sd']*innovation
    save_arrays_atomic(folder/'responses.npz',innovation=innovation,responses=responses,
        multiplier_sha256=np.array(hashlib.sha256(signs.tobytes()).hexdigest()))
    reference_actions = np.load(checked(references['truth']['allocation']),allow_pickle=False)['selected_actions']
    rows = []
    repetition_started = time.perf_counter()
    for setting,noise_name in enumerate(config['noise_settings']):
        for j,method in enumerate(METHODS):
            arm = folder/f'{noise_name}__{method}'
            if (arm/'result.json').exists():
                saved = read(arm/'result.json')
                checked(saved['allocation'])
                checked(saved['calibration']['band'])
                rows.append(saved)
                continue
            tau = None if j==0 else config['kappas'][j-1]*config['p']/config['n']
            weight = np.ones(config['n']) if tau is None else np.minimum(1.,tau/state['leverage'])
            calibration,obj = calibrate(state,fun,weight,responses[setting],signs,arm,config)
            print(f'{noise_name}/{method}: calibrated in {calibration["seconds"]:.2f}s; critical={calibration["critical"]:.6f}; coverage={calibration["transferred_coverage"]}',flush=True)
            result = solve(obj,arm,config['optimizer'],config['certificate'],noise_name+'/'+method)
            true_value = result['selected_true_profit']
            regret_low = max(0.,references['truth']['selected_true_profit']-true_value)
            regret_high = max(0.,references['truth']['certificate']['upper_bound']-true_value)
            parts_at_reference = obj.components(reference_actions)
            full_width = float(np.mean(parts_at_reference['upper']-parts_at_reference['objective']))
            guarantee = full_width+references['truth']['global_gap_upper_bound']+result['global_gap_upper_bound']
            if calibration['transferred_coverage']:
                assert regret_high <= guarantee+1e-6
            saved = {**result,'noise':noise_name,'method':method,'calibration':calibration,
                'regret_interval':[regret_low,regret_high],'reference_full_width':full_width,
                'width_plus_gaps':guarantee,'repetition':repetition}
            write_json_atomic(arm/'result.json',saved)
            rows.append(saved)
            write_json_atomic(folder/'progress.json',{'completed_arms':len(rows),'total_arms':15,
                'seconds':time.perf_counter()-repetition_started})
    summary = {'repetition':repetition,'arms':rows,'references':references,
        'reference_wall_seconds_this_invocation':reference_seconds,
        'repetition_wall_seconds_this_invocation':time.perf_counter()-repetition_started,
        'calibration_seconds':sum(v['calibration']['seconds'] for v in rows),
        'optimization_seconds':sum(v['optimization_seconds'] for v in rows),
        'certificate_seconds':sum(v['certificate_seconds'] for v in rows),
        'reference_recorded_seconds':sum(v['total_seconds'] for v in references.values()),
        'total_wall_seconds_this_invocation':time.perf_counter()-total_started,
        'peak_memory_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'completed_arms':len(rows),'all_feasible':all(v['feasible'] for v in rows),
        'gap_pass_arms':sum(v['global_gap_pass'] for v in rows),
        'unknown_coverage_arms':sum(v['calibration']['transferred_coverage'] is None for v in rows),
        'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'contract':file_record(output/'contract.json')}
    write_json_atomic(folder/'summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['arms','references']},indent=2),flush=True)


def smoke(config,output):
    _,opt,cal,fun,calfun = data(config)
    fun = fun.subset(np.arange(96))
    phi = features(calfun.premium,calfun.hinge,cal.U.to_numpy())
    Q,R = np.linalg.qr(phi,mode='reduced')
    rng = np.random.default_rng(123)
    errors = solve_triangular(R,rng.normal(size=(4,19))).T
    target = TargetSupremum(fun.premium,fun.hinge,R)
    audit = target.audit(errors,draws=19,customers=96)
    values = target.statistics(errors)
    critical = float(np.max(values))
    obj = BandObjective(fun,'lower',BETA,R,critical)
    settings = {**config['optimizer'],'max_steps':300}
    results = {name:solve(BandObjective(fun,name) if name!='lower' else obj,output/name,
        settings,config['certificate'],'smoke/'+name) for name in ['truth','nominal','lower']}
    write_json_atomic(output/'smoke.json',{'target_audit':audit,'results':results})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--stage',choices=['prepare','run','pilot','smoke'],required=True)
    parser.add_argument('--repetition',type=int,default=0)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    config = read(args.config)
    output = args.output or Path(config['output'])
    if args.stage=='smoke':
        if args.output is None:
            raise ValueError('A separate explicit smoke output directory is required')
        smoke(config,output)
    elif args.stage=='prepare':
        prepare(config,args.config,output)
    elif args.stage=='pilot':
        prepare(config,args.config,output)
        run(config,output,args.repetition)
    else:
        run(config,output,args.repetition)


if __name__=='__main__':
    main()

