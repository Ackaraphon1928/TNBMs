"""The v3 scoring functions, preserved verbatim, followed by TNBM-only CV."""
import json, time, hashlib, platform
from pathlib import Path
from dataclasses import replace, asdict
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import t as student_t
from trajectory_v4 import (Config, MONTHS, METRICS, SITES, INPUTS, baseline,
                           masked_mean, table_arrays, TNBMTrajectory)

def crps_samples(draws,y):
    """Empirical predictive CRPS: E|X-y|-.5 E|X-X'|, V-statistic denominator M².

    draws:(n,M,...), y:(n,...). Missing labels must be masked by the caller.
    Sorting computes the pair term without an M×M tensor per cell.
    """
    a=np.sort(draws,axis=1);M=a.shape[1]
    w=(2*np.arange(1,M+1)-M-1).reshape(1,M,*([1]*(a.ndim-2)))
    return np.mean(np.abs(draws-y[:,None]),axis=1)-np.sum(w*a,axis=1)/M**2

def training_scale(Y):
    """V2 normalization: native observed outer-training SD per horizon/outcome."""
    return np.maximum(np.nanstd(Y,axis=0,ddof=1),np.tile([.005,.005,1.],(5,1)))

def point_losses(draws,y,scale,target_mask=None,return_details=False):
    """V2's six metrics, plus whole observed-trajectory Energy as a diagnostic.

    The primary Energy is per visit, across three outcomes, divided by sqrt(3).
    Variogram uses p=.5 and the ten within-outcome time pairs. No unknown label
    contributes to any denominator. All methods use identical masks/scales.
    """
    draws=np.asarray(draws,float);y=np.asarray(y,float)
    M=np.isfinite(y) if target_mask is None else np.asarray(target_mask,bool)
    if M.shape!=y.shape or np.any(M&~np.isfinite(y)):raise ValueError('Invalid scoring mask')
    if draws.shape[0]!=len(y) or draws.shape[2:]!=(5,3) or not np.isfinite(draws).all():
        raise ValueError('Complete finite trajectory draws required')
    scale=np.asarray(scale,float).reshape(5,3)
    a=draws/scale;b=np.where(M,y,0.)/scale
    cp=crps_samples(a,b)
    ma=np.abs(np.median(a,axis=1)-b)
    visit=M.all(2);es=np.full((len(y),5),np.nan);joint=np.full(len(y),np.nan)
    D=draws.shape[1]
    for i in range(len(y)):
        for j in np.flatnonzero(visit[i]):
            samples=a[i,:,j]
            es[i,j]=(np.linalg.norm(samples-b[i,j],axis=1).mean()-.5*cdist(samples,samples).mean())/np.sqrt(3)
        obs=M[i].ravel()
        if obs.any():
            samples=a[i].reshape(D,15)[:,obs];truth=b[i].ravel()[obs]
            joint[i]=(np.linalg.norm(samples-truth,axis=1).mean()-.5*cdist(samples,samples).mean())/np.sqrt(obs.sum())
    values=[];masks=[]
    for t in range(5):
        for u in range(t+1,5):
            values.append((np.mean(np.abs(a[:,:,t]-a[:,:,u])**.5,axis=1)-np.abs(b[:,t]-b[:,u])**.5)**2)
            masks.append(M[:,t]&M[:,u])
    vs=np.stack(values,axis=1);pm=np.stack(masks,axis=1)
    lo,hi=np.quantile(draws,[.05,.95],axis=1)
    coverage=(y>=lo)&(y<=hi);width=(hi-lo)/scale
    result=dict(CRPS=masked_mean(cp,M,(1,2)),Energy=masked_mean(es,visit,1),
                Variogram=masked_mean(vs,pm,(1,2)),MAE=masked_mean(ma,M,(1,2)),
                Coverage90=masked_mean(coverage,M,(1,2)),Width90=masked_mean(width,M,(1,2)),
                TrajectoryEnergy=joint)
    if return_details:
        return result,dict(mask=M,visit_mask=visit,pair_mask=pm,CRPS_cells=np.where(M,cp,np.nan),
                           native_CRPS_cells=np.where(M,crps_samples(draws,np.where(M,y,0.)),np.nan),
                           MAE_cells=np.where(M,ma,np.nan),Energy_visits=es,
                           Variogram_pairs=np.where(pm,vs,np.nan),n_cells=M.sum((1,2)),
                           n_visits=visit.sum(1),n_pairs=pm.sum((1,2)))
    return result

def paired_t_details(draws,y,X,target_mask=None):
    """V2-style descriptive reproduction of observed baseline-follow-up t statistics.

    This is not an efficacy test of Rejuran, not a model selection criterion,
    and not a substitute for a prespecified clinical analysis.
    """
    M=np.isfinite(y) if target_mask is None else np.asarray(target_mask,bool)
    b=baseline(X);rows=[]
    for site in SITES:
        for j,month in enumerate(MONTHS):
            for k,metric in enumerate(METRICS):
                use=(X.group.to_numpy()==site)&M[:,j,k];n=int(use.sum())
                if n<3:continue
                truth=y[use,j,k]-b[use,k]
                pred=draws[use,:,j,k]-b[use,k,None]
                tr=truth.mean()/max(truth.std(ddof=1)/np.sqrt(n),1e-8)
                tp=np.median(pred.mean(0)/np.maximum(pred.std(0,ddof=1)/np.sqrt(n),1e-8))
                pr=2*student_t.sf(abs(tr),n-1);pp=2*student_t.sf(abs(tp),n-1)
                rows.append(dict(site=site,month=int(month),metric=metric,n_subjects=n,
                                 t_real=float(tr),t_pred=float(tp),t_error=float(abs(tp-tr)),
                                 p_real=float(pr),p_pred=float(pp),decision_agreement=float((pr<.05)==(pp<.05))))
    return pd.DataFrame(rows)


SCORE_COLUMNS = ['CRPS', 'Energy', 'Variogram', 'MAE', 'Coverage90', 'Width90', 'TrajectoryEnergy']


def run_cv(root, config=Config(), repeat_seeds=(11, 29, 47)):
    """Same subject partitions and scoring formulas as v3; ONE TNBM per fold.

    Normalization SDs are statistics used by the scorer, never forecast model
    parameters. All future ground truths stay out of inference. No search or
    checkpoint selection uses held-out scores.
    """
    root = Path(root)
    for sub in ['results', 'results/checkpoints', 'figures']:
        (root/sub).mkdir(parents=True, exist_ok=True)
    wide = pd.read_csv(root/'data/Rejuran_Mock_v2_Wide_78.csv')
    X, Y, subjects = table_arrays(wide)
    ids = np.unique(subjects)
    manifest = dict(config=asdict(config), repeat_seeds=list(repeat_seeds), n_folds=3,
                    model='TNBM only', input_columns=INPUTS, months=MONTHS.tolist(), metrics=METRICS,
                    independent_subjects=len(ids), person_site_records=len(X),
                    observed_targets=int(np.isfinite(Y).sum()), missing_targets=int(np.isnan(Y).sum()),
                    protocol='fixed settings; 3x3 whole-subject CV; observed-only v3 scoring; no selection on test scores',
                    data_sha256=hashlib.sha256((root/'data/Rejuran_Mock_v2_Wide_78.csv').read_bytes()).hexdigest(),
                    learned_components=['TNBM tensors'], learned_non_TNBM_parameters=0,
                    decode='fixed baseline-relative bin midpoints plus R1<=R0 projection',
                    numpy=np.__version__, pandas=pd.__version__, python=platform.python_version())
    records = []; predictions = []; calibration = []; native = []; optimizer = []
    folds = []; projection = []; nll_rows = []; oof = {}; code_archive = {}; histories = {}
    elapsed = time.time()
    for repeat, split_seed in enumerate(repeat_seeds):
        partitions = np.array_split(np.random.default_rng(split_seed).permutation(ids), 3)
        draws_all = np.full((len(X), config.n_draws, 5, 3), np.nan)
        codes_all = np.full((len(X), config.n_draws, 5, 3), -1, np.int16)
        for fold, held_ids in enumerate(partitions):
            te = np.isin(subjects, held_ids); tr = ~te
            assert not set(subjects[te]) & set(subjects[tr])
            fold_cfg = replace(config, seed=config.seed+100*repeat+fold)
            start = time.time()
            model = TNBMTrajectory(fold_cfg).fit(X[tr], Y[tr], subjects[tr])
            tag = f'r{repeat}_f{fold}'
            model.save(root/f'results/checkpoints/{tag}.npz')
            histories[tag] = np.array(model.mps.history)
            codes, logp, _ = model.sample_codes(X[te], config.n_draws, 700000+100*repeat+fold)
            raw = model.codec.decode(X[te], codes, project=False)
            draws = model.codec.decode(X[te], codes)
            draws_all[te] = draws; codes_all[te] = codes
            scale = training_scale(Y[tr])
            score, detail = point_losses(draws, Y[te], scale, return_details=True)
            nll = -model.log_prob(X[te], Y[te])
            folds.append(dict(repeat=repeat, fold=fold, split_seed=split_seed,
                              training_subjects=sorted(np.unique(subjects[tr]).tolist()),
                              test_subjects=sorted(held_ids.tolist()),
                              train_observed_cells=int(np.isfinite(Y[tr]).sum()),
                              test_observed_cells=int(np.isfinite(Y[te]).sum()),
                              score_scale=scale.tolist(), checkpoint=tag+'.npz'))
            optimizer.append(dict(repeat=repeat, fold=fold, fit_seconds=time.time()-start,
                                  **{**model.mps.optimization, **model.audit}))
            lo, med, hi = np.quantile(draws, [.05, .5, .95], axis=1)
            for q, index in enumerate(np.flatnonzero(te)):
                records.append(dict(repeat=repeat, fold=fold, record_index=int(index),
                                    subject_id=subjects[index], site=X.group.iloc[index],
                                    **{k:float(v[q]) for k,v in score.items()},
                                    n_cells=int(detail['n_cells'][q]), n_visits=int(detail['n_visits'][q]),
                                    n_pairs=int(detail['n_pairs'][q])))
                nll_rows.append(dict(repeat=repeat, fold=fold, subject_id=subjects[index],
                                     record_index=int(index), site=X.group.iloc[index],
                                     observed_code_NLL=float(nll[q]), n_observed=int(detail['n_cells'][q]),
                                     NLL_per_observed_cell=float(nll[q]/detail['n_cells'][q])))
                projection.append(dict(repeat=repeat, fold=fold, record_index=int(index),
                                       subject_id=subjects[index], site=X.group.iloc[index],
                                       R1_projection_fraction=float((raw[q, ..., 1]>raw[q, ..., 0]).mean()),
                                       mean_abs_R1_projection_mm=float(np.abs(draws[q, ..., 1]-raw[q, ..., 1]).mean())))
                for j, month in enumerate(MONTHS):
                    for k, metric in enumerate(METRICS):
                        predictions.append(dict(repeat=repeat, fold=fold, record_index=int(index),
                            subject_id=subjects[index], reference_case_no=int(wide.reference_case_no.iloc[index]),
                            site=X.group.iloc[index], sex=X.sex.iloc[index],
                            age=int(X.age_baseline_years.iloc[index]), age_band=wide.age_band.iloc[index],
                            Fitzpatrick=X.Fitzpatrick.iloc[index], month=int(month), metric=metric,
                            truth=float(Y[index,j,k]), observed=bool(np.isfinite(Y[index,j,k])),
                            median=float(med[q,j,k]), mean=float(draws[q,:,j,k].mean()),
                            low90=float(lo[q,j,k]), high90=float(hi[q,j,k]),
                            normalized_CRPS=float(detail['CRPS_cells'][q,j,k]),
                            native_CRPS=float(detail['native_CRPS_cells'][q,j,k])))
            for level in [.5, .8, .9, .95]:
                lower, upper = np.quantile(draws, [(1-level)/2, (1+level)/2], axis=1)
                cov = masked_mean((Y[te]>=lower)&(Y[te]<=upper), np.isfinite(Y[te]), (1,2))
                for q, index in enumerate(np.flatnonzero(te)):
                    calibration.append(dict(repeat=repeat, subject_id=subjects[index],
                                            record_index=int(index), nominal=level, coverage=float(cov[q])))
            for j, month in enumerate(MONTHS):
                for k, metric in enumerate(METRICS):
                    use = np.isfinite(Y[te,j,k]); truth = Y[te,j,k][use]
                    p = med[use,j,k]
                    native.append(dict(repeat=repeat, fold=fold, month=int(month), metric=metric,
                                       n=int(use.sum()), sum_abs_error=float(np.abs(truth-p).sum()),
                                       sum_squared_error=float(np.square(truth-p).sum()),
                                       sum_CRPS=float(np.nansum(detail['native_CRPS_cells'][:,j,k]))))
            print(f'TNBM CV {repeat+1}/{len(repeat_seeds)}, fold {fold+1}/3: '
                  f'{len(np.unique(subjects[tr]))} train / {len(held_ids)} test subjects; '
                  f'NLL {model.mps.history[0]:.3f} -> {model.mps.optimization["final_nll"]:.3f}; '
                  f'{model.mps.optimization["iterations"]} iterations, {time.time()-start:.1f}s', flush=True)
        assert np.isfinite(draws_all).all() and (codes_all>=0).all()
        oof[f'r{repeat}'] = draws_all.astype(np.float32)
        code_archive[f'r{repeat}'] = codes_all
    rec = pd.DataFrame(records)
    subject_repeat = rec.groupby(['subject_id','repeat'], as_index=False)[SCORE_COLUMNS].mean()
    subject = subject_repeat.groupby('subject_id', as_index=False)[SCORE_COLUMNS].mean()
    summary = subject[SCORE_COLUMNS].mean().to_frame().T
    summary.insert(0, 'model', 'TNBM')
    rng = np.random.default_rng(config.seed+990)
    boots = subject[SCORE_COLUMNS].to_numpy()[rng.integers(0, len(subject), (3000,len(subject)))].mean(axis=1)
    intervals = pd.DataFrame(dict(metric=SCORE_COLUMNS, estimate=summary[SCORE_COLUMNS].iloc[0].to_numpy(),
                                 low95=np.quantile(boots,.025,axis=0), high95=np.quantile(boots,.975,axis=0),
                                 interpretation='descriptive subject-cluster bootstrap; CV training sets overlap'))
    pred = pd.DataFrame(predictions)
    cal = pd.DataFrame(calibration).groupby(['subject_id','nominal'], as_index=False).coverage.mean()
    nt = pd.DataFrame(native).groupby(['month','metric'], as_index=False)[['n','sum_abs_error','sum_squared_error','sum_CRPS']].sum()
    nt['MAE_native'] = nt.sum_abs_error/nt.n
    nt['RMSE_native'] = np.sqrt(nt.sum_squared_error/nt.n)
    nt['CRPS_native'] = nt.sum_CRPS/nt.n
    nt = nt.rename(columns={'n':'evaluation_events'})
    nt['unique_records'] = [int(np.isfinite(Y[:,list(MONTHS).index(t),METRICS.index(k)]).sum()) for t,k in zip(nt.month,nt.metric)]
    nt['unique_subjects'] = [int(len(np.unique(subjects[np.isfinite(Y[:,list(MONTHS).index(t),METRICS.index(k)])]))) for t,k in zip(nt.month,nt.metric)]
    for name, table in [('record_scores',rec),('subject_repeat_scores',subject_repeat),('subject_scores',subject),
                        ('summary',summary),('score_intervals',intervals),('oof_predictions_long',pred),
                        ('calibration',cal),('native_unit_scores',nt),('optimizer_status',pd.DataFrame(optimizer)),
                        ('projection_audit',pd.DataFrame(projection)),('oof_code_nll',pd.DataFrame(nll_rows))]:
        table.to_csv(root/f'results/{name}.csv', index=False)
    np.savez_compressed(root/'results/oof_TNBM_draws.npz', **oof, truth=Y, mask=np.isfinite(Y),
                        subject_id=np.asarray(subjects,dtype=str), site=X.group.to_numpy(dtype=str),
                        months=MONTHS, metrics=np.array(METRICS))
    np.savez_compressed(root/'results/oof_TNBM_codes.npz', **code_archive)
    np.savez_compressed(root/'results/training_histories.npz', **histories)
    paired_t_details(oof['r0'],Y,X).to_csv(root/'results/paired_t_descriptive.csv',index=False)
    (root/'results/fold_manifest.json').write_text(json.dumps(folds,indent=2))
    manifest['elapsed_seconds'] = time.time()-elapsed
    (root/'results/run_manifest.json').write_text(json.dumps(manifest,indent=2))
    return summary

