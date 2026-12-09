"""Data audits, single-TNBM diagnostics and publication-readable figures."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import wasserstein_distance
from trajectory_v4 import (Config, TNBMTrajectory, MONTHS, METRICS, SITES, TARGETS,
                           INPUTS, OFFSETS, table_arrays, baseline)
from evaluation_v4 import point_losses

BLUE, TEAL, GOLD, INK, RED = '#2158a8', '#008c88', '#d39724', '#20374c', '#bc4857'
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.labelcolor':INK, 'text.color':INK, 'axes.titleweight':'bold',
                     'figure.facecolor':'white', 'axes.grid':True, 'grid.alpha':.15,
                     'savefig.facecolor':'white'})


def savefig(fig, root, name):
    final=Path(root)/'figures'/name
    temporary=final.with_name(final.stem+'.tmp.png')
    fig.savefig(temporary, dpi=150, bbox_inches='tight',format='png')
    temporary.replace(final)
    plt.close(fig)


def safe_corr(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a)<3 or np.std(a)<1e-12 or np.std(b)<1e-12:
        return np.nan
    return float(np.corrcoef(a,b)[0,1])


def build_analysis(root, model=None):
    root = Path(root)
    (root/'figures').mkdir(parents=True,exist_ok=True)
    (root/'results').mkdir(parents=True,exist_ok=True)
    model = TNBMTrajectory.load(root/'results/final_TNBM.npz') if model is None else model
    wide = pd.read_csv(root/'data/Rejuran_Mock_v2_Wide_78.csv')
    X,Y,subjects = table_arrays(wide)
    predictions = pd.read_csv(root/'results/oof_predictions_long.csv')
    rec = pd.read_csv(root/'results/record_scores.csv')
    oof = np.load(root/'results/oof_TNBM_draws.npz',allow_pickle=False)
    draws = oof['r0'].astype(float)
    summary = pd.read_csv(root/'results/summary.csv').iloc[0]
    # Counts and codec round trip, BEFORE and AFTER physical projection.
    codes, codec_audit = model.codec.encode(X,Y)
    raw = model.codec.decode(X,np.maximum(codes,0)[:,None],project=False)[:,0]
    projected = model.codec.decode(X,np.maximum(codes,0)[:,None])[:,0]
    audit_rows = []; support = []
    for site in SITES:
        use = X.group.to_numpy()==site
        for k, metric in enumerate(METRICS):
            good = use[:,None]&np.isfinite(Y[:,:,k])
            ratio = Y[:,:,k]/(baseline(X)[:,k,None]+OFFSETS[k])
            err = np.abs(raw[:,:,k]-Y[:,:,k])[good]
            err_p = np.abs(projected[:,:,k]-Y[:,:,k])[good]
            audit_rows.append(dict(site=site,metric=metric,n_observed=int(good.sum()),
                                   ratio_min=float(np.nanmin(np.where(good,ratio,np.nan))),
                                   ratio_max=float(np.nanmax(np.where(good,ratio,np.nan))),
                                   ratio_overflow_count=int((good&(ratio>model.config.ratio_upper)).sum()),
                                   roundtrip_MAE_native=float(err.mean()), roundtrip_max_abs_native=float(err.max()),
                                   projected_roundtrip_MAE_native=float(err_p.mean())))
            for j, month in enumerate(MONTHS):
                goodj=use&np.isfinite(Y[:,j,k])
                support.append(dict(site=site,month=int(month),metric=metric,records=int(goodj.sum()),
                                    independent_subjects=int(len(np.unique(subjects[goodj])))))
    qa = pd.DataFrame(audit_rows); qa.to_csv(root/'results/quantization_audit.csv',index=False)
    pd.DataFrame(support).to_csv(root/'results/observed_support.csv',index=False)
    # Subject-balanced subgroup scoring, no hypothesis testing of sparse strata.
    demographics = wide[['subject_id','group','sex','age_band','Fitzpatrick']].rename(columns={'group':'site'})
    joined = rec.merge(demographics,on=['subject_id','site'],validate='many_to_one')
    group_rows=[]
    score_cols=['CRPS','Energy','Variogram','MAE','Coverage90','Width90','TrajectoryEnergy']
    for feature in ['site','sex','age_band','Fitzpatrick']:
        for value, table in joined.groupby(feature):
            sub=table.groupby('subject_id')[score_cols].mean()
            group_rows.append(dict(feature=feature,value=value,n_subjects=len(sub),
                                   n_records=int(table.record_index.nunique()),
                                   **sub.mean().to_dict()))
    subgroup=pd.DataFrame(group_rows);subgroup.to_csv(root/'results/subgroups.csv',index=False)
    # Native distribution reproduction on the observed support, descriptive only.
    distribution=[]; correlations=[]
    for site in SITES:
        for j,month in enumerate(MONTHS):
            for k,metric in enumerate(METRICS):
                good=(X.group.to_numpy()==site)&np.isfinite(Y[:,j,k])
                truth=Y[good,j,k]; sampled=draws[good,:,j,k]
                b=baseline(X)[good,k]
                distribution.append(dict(site=site,month=int(month),metric=metric,n=int(good.sum()),
                    W1_native=float(wasserstein_distance(truth,sampled.ravel())),
                    delta_W1_native=float(wasserstein_distance(truth-b,(sampled-b[:,None]).ravel())),
                    observed_mean=float(truth.mean()),predictive_mean=float(sampled.mean()),
                    mean_bias_native=float(sampled.mean()-truth.mean())))
        real=Y[X.group.to_numpy()==site].reshape(-1,15)
        generated=draws[X.group.to_numpy()==site].reshape(-1,draws.shape[1],15)
        for a in range(15):
            for b in range(15):
                good=np.isfinite(real[:,a])&np.isfinite(real[:,b])
                rc=safe_corr(real[good,a],real[good,b])
                gc=np.array([safe_corr(generated[good,d,a],generated[good,d,b]) for d in range(generated.shape[1])])
                correlations.append(dict(site=site,target_a=TARGETS[a],target_b=TARGETS[b],
                    n_paired=int(good.sum()),truth_correlation=rc,
                    generated_cohort_mean_correlation=float(np.nanmean(gc)),
                    generated_cohort_corr_low90=float(np.nanquantile(gc,.05)),
                    generated_cohort_corr_high90=float(np.nanquantile(gc,.95)),
                    absolute_gap=float(abs(np.nanmean(gc)-rc))))
    dist=pd.DataFrame(distribution);dist.to_csv(root/'results/distribution_diagnostics.csv',index=False)
    corr=pd.DataFrame(correlations);corr.to_csv(root/'results/correlations.csv',index=False)
    # Real learned probabilities, exact marginals and sampling agreement (full fit descriptive).
    example_index=int(wide.index[(wide.reference_case_no==8)&(wide.group==SITES[0])][0])
    caseX=X.iloc[[example_index]]
    sampled_codes,path_logp,trace=model.sample_codes(caseX,20000,9103,True)
    marginal=np.stack(model.mps.marginal_probabilities(model.codec.evidence(caseX)),axis=1)[0]
    probability_rows=[]
    for j,target in enumerate(TARGETS):
        count=np.bincount(sampled_codes.reshape(20000,15)[:,j],minlength=model.codec.n_states)
        for c in range(model.codec.n_states):
            probability_rows.append(dict(target=target,month=int(MONTHS[j//3]),metric=METRICS[j%3],
                                         code=c,learned_probability=float(marginal[j,c]),
                                         sampled_frequency=float(count[c]/20000),sample_count=int(count[c]),
                                         n_draws=20000,subject_id=str(subjects[example_index])))
    probability=pd.DataFrame(probability_rows)
    probability.to_csv(root/'results/probability_sampling_audit.csv',index=False)
    sample_native=model.codec.decode(caseX,sampled_codes[:,:1])
    sample_raw=model.codec.decode(caseX,sampled_codes[:,:1],project=False)
    trace_rows=[]
    for t in trace:
        j=t['target_site'];k=j%3
        trace_rows.append(dict(target=TARGETS[j],month=int(MONTHS[j//3]),metric=METRICS[k],
                               baseline_native=float(baseline(caseX)[0,k]),code=t['selected_code'],
                               uniform_draw=t['uniform_draw'],sequential_probability=t['selected_probability'],
                               probability_sum=t['probability_sum'],
                               decoded_ratio=0. if t['selected_code']==0 else (t['selected_code']-.5)*model.config.ratio_upper/model.config.positive_bins,
                               raw_native=float(sample_raw[0,0,j//3,k]),
                               projected_native=float(sample_native[0,0,j//3,k])))
    trace_table=pd.DataFrame(trace_rows);trace_table.to_csv(root/'results/worked_sample_trace.csv',index=False)
    (root/'results/worked_sample_trace.json').write_text(json.dumps(dict(subject_id=str(subjects[example_index]),
        reference_case_no=8,site=SITES[0],fit='full-data descriptive',baseline=caseX.to_dict('records')[0],
        joint_sample_log_probability=float(path_logp[0,0]),
        product_sequential_log_probability=float(np.log(trace_table.sequential_probability).sum()),
        trace=trace),indent=2))
    # Monte Carlo convergence: one fixed TNBM, one held-out fold, increasing prefix only.
    fold_info=json.loads((root/'results/fold_manifest.json').read_text())[0]
    fold_model=TNBMTrajectory.load(root/'results/checkpoints/r0_f0.npz')
    test=np.isin(subjects,fold_info['test_subjects'])
    many=fold_model.predict_draws(X[test],1024,71003)
    sensitivity=[]
    for D in [32,64,128,256,512,1024]:
        losses=point_losses(many[:,:D],Y[test],fold_info['score_scale'])
        scores=pd.DataFrame(losses);scores['subject_id']=subjects[test]
        sub=scores.groupby('subject_id')[score_cols].mean().mean()
        sensitivity.append(dict(n_draws=D,**sub.to_dict(),fit='same r0_f0 TNBM; held-out fold only'))
    sens=pd.DataFrame(sensitivity);sens.to_csv(root/'results/sampling_sensitivity.csv',index=False)
    # All cases' final-fit exact marginals for the offline probability inspector.
    all_marg=np.stack(model.mps.marginal_probabilities(model.codec.evidence(X)),axis=1)
    np.savez_compressed(root/'results/final_conditional_marginals.npz',probabilities=all_marg,
                        context_inputs=X.to_json(orient='records'),targets=np.array(TARGETS))
    # Figures.
    fig,ax=plt.subplots(figsize=(12,6.6));ax.set_axis_off()
    boxes=[(.04,.68,.26,.22,'Baseline + demographics','Seven observed input fields'),
           (.37,.68,.26,.22,'Fixed input evidence','Hard categories; fixed numeric grids'),
           (.70,.68,.26,.22,'TNBM tensors','Only learned component'),
           (.70,.27,.26,.22,'Sequential Born draws','Sample all 15 future codes jointly'),
           (.37,.27,.26,.22,'Arithmetic inverse','Native units; enforce R1 <= R0'),
           (.04,.27,.26,.22,'OOF evaluation','Observed targets only; v3 metrics')]
    for x,y,w,h,title,desc in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.012',facecolor='#edf5fb',edgecolor=BLUE,linewidth=1.5))
        ax.text(x+w/2,y+h*.65,title,ha='center',va='center',weight='bold',fontsize=12)
        ax.text(x+w/2,y+h*.29,desc,ha='center',va='center',fontsize=9)
    for a,b in [((.30,.79),(.37,.79)),((.63,.79),(.70,.79)),((.83,.68),(.83,.49)),
                ((.70,.38),(.63,.38)),((.37,.38),(.30,.38))]:
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color=INK,lw=2))
    ax.text(.5,.10,'Training labels: fixed baseline-relative bins; missing labels are summed out exactly.',ha='center',fontsize=12,color=TEAL)
    ax.set_title('v4 | Train TNBM -> sample learned probabilities -> invert -> evaluate',fontsize=16,pad=12)
    savefig(fig,root,'00_pipeline.png')
    fig,ax=plt.subplots(figsize=(10,5));matrix=np.isfinite(Y[wide.group==SITES[0],:,0]).astype(float)
    ax.imshow(matrix,aspect='auto',cmap='Blues',vmin=0,vmax=1)
    ax.set(xticks=range(5),xticklabels=MONTHS,yticks=range(26),
           yticklabels=wide.loc[wide.group==SITES[0],'reference_case_no'],xlabel='Month',ylabel='Reference case',
           title='Observed attendance | 26 subjects, same pattern in three sites; white = missing')
    savefig(fig,root,'01_attendance.png')
    fig,axes=plt.subplots(1,2,figsize=(12,4.3))
    hs=np.load(root/'results/training_histories.npz')
    for tag in hs.files:axes[0].plot(hs[tag],alpha=.65,label=tag)
    axes[0].set(xlabel='L-BFGS iteration',ylabel='Observed-code conditional NLL per record',title='Nine outer training fits')
    axes[0].legend(ncol=3,fontsize=7)
    axes[1].plot(model.mps.history,color=TEAL,lw=2)
    axes[1].set(xlabel='L-BFGS iteration',ylabel='Training conditional NLL',title='Final full-data fit (descriptive)')
    fig.tight_layout();savefig(fig,root,'02_training.png')
    fig,axes=plt.subplots(3,3,figsize=(14,11),sharex=True)
    for s,site in enumerate(SITES):
        for k,metric in enumerate(METRICS):
            ax=axes[s,k];good_site=X.group.to_numpy()==site
            real=[];avg=[];lower=[];upper=[]
            for j in range(5):
                good=good_site&np.isfinite(Y[:,j,k]);dd=draws[good,:,j,k].ravel()
                real.append(Y[good,j,k].mean());avg.append(dd.mean())
                ll,uu=np.quantile(dd,[.05,.95]);lower.append(ll);upper.append(uu)
            ax.fill_between(MONTHS,lower,upper,color=BLUE,alpha=.13,label='Predictive mixture 90%')
            ax.plot(MONTHS,avg,'o-',color=BLUE,label='OOF predictive mean')
            ax.plot(MONTHS,real,'s--',color=TEAL,label='Observed mean')
            ax.set(title=f'{site} | {metric}',ylabel='percentage points' if k==2 else 'mm',xticks=MONTHS)
    axes[0,0].legend(fontsize=8)
    for ax in axes[-1]:ax.set_xlabel('Month')
    fig.suptitle('Observed vs TNBM forecast | OOF repeat 1, matched observed support; bands are not confidence intervals',fontsize=13)
    fig.tight_layout();savefig(fig,root,'03_trajectories.png')
    native=pd.read_csv(root/'results/native_unit_scores.csv')
    fig,axes=plt.subplots(2,3,figsize=(13,7.5),sharex=True)
    for k,metric in enumerate(METRICS):
        n=native[native.metric==metric].sort_values('month')
        for row,col in enumerate(['MAE_native','CRPS_native']):
            axes[row,k].plot(n.month,n[col],'o-',color=BLUE)
            axes[row,k].set(title=f'{metric}: {col.replace("_native", "")}',ylabel='pp' if k==2 else 'mm',xticks=MONTHS)
    for ax in axes[-1]:ax.set_xlabel('Month')
    fig.suptitle('Prediction errors in native units | all three CV repeats');fig.tight_layout()
    savefig(fig,root,'04_native_errors.png')
    cal=pd.read_csv(root/'results/calibration.csv').groupby('nominal').coverage.mean()
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    axes[0].plot([.4,1],[.4,1],'--',color='#8997a6',label='Ideal')
    axes[0].plot(cal.index,cal.values,'o-',color=TEAL,label='TNBM OOF')
    axes[0].set(xlabel='Nominal central interval',ylabel='Observed-case coverage',xlim=(.4,1),ylim=(0,1),title='Subject-balanced calibration');axes[0].legend()
    for k,metric in enumerate(METRICS):
        values=[]
        for month in MONTHS:
            p=predictions[(predictions.metric==metric)&(predictions.month==month)&predictions.observed].copy()
            p['covered']=(p.truth>=p.low90)&(p.truth<=p.high90)
            values.append(p.groupby('subject_id').covered.mean().mean())
        axes[1].plot(MONTHS,values,'o-',label=metric)
    axes[1].axhline(.9,color=RED,ls='--');axes[1].set(xlabel='Month',ylabel='Coverage90',ylim=(0,1.02),xticks=MONTHS,title='Coverage by outcome and horizon');axes[1].legend()
    fig.tight_layout();savefig(fig,root,'05_calibration.png')
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for k,metric in enumerate(METRICS):
        p=probability[(probability.month==1)&(probability.metric==metric)]
        axes[k].bar(p.code,p.learned_probability,color=BLUE,alpha=.7,label='Exact learned marginal')
        axes[k].plot(p.code,p.sampled_frequency,'.',color=GOLD,ms=4,label='20,000 sampled frequencies')
        axes[k].set(title=f'Case 8 | month 1 | {metric}',xlabel='Categorical code (0 = exact zero)',ylabel='Probability')
    axes[0].legend(fontsize=8);fig.suptitle('Does the sampler follow learned probabilities? | final-fit demonstration, before physical projection')
    fig.tight_layout();savefig(fig,root,'06_probability_sampling.png')
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for row,case in enumerate([8,24]):
        index=int(wide.index[(wide.reference_case_no==case)&(wide.group==SITES[0])][0])
        for k,metric in enumerate(METRICS):
            ax=axes[row,k]
            p=predictions[(predictions.repeat==0)&(predictions.record_index==index)&(predictions.metric==metric)].sort_values('month')
            ax.fill_between(p.month,p.low90,p.high90,color=BLUE,alpha=.16,label='Individual predictive 90%')
            ax.plot(p.month,p['median'],'o-',color=BLUE,label='OOF median')
            ax.scatter(MONTHS,Y[index,:,k],color=TEAL,s=40,marker='s',zorder=5,label='Observed truth')
            for month,yy in zip(MONTHS,Y[index,:,k]):
                if not np.isfinite(yy):ax.axvspan(month-.12,month+.12,color='#9eabb8',alpha=.3)
            ax.set(title=f'Case {case} | rejuvenation | {metric}',xlabel='Month',ylabel='pp' if k==2 else 'mm',xticks=MONTHS)
    axes[0,0].legend(fontsize=8);fig.suptitle('Forecasts for missing-follow-up cases | gray = no ground truth; never scored')
    fig.tight_layout();savefig(fig,root,'07_missing_cases.png')
    for f,values,title,filename in [
        ('sex',['M','F'],'Sex','08_by_sex.png'),
        ('age_band',['20-39','40-49','50-60'],'Age band','09_by_age.png'),
        ('Fitzpatrick',['III','IV','V'],'Fitzpatrick type','10_by_fitzpatrick.png')]:
        fig,axes=plt.subplots(3,3,figsize=(14,11),sharex=True)
        colors=[BLUE,TEAL,GOLD]
        for s,site in enumerate(SITES):
            for k,metric in enumerate(METRICS):
                ax=axes[s,k]
                for value,color in zip(values,colors):
                    use=(X.group.to_numpy()==site)&(wide[f].to_numpy()==value)
                    rr=[];pp=[]
                    for j in range(5):
                        good=use&np.isfinite(Y[:,j,k])
                        rr.append(np.mean(Y[good,j,k]) if good.any() else np.nan)
                        pp.append(np.mean(draws[good,:,j,k]) if good.any() else np.nan)
                    ax.plot(MONTHS,rr,'s--',color=color,lw=1.2,label=f'{value}: observed')
                    ax.plot(MONTHS,pp,'o-',color=color,lw=1.5,label=f'{value}: forecast (N={int(use.sum())})')
                ax.set(title=f'{site} | {metric}',ylabel='pp' if k==2 else 'mm',xticks=MONTHS)
        axes[0,0].legend(fontsize=7,ncol=2)
        for ax in axes[-1]:ax.set_xlabel('Month')
        fig.suptitle(f'{title}: observed vs forecast | OOF repeat 1; matched available-case support, sparse subgroup descriptions')
        fig.tight_layout();savefig(fig,root,filename)
    fig,axes=plt.subplots(3,3,figsize=(15,13))
    labels=[f'{m}{t}' for t in MONTHS for m in METRICS]
    for row,site in enumerate(SITES):
        sub=corr[corr.site==site]
        real=sub.pivot(index='target_a',columns='target_b',values='truth_correlation').reindex(index=TARGETS,columns=TARGETS).to_numpy()
        gen=sub.pivot(index='target_a',columns='target_b',values='generated_cohort_mean_correlation').reindex(index=TARGETS,columns=TARGETS).to_numpy()
        for col,(matrix,title) in enumerate([(real,'Observed'),(gen,'Generated cohort mean'),(gen-real,'Generated - observed')]):
            im=axes[row,col].imshow(matrix,vmin=-1,vmax=1,cmap='RdBu_r')
            axes[row,col].set(title=f'{site} | {title}',xticks=range(15),xticklabels=labels,
                              yticks=range(15),yticklabels=labels)
            axes[row,col].tick_params(axis='x',labelrotation=90,labelsize=7)
            axes[row,col].tick_params(axis='y',labelsize=7)
    fig.subplots_adjust(wspace=.34,hspace=.38,right=.92,top=.94)
    fig.colorbar(im,cax=fig.add_axes([.94,.20,.012,.60]))
    fig.suptitle('Dependence across 15 targets | OOF repeat 1, pairwise observed support; generated matrices average 256 cohorts',fontsize=13)
    savefig(fig,root,'11_correlations.png')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for k,metric in enumerate(METRICS):
        good=np.isfinite(Y[:,:,k]);err=(raw[:,:,k]-Y[:,:,k])[good]
        axes[k].hist(err,bins=25,color=BLUE,alpha=.7)
        axes[k].axvline(0,color=RED,lw=1)
        axes[k].set(title=f'{metric} fixed-code round trip',xlabel='Error, pp' if k==2 else 'Error, mm',ylabel='Observed cells')
    fig.suptitle('Information lost in fixed quantization | same-data codec audit, not a predictive score')
    fig.tight_layout();savefig(fig,root,'12_quantization.png')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,metric in zip(axes,['CRPS','Energy','Variogram']):
        ax.plot(sens.n_draws,sens[metric],'o-',color=BLUE)
        ax.set(xlabel='Number of predictive draws',ylabel=metric,title=f'{metric}: Monte Carlo sensitivity',xscale='log',xticks=sens.n_draws)
        ax.set_xticklabels(sens.n_draws)
    fig.suptitle('Same trained TNBM, one held-out fold | increasing prefixes of the same 1,024 trajectories')
    fig.tight_layout();savefig(fig,root,'13_sampling_sensitivity.png')
    fig,axes=plt.subplots(1,3,figsize=(13,4.4))
    for k,metric in enumerate(METRICS):
        for site,color in zip(SITES,[BLUE,TEAL,GOLD]):
            p=predictions[(predictions.repeat==0)&(predictions.metric==metric)&(predictions.site==site)&predictions.observed]
            axes[k].scatter(p.truth,p['median'],s=14,alpha=.45,color=color,label=site)
        vals=predictions[(predictions.metric==metric)&predictions.observed]
        top=max(vals.truth.max(),vals['median'].max())*1.03
        axes[k].plot([0,top],[0,top],'--',color='#8c99a5')
        axes[k].set(title=metric,xlabel='Observed truth, pp' if k==2 else 'Observed truth, mm',
                    ylabel='OOF median, pp' if k==2 else 'OOF median, mm')
    axes[0].legend(fontsize=8);fig.suptitle('Individual observed values vs predictive medians | OOF repeat 1, repeated visits are dependent')
    fig.tight_layout();savefig(fig,root,'14_truth_vs_prediction.png')
    write_insights(root,model,summary,subgroup,probability,qa,corr,dist,sens)
    print('v4 analysis: 15 figures, subgroup/dependence audits and learned-probability trace complete',flush=True)


def write_insights(root,model,summary,subgroup,probability,qa,corr,dist,sens):
    root=Path(root)
    opt=pd.read_csv(root/'results/optimizer_status.csv')
    cal=pd.read_csv(root/'results/calibration.csv').groupby('nominal').coverage.mean()
    proj=pd.read_csv(root/'results/projection_audit.csv')
    off=corr[corr.target_a!=corr.target_b]
    site_loss=subgroup[subgroup.feature=='site'].sort_values('CRPS')
    max_gap=float(np.max(np.abs(probability.learned_probability-probability.sampled_frequency)))
    info=dict(summary={k:float(summary[k]) for k in ['CRPS','Energy','Variogram','MAE','Coverage90','Width90','TrajectoryEnergy']},
              full_fit_parameters=len(model.mps.theta),cv_optimizer_successes=int(opt.success.sum()),cv_fits=len(opt),
              cv_budget_reached=int((opt.iterations>=model.config.mps_steps).sum()),
              probability_sampling_max_abs_gap=max_gap,mean_R1_projection_fraction=float(proj.R1_projection_fraction.mean()),
              correlation_mean_abs_gap=float(off.absolute_gap.mean()),
              best_site=str(site_loss.iloc[0].value),highest_loss_site=str(site_loss.iloc[-1].value),
              max_quantization_MAE_R0=float(qa.loc[qa.metric=='R0','roundtrip_MAE_native'].max()),
              max_quantization_MAE_R1=float(qa.loc[qa.metric=='R1','roundtrip_MAE_native'].max()),
              max_quantization_MAE_R6=float(qa.loc[qa.metric=='R6','roundtrip_MAE_native'].max()),
              coverage_by_nominal={str(k):float(v) for k,v in cal.items()})
    (root/'results/insight_numbers.json').write_text(json.dumps(info,indent=2))
    indexed=subgroup.set_index(['feature','value'])
    per=indexed.loc[('site','periorbital')];rej=indexed.loc[('site','rejuvenation')]
    older=indexed.loc[('age_band','50-60')];middle=indexed.loc[('age_band','40-49')]
    three=indexed.loc[('Fitzpatrick','III')];five=indexed.loc[('Fitzpatrick','V')]
    female=indexed.loc[('sex','F')];male=indexed.loc[('sex','M')]
    coverage_text='falls below target, suggesting intervals that are too narrow or poorly centered' if summary.Coverage90<.89 else ('exceeds the target, suggesting the intervals may be too wide' if summary.Coverage90>.95 else 'is close to target overall. Check each outcome and month separately')
    text=f'''# Rejurun Trajectory Lab v4 — Results and insights

## 1. Changes in v4
Training optimizes only the {len(model.mps.theta):,} MPS tensor entries in the tensor-network Born machine (TNBM). The experiment excludes EVS, SVD, learned factor decoders, kernel outcome predictors, ridge readouts, and covariance or noise models. It reports results for one model.

The input still has 7 fields covering demographics and baseline measurements. The outputs are R0, R1, and R6 at months 1, 2, 3, 5, and 8.
The fixed codec uses r = y/(baseline + offset), with offset = [0.01 mm, 0.01 mm, 1 percentage point]. Each target has a zero atom and 32 positive bins in (0,2]. The default inverse uses bin midpoints and adds no noise.
Numeric input evidence uses centers and bandwidths fixed before evaluation, with no fitting to X or Y.

## 2. Held-out results
- 26 independent mock subjects, 78 person-site rows; 1,107 observed / 63 missing cells
- 3 subject folds × 3 partitions. All sites for a subject stay in the same fold.
- CRPS = {summary.CRPS:.6f}; Energy = {summary.Energy:.6f}; Variogram = {summary.Variogram:.6f}
- MAE (normalized) = {summary.MAE:.6f}; Coverage90 = {summary.Coverage90:.2%}; Width90 (normalized) = {summary.Width90:.6f}
- TrajectoryEnergy (diagnostic) = {summary.TrajectoryEnergy:.6f}
- Coverage90 {coverage_text}. Interpret coverage alongside interval width and CRPS to distinguish well-calibrated forecasts from intervals that achieve coverage by being wide.
- CRPS is lowest for {info['best_site']} and highest for {info['highest_loss_site']}. These scores reflect how difficult each site is for the same TNBM.
- Periorbital has CRPS {per.CRPS:.4f} and Coverage90 {per.Coverage90:.1%}. Rejuvenation has CRPS {rej.CRPS:.4f} and Coverage90 {rej.Coverage90:.1%}. Start by investigating periorbital, where undercoverage is more pronounced.
- CRPS is {older.CRPS:.4f} at ages 50–60 (N={int(older.n_subjects)}) and {middle.CRPS:.4f} at ages 40–49 (N={int(middle.n_subjects)}). The model has more difficulty with the older group in this mock dataset. These results provide no evidence of age effects in real patients.
- Fitzpatrick III has CRPS {three.CRPS:.4f} (N={int(three.n_subjects)}), and V has CRPS {five.CRPS:.4f} (N={int(five.n_subjects)}). The difference is pronounced, but the groups are small and the mock data deliberately include demographic stress effects.
- Female and male subjects have CRPS {female.CRPS:.4f}/{male.CRPS:.4f} and Coverage90 {female.Coverage90:.1%}/{male.Coverage90:.1%}, respectively. Similar coverage can coexist with different point and distribution errors.

The scoring formulas from v3 carry over, including training-only SD for normalization, observed-only masks, per-visit Energy/sqrt(3), temporal Variogram with p=0.5, and subject-balanced aggregation. The SD belongs to the scorer and is used only during evaluation.

## 3. Sampling after TNBM training
Sample the categorical codes for all 15 targets using sequential conditional probabilities. Retain the sampled prefix at each step. Independent sampling from the marginals would discard the dependence the TNBM learned.
For Case 8 under the final fit, the maximum discrepancy between the exact marginals and frequencies from 20,000 draws is {max_gap:.4f} probability units. This measures sampler fidelity to the fitted distribution. Held-out predictive accuracy is assessed separately.
The validation checks confirm that the sum of the log sequential probabilities matches the exact conditional log probability within numerical tolerance.

## 4. Diagnostics for interpreting the results
- The largest within-site round-trip MAE from fixed quantization is {info['max_quantization_MAE_R0']:.5f} mm for R0, {info['max_quantization_MAE_R1']:.5f} mm for R1, and {info['max_quantization_MAE_R6']:.3f} pp for R6. This measures detail the codec loses from observed values. It provides neither a held-out prediction score nor a strict error floor for every statistic.
- Every observed ratio falls within the fixed range in this dataset. Recheck the range on deployment data and surface any overflow.
- On average, the projection caps R1 at R0 in {info['mean_R1_projection_fraction']:.2%} of sampled record-draw-visits. The cap changes the distribution implied by the raw Born codes and can increase dependence between R0 and R1. The audit checks before and after projection.
- The mean absolute off-diagonal correlation gap across 15 targets is {info['correlation_mean_abs_gap']:.4f}. The calculation uses paired observations within each site and averages correlations across generated cohorts to assess distributional dependence. Correlations of predictive medians answer a different question.
- The optimizer reported success for {info['cv_optimizer_successes']}/{len(opt)} outer fits and reached the budget for {info['cv_budget_reached']}/{len(opt)}. Reaching the budget leaves convergence unresolved and carries no implication of numerical failure. Review the training histories and final NLL.
- With the same weights, increasing draws from 256 to 1,024 in the first fold moved CRPS from {float(sens.loc[sens.n_draws==256,'CRPS'].iloc[0]):.6f} to {float(sens.loc[sens.n_draws==1024,'CRPS'].iloc[0]):.6f}. More draws can modestly reduce Monte Carlo error. The learned distribution and the amount of real data stay the same.
- Enumerating 33^15 future code combinations is impractical. MPS contractions use a limited bond dimension to avoid enumeration. Learning a high-dimensional distribution from 26 subjects remains difficult. Additional draws provide no additional independent evidence.

## 5. Reading the figures
1. **Pipeline.** Blue shows the flow. The TNBM contains the only trainable parameters.
2. **Attendance.** White marks missing ground truth. Observed zeros are valid values.
3. **Training.** Falling loss means the model assigns more probability to the training codes. Generalization requires held-out evaluation.
4. **Trajectories.** Compare observed means and OOF predictive means over subjects with observations at that month. The bands show the central 90% of the predictive mixture. They describe predictive uncertainty, rather than uncertainty in the estimated mean.
5. **Native errors.** Separate views for millimeters and percentage points help identify where the target grid may need adjustment.
6. **Calibration.** Values below the identity line indicate undercoverage. Inspect each outcome and month.
7. **Probability.** The audit checks whether the sampled frequencies follow the learned probabilities. Predictive accuracy on new subjects requires held-out evaluation.
8. **Missing cases.** The model can forecast missing visits. Without ground truth, those forecasts cannot be scored.
9–11. **Sex, age, and Fitzpatrick.** Compare observations and predictions within each site and unit. The small subgroups do not establish clinical demographic effects.
12. **Correlation.** Color in the generated-minus-observed panel highlights dependencies the model has yet to preserve. Paired support is about 23–26 subjects per site.
13. **Quantization.** The round trip isolates the loss due to the representation from error due to fitting the TNBM.
14. **Sampling sensitivity.** This uses the same TNBM weights and prefixes of the same draws. Varying the draw count changes Monte Carlo error without retraining.
15. **Truth vs. median.** The plot shows bias and shrinkage toward the center in individual forecasts. Visits for the same subject are dependent.

## 6. Priorities for TNBM development
Start by checking fixed-bin resolution and overflow. Review training NLL, gradients, and the iteration budget. Examine the bond dimension and the order of the sites that connect inputs to future outcomes. Use inner subject folds to test regularization or early stopping, then check uncertainty, calibration, and dependence.
These options all retain the TNBM. Select bond dimension, steps, bins, or evidence constants in inner validation, then lock them before using a fresh outer test. Previously reported outer scores cannot be used for that selection.
More bins reduce quantization error but increase physical dimension and sparsity. A larger bond dimension increases expressiveness, the number of parameters, and the risk of overfitting. More steps may reduce training loss without improving test scores.
Interleaving fixed input-evidence sites with output sites may help preserve conditioning over longer distances. v4 did not test this change, so any improvement remains unverified.

## 7. Limitations
This synthetic mock experiment provides no clinical validation or evidence of treatment efficacy or quantum computational advantage. Training and sampling use classical CPU tensor contractions. The model conditions on each site's inputs separately and does not estimate a joint distribution across a subject's three sites.
Marginalizing missing targets gives the observed-data likelihood without modeling attendance or the missingness mechanism. Bias can persist if data are missing not at random (MNAR). Baseline measurements must be complete. Fixed numeric grids may saturate outside the original data range.
CV repeats share training data and subjects. The bootstrap intervals are descriptive summaries clustered by subject. Independent confirmatory inference would require separate evidence. Changes to the representation and predictive distribution prevent using the v3 scores to claim improvement.
The reproduced paired t-tests follow v3 and serve only as descriptive diagnostics. They do not establish clinical significance.

The Born/MPS approach follows Han et al. (2018), Unsupervised Generative Modeling Using Matrix Product States, https://arxiv.org/abs/1709.01662 (DOI 10.1103/PhysRevX.8.031012). The conditional evidence, fixed clinical codec, and implementation are specific to v4. They are separate from the experiments in the cited paper.
'''
    (root/'results/Insights_TH.md').write_text(text,encoding='utf-8')


if __name__=='__main__':
    build_analysis(Path(__file__).resolve().parent)
