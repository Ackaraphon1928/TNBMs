"""Build the offline English report, self-contained notebook and English PDF.

Core training/scoring does not require reportlab or notebook packages.
"""
import ast
import base64
import contextlib
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import textwrap
import zipfile
import numpy as np
import pandas as pd
from PIL import Image as PILImage

ROOT=Path(__file__).resolve().parent


def image_uri(path):
    return 'data:image/png;base64,'+base64.b64encode(Path(path).read_bytes()).decode()


def table_html(table,precision=4):
    return table.to_html(index=False,border=0,classes='data-table',float_format=lambda x:f'{x:.{precision}f}')


def numbers():
    return json.loads((ROOT/'results/insight_numbers.json').read_text())


def figure_sections():
    n=numbers()
    return [
      ('00_pipeline.png','01 · TNBM-only workflow','Baseline measurements and demographics become fixed input evidence. The TNBM then samples joint codes, which are decoded and scored. Only the TNBM tensor entries are trainable. Encoding and inverse decoding use fixed formulas.'),
      ('01_attendance.png','02 · Observed and missing values','There are 26 independent subjects with 3 sites each. The 78 records include 63 missing cells, which remain missing during training and scoring. White cells indicate missing values, while observed zeros retain their own code. The TNBM sums over possible codes for missing targets without adding labels.'),
      ('02_training.png','03 · TNBM training loss',f'Training NLL decreased substantially. Of the 9 outer fits, {n["cv_budget_reached"]} reached the 300-iteration budget, as did the final fit. Convergence remains unconfirmed. The budget stayed fixed after the test scores were seen. Interpret training loss alongside the OOF metrics.'),
      ('03_trajectories.png','04 · Ground truth and forecasts by site and outcome','The figure shows R0, R1, and R6 at months 1, 2, 3, 5, and 8. Each month compares means on the same observed subjects. The blue band is the central 90% of the predictive mixture across subjects and draws. It describes predictive uncertainty, while a confidence interval for the mean would describe uncertainty in the estimated mean.'),
      ('04_native_errors.png','05 · Errors in native units','R0 and R1 use mm. R6 uses percentage points. Separate outcome panels keep the different units on their own scales. CRPS evaluates the predictive distribution and MAE evaluates the median forecast.'),
      ('05_calibration.png','06 · Predictive interval calibration',f'Overall Coverage90 is {n["summary"]["Coverage90"]:.1%}, below the 90% target. Nominal levels of 50/80/90/95% give observed coverages of about 45.4/74.4/85.3/91.0%. Start by reviewing undercoverage for periorbital and consider interval width and CRPS together.'),
      ('06_probability_sampling.png','07 · Sampled frequencies and learned probabilities',f'For Case 8, exact conditional marginals are compared with frequencies from 20,000 joint trajectory draws. The maximum absolute gap across 15 targets × 33 codes is {n["probability_sampling_max_abs_gap"]:.4f}. This checks the sampler. Predictive accuracy on new subjects requires held-out results. The figure uses the final full-data fit before R1 projection.'),
      ('07_missing_cases.png','08 · Cases with missing follow-up','Cases 8 and 24 lack follow-up at some months. The model still produces a predictive distribution from baseline inputs alone. Months with missing ground truth have no accuracy score. All curves and bands use held-out draws from OOF repeat 1.'),
      ('08_by_sex.png','09 · Results by sex','Female and male CRPS values are about 0.2822 and 0.2188, respectively. Their Coverage90 values are similar at 85.4% and 85.3%. Use both measures to evaluate forecasts. Each group has only 13 subjects and the mock analysis is descriptive.'),
      ('09_by_age.png','10 · Results by age','CRPS is about 0.3095 for ages 50–60 (N=10) and 0.2066 for ages 40–49 (N=8). Examine the conditional input evidence and the dependence captured by the TNBM. These synthetic results do not establish a clinical age effect.'),
      ('10_by_fitzpatrick.png','11 · Results by Fitzpatrick type III, IV, and V','CRPS is about 0.3583 for type III (N=9) and 0.1621 for type V (N=8). The subgroups are small and the mock dataset deliberately includes demographic stress effects. Within each site and outcome, matching colors pair dashed observed lines with solid forecast lines.'),
      ('11_correlations.png','12 · Joint and temporal dependence',f'The mean absolute off-diagonal correlation gap is about {n["correlation_mean_abs_gap"]:.3f}. Correlations use paired observed support within each site and are averaged across 256 generated cohorts to capture the joint predictive distribution. Correlations of predictive medians would miss draw-level dependence. Colors in the difference panel show target pairs whose dependence the model has yet to preserve.'),
      ('12_quantization.png','13 · Information lost to quantization',f'Every observed ratio fits within the fixed range. The maximum within-site round-trip MAE is {n["max_quantization_MAE_R0"]:.4f} mm for R0, {n["max_quantization_MAE_R1"]:.4f} mm for R1, and {n["max_quantization_MAE_R6"]:.3f} pp for R6. These figures measure representation loss on observed values. They provide neither held-out prediction scores nor strict lower bounds on prediction error.'),
      ('13_sampling_sensitivity.png','14 · Sensitivity to the number of draws','The diagnostic reuses the first fold’s TNBM weights and prefixes of the same joint draws. Increasing from 256 to 1,024 draws reduced CRPS from 0.248468 to 0.246783. More draws reduce Monte Carlo error while leaving the training evidence and learned distribution fixed.'),
      ('14_truth_vs_prediction.png','15 · Accuracy of individual forecasts','Points near the diagonal have median predictions close to observed truth. Colors distinguish sites and help reveal bias or shrinkage toward the center. Repeated visits within a subject are dependent, so the point count cannot be used as the independent sample size.'),
    ]


def make_html():
    n=numbers();summary=n['summary']
    pred=pd.read_csv(ROOT/'results/oof_predictions_long.csv')
    p=pred[pred.repeat==0]
    wide=pd.read_csv(ROOT/'data/Rejuran_Mock_v2_Wide_78.csv')
    with np.load(ROOT/'results/oof_TNBM_draws.npz') as z:
        example_draws=z['r0'][:,:32].round(7).tolist()
    with np.load(ROOT/'results/final_conditional_marginals.npz') as z:
        marg=z['probabilities'].round(9).tolist()
    rows=[]
    for idx,r in wide.iterrows():
        entry=dict(index=int(idx),subject=r.subject_id,case=int(r.reference_case_no),site=r.group,
                   sex=r.sex,age=int(r.age_baseline_years),fitz=r.Fitzpatrick,
                   baseline=[float(r.R0_BL_mm),float(r.R1_BL_mm),float(r.R6_BL_pct)],outcomes={})
        for metric in ['R0','R1','R6']:
            t=p[(p.record_index==idx)&(p.metric==metric)].sort_values('month')
            entry['outcomes'][metric]={col:[None if pd.isna(v) else float(v) for v in t[col]]
                                       for col in ['truth','median','mean','low90','high90']}
        rows.append(entry)
    data=json.dumps(dict(rows=rows,marginals=marg,joint_draws=example_draws),ensure_ascii=False,allow_nan=False)
    cards=''.join(f'<div class="metric"><small>{label}</small><strong>{summary[key]:.4f}</strong><span>{desc}</span></div>'
                  for key,label,desc in [('CRPS','CRPS ↓','Distribution error'),('Energy','Energy ↓','Visit-wise joint score'),
                                         ('Variogram','Variogram ↓','Temporal dependence'),('Coverage90','Coverage90','Target = 0.9000')])
    metric_table=pd.read_csv(ROOT/'results/score_intervals.csv')[['metric','estimate','low95','high95']]
    figure_blocks=''.join(f'<section class="figure-section" id="fig{i}"><h2>{html.escape(title)}</h2><p>{html.escape(caption)}</p>'
                          f'<img loading="lazy" src="{image_uri(ROOT/"figures"/file)}" alt="{html.escape(title)}"></section>'
                          for i,(file,title,caption) in enumerate(figure_sections()))
    trace=pd.read_csv(ROOT/'results/worked_sample_trace.csv')[['month','metric','code','sequential_probability','decoded_ratio','raw_native','projected_native']]
    native=pd.read_csv(ROOT/'results/native_unit_scores.csv')[['month','metric','unique_subjects','MAE_native','RMSE_native','CRPS_native']]
    sub=pd.read_csv(ROOT/'results/subgroups.csv')[['feature','value','n_subjects','CRPS','Coverage90','Width90']]
    doc='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rejurun Trajectory Lab v4 · TNBM only</title><style>
:root{--ink:#20374c;--blue:#2158a8;--teal:#008c88;--gold:#d39724;--line:#dce5ed;--paper:#fff;--bg:#f3f6fa}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.8 system-ui,'Leelawadee UI','Tahoma',sans-serif}header{background:#132e49;color:white;padding:60px max(24px,calc((100vw - 1140px)/2)) 48px}header h1{font-size:clamp(30px,4vw,52px);line-height:1.2;margin:12px 0}header p{max-width:900px;color:#dbe7f3}.tag{color:#78e0d0;letter-spacing:.12em;font-weight:700}main{max-width:1200px;margin:auto;padding:26px}.notice{border-left:4px solid var(--teal);background:#eaf6f5;padding:18px 22px;border-radius:4px;margin:18px 0}nav{display:flex;flex-wrap:wrap;gap:10px;margin:20px 0}nav a{background:white;border:1px solid var(--line);border-radius:30px;padding:8px 15px;color:var(--blue);text-decoration:none}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:22px 0}.metric{background:white;border:1px solid var(--line);border-radius:12px;padding:20px}.metric small{display:block;color:#60758a;font-weight:700}.metric strong{font-size:34px;display:block}.metric span{font-size:13px;color:#6c7b8c}section{background:white;border:1px solid var(--line);padding:26px;border-radius:14px;margin:22px 0}h2{font-size:25px;line-height:1.5;margin:0 0 12px}h3{color:var(--blue);font-size:19px}p{margin:8px 0 16px}.figure-section img{width:100%;height:auto;display:block}.formula,pre{background:#122d46;color:#e8f2fb;padding:18px;border-radius:9px;white-space:pre-wrap;font:14px/1.8 ui-monospace,Consolas,monospace}.table-wrap{overflow:auto}.data-table{width:100%;border-collapse:collapse;font-size:14px}.data-table th{text-align:left;background:#edf3f8;padding:10px;white-space:nowrap}.data-table td{border-bottom:1px solid var(--line);padding:9px;white-space:nowrap}.controls{display:flex;flex-wrap:wrap;gap:14px;margin:16px 0}.controls label{font-size:13px;color:#506b82}.controls select{display:block;border:1px solid #b7c7d6;border-radius:7px;padding:9px;background:white;font-size:15px;min-width:115px}svg{max-width:100%;display:block}.caption{color:#5b7185;font-size:14px}.two{display:grid;grid-template-columns:1fr 1fr;gap:22px}.pill{display:inline-block;padding:3px 10px;background:#eef4fa;border-radius:20px;font-size:13px}details{border:1px solid var(--line);padding:14px;border-radius:9px;margin:12px 0}summary{cursor:pointer;font-weight:700;color:var(--blue)}footer{padding:40px;text-align:center;color:#657c90;font-size:13px}code{background:#edf3f8;padding:1px 5px;border-radius:4px}.warn{border-left-color:var(--gold);background:#fff7e7}@media(max-width:800px){.metrics{grid-template-columns:1fr 1fr}.two{grid-template-columns:1fr}main{padding:12px}section{padding:16px}.data-table{font-size:12px}header{padding:35px 22px}}@media print{body{background:white}nav,.controls{display:none}section{break-inside:avoid}header{padding:25px}main{max-width:none}.figure-section img{max-height:80vh;object-fit:contain}}
</style></head><body><header><div class="tag">RESEARCH LAB / VERSION 4 / 03 NOV 2026</div><h1>Learning a distribution with the TNBM<br>and decoding sampled trajectories directly</h1><p>The experiment trains only the MPS tensors of a single model, without a learned encoder or decoder. It evaluates R0, R1, and R6 trajectories predicted from baseline measurements and demographics.</p></header><main>
<nav><a href="#results">Main results</a><a href="#method">Method</a><a href="#explorer">Case explorer</a><a href="#fig0">15 figures</a><a href="#trace">Sampling example</a><a href="#next">Findings and next steps</a></nav>
<div class="notice">The original dataset has <b>26 independent mock subjects × 3 sites = 78 records</b>, with 1,107 observed cells and 63 missing cells. The experiment uses 3 × 3 subject-level CV and 256 joint draws per record. The report uses results from the completed run and keeps missing ground truth unfilled.</div>
<div class="metrics">__CARDS__</div>
<section id="results"><h2>Held-out results for the TNBM</h2><p>The evaluation retains the v3 scoring functions and subject partitions. It averages sites and CV repeats within each subject before averaging across subjects. Only the TNBM is evaluated here. The 95% intervals are descriptive bootstrap intervals clustered by subject because CV training sets overlap.</p><div class="table-wrap">__METRIC_TABLE__</div><div class="notice warn">Coverage90 is <b>85.3%</b>, below the 90% target. Coverage is 76.8% for periorbital and 94.8% for rejuvenation. The same TNBM faces different difficulties at these sites. Review interval width and bias alongside coverage.</div><details><summary>Scores in native units by outcome and month</summary><div class="table-wrap">__NATIVE__</div><p class="caption">R0 and R1 use mm, and R6 errors use percentage points. The unique_subjects column counts each distinct subject once across repeated evaluation events.</p></details><details><summary>Subgroups and independent subject counts</summary><div class="table-wrap">__SUBGROUPS__</div></details></section>
<section id="method"><h2>Fixed calculations and learned tensors</h2><div class="two"><div><h3>Fixed codec without parameter fitting</h3><div class="formula">r = y / (baseline + offset)
offset = [0.01 mm, 0.01 mm, 1 pp]
code 0: y = 0 exactly
code 1..32: 32 positive bins in (0, 2]
r_hat = (code - 0.5) × 2 / 32
y_hat = r_hat × (baseline + offset)
R1_hat = min(R1_hat, R0_hat)</div><p>The default inverse uses fixed bin midpoints and maps observed zeros to exactly zero. Binning discards within-bin detail, and the quantization audit measures that loss separately. R6 stays on the original percentage scale without division by 100 or a cap at 100.</p></div><div><h3>Trainable TNBM tensors</h3><div class="formula">ψθ(c) = A[1](c1) A[2](c2) ... A[L](cL)
pθ(c) = |ψθ(c)|² / Zθ
Zθ(e) = Σc |ψθ(c)|² Πj e_j(cj)
pθ(c_obs | x) = Zθ(e(x), c_obs) / Zθ(e(x))
Loss = mean[ log Zθ(e(x)) - log Zθ(e(x), c_obs) ]</div><p>The model has 7 context sites and 15 categorical future sites with 33 states per future site. At bond dimension 2 it has <b>2,020 tensor entries</b>. Categorical inputs use hard evidence, while numeric inputs use fixed centers and bandwidths. For unobserved future targets, evidence is 1 for every code, which gives exact marginalization.</p></div></div><p>At each site, sampling computes p(c_j | baseline evidence, sampled prefix) and retains the selected code in the prefix for the next site. This produces a joint trajectory. Independent draws from the marginals would discard the dependence. All contractions run on a classical CPU and provide no claim of quantum computational advantage.</p><details><summary>Fixed evidence for all numeric inputs</summary><div class="table-wrap"><table class="data-table"><tr><th>Input</th><th>Fixed centers</th><th>Width</th></tr><tr><td>Age</td><td>20, 30, 40, 50, 60 years</td><td>10 years</td></tr><tr><td>Baseline R0</td><td>0, .25, .50, .75, 1.00 mm</td><td>.15 mm</td></tr><tr><td>Baseline R1</td><td>0, .125, .250, .375, .500 mm</td><td>.08 mm</td></tr><tr><td>Baseline R6</td><td>0, 40, 80, 120, 160 percent</td><td>25 pp</td></tr></table></div><p>Weights are proportional to exp(-0.5((x-center)/width)²) and normalized to sum to 1. Relative log weights have a floor of -28 for numerical stability. The centers and widths are fixed independently of outcomes and require no fitted reference donors.</p></details><details><summary>What the existing metrics measure</summary><p>CRPS measures marginal distribution accuracy for each observed cell. Energy evaluates the joint R0/R1/R6 distribution within a visit, with division by √3. Variogram evaluates temporal pairs within each outcome with power 0.5. MAE measures median forecast error. Coverage90 measures how often the truth lies within the central interval, and Width90 measures its width. TrajectoryEnergy is a diagnostic for the entire observed trajectory. As in v3, normalized scores use the observed outer-training standard deviation for each horizon and outcome. This statistic is used only for scoring.</p></details></section>
<section id="explorer"><h2>Case explorer for OOF trajectories and learned probabilities</h2><p>The trajectory shows OOF repeat 1. The probability bars show the final full-data fit for illustration. Use the OOF results for held-out evaluation.</p><div class="controls"><label>Subject<select id="person"></select></label><label>Site<select id="site"><option value="rejuvenation">rejuvenation</option><option value="periorbital">periorbital</option><option value="acne_scar">acne_scar</option></select></label><label>Outcome<select id="outcome"><option>R0</option><option>R1</option><option>R6</option></select></label><label>Probability month<select id="month"><option>1</option><option>2</option><option>3</option><option>5</option><option>8</option></select></label><label>Joint draw example<select id="draw"><option value="-1">None</option></select></label></div><div id="caseinfo" class="caption"></div><div id="trajectory" role="img" aria-label="OOF trajectory"></div><div id="probability" role="img" aria-label="Learned categorical probabilities"></div><p class="caption" id="probinfo"></p><p class="caption">The blue line shows the OOF median, the light blue band shows the 90% individual predictive interval, and the green points show observed truth. The purple line shows a precomputed joint draw. Gray marks missing ground truth. The bars show marginal probabilities for raw codes before R1 projection. Joint sampling uses sequential conditionals.</p></section>
__FIGURES__
<section id="trace"><h2>Worked example from probability to code, ratio, and native value</h2><p>The example uses Case 8 / rejuvenation under the final fit. A single sample contains all 15 values. Each row gives the probability conditional on the prefix already drawn. Multiplying those probabilities gives the joint probability of this sample. The full table, including the uniform random values, is in results/worked_sample_trace.csv.</p><div class="table-wrap">__TRACE__</div><p>Capping R1 at R0 affects about <b>12.6%</b> of record-draw-visits on average in the evaluation. Scoring uses projected trajectories in native units, while the probability checks use the raw TNBM codes. The projection is a fixed rule that changes the distribution and can increase R0–R1 dependence.</p></section>
<section id="next"><h2>Findings and priorities for TNBM development</h2><ol><li><b>Investigate periorbital first.</b> CRPS of 0.2894 and coverage of 76.8% indicate room to improve the site's predictive distribution. Check mean bias, interval width, and dependence.</li><li><b>Review the fixed representation.</b> More bins reduce quantization error but increase the physical dimension and sparsity. Check new data for ratio overflow.</li><li><b>Review TNBM training.</b> The optimizer reached its budget in 7/9 fits. Use inner subject validation to test step count, bond dimension, and site order while training only the tensors.</li><li><b>Check how conditioning propagates.</b> Context is at the start of the chain, and limited bond dimension can affect long-range dependence. Interleaving fixed input sites is an option for future experiments and was not evaluated in v4.</li><li><b>Examine the joint structure.</b> The off-diagonal correlation gap is about 0.187. Accurate marginals can coexist with poor trajectory dependence.</li><li><b>Increase draws once the model is adequate.</b> Increasing from 256 to 1,024 draws slightly changed CRPS in the diagnostic. Additional draws provide no new real data or improvement to the fitted model's accuracy.</li></ol><div class="notice warn">This synthetic mock experiment provides no evidence of clinical efficacy, clinical validity, or quantum computational advantage. There are 26 independent subjects. The model handles each of a subject's 3 sites separately and leaves their joint dependence unmodeled. Missing-target marginalization leaves MNAR and the attendance mechanism unmodeled. Changes to settings after reviewing these OOF results require a fresh validation and test protocol.</div><h3>Opening and rerunning the experiment</h3><pre>python -m pip install -r requirements.txt
python validation_checks.py
python run_experiment.py

from trajectory_v4 import TNBMTrajectory
model = TNBMTrajectory.load('results/final_TNBM.npz')
draws = model.impute(X_baseline, n_draws=256, seed=123)</pre><p>This HTML report works offline and displays precomputed results. The browser does not train the model. The notebook embeds the source, data, checkpoints, and results. Set RUN_CV=True to run the 9 outer TNBMs again.</p><h3>References</h3><p>Han et al. (2018), <a href="https://arxiv.org/abs/1709.01662" target="_blank" rel="noopener">Unsupervised Generative Modeling Using Matrix Product States</a>, Phys. Rev. X 8, 031012. The conditional evidence and fixed clinical codec are specific to this v4 implementation.</p></section>
</main><footer>Rejurun Trajectory Lab v4 · TNBM only · CPU exact tensor contractions · Results are synthetic-mock research diagnostics</footer>
<script id="lab-data" type="application/json">__DATA__</script><script>
const D=JSON.parse(document.getElementById('lab-data').textContent), months=[1,2,3,5,8];
const el=id=>document.getElementById(id), person=el('person'), site=el('site'), outcome=el('outcome'), month=el('month'), draw=el('draw');
const people=[...new Map(D.rows.map(r=>[r.subject,r])).values()].sort((a,b)=>a.case-b.case);
for(const r of people){const o=document.createElement('option');o.value=r.subject;o.textContent=`Case ${r.case} · ${r.subject}`;person.appendChild(o)}
person.value=people.find(r=>r.case===8).subject;for(let d=0;d<32;d++){const o=document.createElement('option');o.value=d;o.textContent=`Joint sample #${d+1}`;draw.appendChild(o)}
function fmt(v,k){return v==null?'missing':Number(v).toFixed(k===2?1:3)}
function render(){const r=D.rows.find(x=>x.subject===person.value&&x.site===site.value),k=['R0','R1','R6'].indexOf(outcome.value),v=r.outcomes[outcome.value],unit=k===2?'percentage points':'mm',active=Number(draw.value);
el('caseinfo').textContent=`Case ${r.case} · ${r.site} · ${r.sex} · Age ${r.age} · Fitzpatrick ${r.fitz} · baseline ${outcome.value} = ${fmt(r.baseline[k],k)} ${unit}`;
const W=1060,H=370,l=72,rr=30,t=30,b=55,x=z=>l+z/8*(W-l-rr),values=[r.baseline[k],...v.high90,...v.truth].filter(z=>z!=null);if(active>=0)values.push(...D.joint_draws[r.index][active].map(z=>z[k]));
const max=Math.max(...values)*1.12||1,y=z=>H-b-z/max*(H-t-b),xx=[0,...months],lo=[r.baseline[k],...v.low90],hi=[r.baseline[k],...v.high90],med=[r.baseline[k],...v.median];
let s=`<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg"><title>OOF ${outcome.value} trajectory, case ${r.case}</title><rect width="${W}" height="${H}" fill="white"/>`;
for(let i=0;i<=4;i++){let val=max*i/4,yy=y(val);s+=`<line x1="${l}" y1="${yy}" x2="${W-rr}" y2="${yy}" stroke="#e0e8ef"/><text x="${l-9}" y="${yy+4}" text-anchor="end" font-size="12" fill="#60768a">${fmt(val,k)}</text>`}
for(let j=0;j<5;j++)if(v.truth[j]==null)s+=`<rect x="${x(months[j]) - 10}" y="${t}" width="20" height="${H-b-t}" fill="#b6c2ce" opacity=".22"/>`;
const poly=xx.map((z,i)=>`${x(z)},${y(lo[i])}`).concat(xx.map((z,i)=>`${x(z)},${y(hi[i])}`).reverse()).join(' ');s+=`<polygon points="${poly}" fill="#2158a8" opacity=".14"/><polyline points="${xx.map((z,i)=>`${x(z)},${y(med[i])}`).join(' ')}" fill="none" stroke="#2158a8" stroke-width="3"/>`;
if(active>=0)s+=`<polyline points="${months.map((z,i)=>`${x(z)},${y(D.joint_draws[r.index][active][i][k])}`).join(' ')}" fill="none" stroke="#8f5ec3" stroke-width="2" stroke-dasharray="5 3"/>`;
for(let j=0;j<6;j++){let val=j===0?r.baseline[k]:v.truth[j-1];if(val!=null)s+=`<circle cx="${x(xx[j])}" cy="${y(val)}" r="5" fill="#008c88"><title>Month ${xx[j]} truth = ${fmt(val,k)}</title></circle>`;s+=`<text x="${x(xx[j])}" y="${H-b+25}" text-anchor="middle" font-size="13">${xx[j]}</text>`}
s+=`<text x="${W/2}" y="${H-5}" text-anchor="middle" font-size="14">Month · OOF repeat 1</text><text x="${l}" y="17" font-size="13">${outcome.value} (${unit})</text></svg>`;el('trajectory').innerHTML=s;
const j=months.indexOf(Number(month.value))*3+k,p=D.marginals[r.index][j],top=Math.max(...p)*1.15||1,h=235,base=195,bw=(W-l-rr)/33;let q=`<svg viewBox="0 0 ${W} ${h}" xmlns="http://www.w3.org/2000/svg"><title>Final-fit learned marginal probabilities</title><rect width="${W}" height="${h}" fill="white"/><text x="${l}" y="20" font-size="15" fill="#20374c">Final-fit learned probability · ${outcome.value} · month ${month.value}</text>`;
p.forEach((z,c)=>{let hh=z/top*150;q+=`<rect x="${l+c*bw+2}" y="${base-hh}" width="${bw-4}" height="${hh}" fill="#2158a8"><title>code ${c}: p=${z.toFixed(6)}</title></rect><text x="${l+(c+.5)*bw}" y="${base+20}" text-anchor="middle" font-size="10">${c}</text>`});
q+=`<text x="${l}" y="42" font-size="11" fill="#60768a">max p = ${Math.max(...p).toFixed(4)} · code 0 = exact zero</text></svg>`;el('probability').innerHTML=q;el('probinfo').textContent=`Probability sum = ${p.reduce((a,b)=>a+b,0).toFixed(6)}. These bars show raw-code marginals. Sequential conditioning preserves joint dependence when sampling.`;
}
for(const control of [person,site,outcome,month,draw])control.addEventListener('change',render);render();
</script></body></html>'''
    for key,value in {'CARDS':cards,'METRIC_TABLE':table_html(metric_table,6),'NATIVE':table_html(native,5),
                      'SUBGROUPS':table_html(sub,4),'FIGURES':figure_blocks,'TRACE':table_html(trace,5),'DATA':data}.items():
        doc=doc.replace('__'+key+'__',value)
    (ROOT/'Rejurun_Trajectory_Lab_v4.html').write_text(doc,encoding='utf-8')


def make_pdf():
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A3,landscape
    from reportlab.lib.colors import HexColor,white
    from reportlab.platypus import Paragraph,Table,TableStyle
    from reportlab.lib.styles import ParagraphStyle
    n=numbers();s=n['summary'];PW,PH=landscape(A3)
    out=ROOT/'Rejurun_Trajectory_Lab_v4_Summary_EN.pdf'
    c=canvas.Canvas(str(out),pagesize=(PW,PH));c.setTitle('Rejurun Trajectory Lab v4 | TNBM Only')
    c.setAuthor('Rejurun Trajectory Lab')
    body=ParagraphStyle('body',fontName='Helvetica',fontSize=13,leading=20,textColor=HexColor('#20374c'),spaceAfter=10)
    small=ParagraphStyle('small',parent=body,fontSize=10.5,leading=15)
    page=0
    def begin(kicker,title):
        nonlocal page
        page+=1;c.setFillColor(HexColor('#132e49'));c.rect(0,PH-94,PW,94,fill=1,stroke=0)
        c.setFillColor(HexColor('#78e0d0'));c.setFont('Helvetica-Bold',11);c.drawString(42,PH-28,kicker.upper())
        c.setFillColor(white);c.setFont('Helvetica-Bold',25);c.drawString(42,PH-66,title)
        c.setStrokeColor(HexColor('#dce5ed'));c.line(42,35,PW-42,35)
        c.setFillColor(HexColor('#647b8f'));c.setFont('Helvetica',9)
        c.drawString(42,19,'REJURUN TRAJECTORY LAB v4  |  SYNTHETIC MOCK RESEARCH  |  03 NOV 2026')
        c.drawRightString(PW-42,19,str(page))
    def para(text,x,y,w,style=body):
        p=Paragraph(text,style);ww,hh=p.wrap(w,PH);p.drawOn(c,x,y-hh);return y-hh-12
    def figure(file,x,y,w,h):
        path=ROOT/'figures'/file
        iw,ih=PILImage.open(path).size;ratio=min(w/iw,h/ih)
        dw,dh=iw*ratio,ih*ratio
        c.drawImage(str(path),x+(w-dw)/2,y-dh,width=dw,height=dh,mask='auto')
        return y-dh
    def table(data,x,y,colwidths,font=12):
        tt=Table(data,colWidths=colwidths,hAlign='LEFT')
        tt.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),HexColor('#e9f1f8')),
            ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTNAME',(0,1),(-1,-1),'Helvetica'),
            ('FONTSIZE',(0,0),(-1,-1),font),('TEXTCOLOR',(0,0),(-1,-1),HexColor('#20374c')),
            ('BOTTOMPADDING',(0,0),(-1,-1),10),('TOPPADDING',(0,0),(-1,-1),10),
            ('LINEBELOW',(0,0),(-1,-1),.4,HexColor('#dce5ed'))]))
        tw,th=tt.wrap(PW,PH);tt.drawOn(c,x,y-th);return y-th
    begin('TNBM only / overview','Learn probabilities. Draw trajectories. Invert. Evaluate.')
    y=PH-120
    y=para('A single conditional tensor-network Born machine predicts R0, R1 and R6 at months 1, 2, 3, 5 and 8 from seven baseline and demographic fields. <b>Only MPS tensor entries are optimized.</b>',42,y,PW-84)
    blocks=[('26','independent subjects'),('78','person-site records'),('2,020','TNBM entries'),('85.3%','Coverage90 (target 90%)')]
    x=42
    for value,label in blocks:
        c.setFillColor(HexColor('#edf4fa'));c.roundRect(x,y-83,260,76,8,fill=1,stroke=0)
        c.setFillColor(HexColor('#2158a8'));c.setFont('Helvetica-Bold',28);c.drawString(x+15,y-38,value)
        c.setFillColor(HexColor('#506d85'));c.setFont('Helvetica',12);c.drawString(x+15,y-64,label);x+=280
    figure('00_pipeline.png',42,y-105,PW-84,PH-405)
    para('Main OOF scores: CRPS 0.250520 | Energy 0.308355 | Variogram 0.057927. The result is a transparent TNBM-only research implementation, with remaining calibration and dependence errors.',42,105,PW-84)
    c.showPage()
    begin('Method / no learned decoder','Fixed coding and exact conditional Born likelihood')
    y=PH-123
    y=para('<b>Fixed targets.</b> r = y / (baseline + offset), with offset = [0.01 mm, 0.01 mm, 1 percentage point]. Code 0 represents an exact observed zero. Codes 1-32 divide (0,2] into fixed positive bins. Missing labels have no category.',42,y,PW-84)
    y=para('<b>Arithmetic inverse.</b> For a positive code c, r_hat = (c - 0.5) x 2/32, then y_hat = r_hat x (baseline + offset). Enforce R1 &lt;= R0 after inversion. Main results use deterministic midpoints; there is no learned residual noise model.',42,y,PW-84)
    y=para('<b>Fixed context evidence.</b> Site, sex and Fitzpatrick use hard evidence. Age and the three baselines use declared numeric centers and widths, never fitted to outcomes. All seven fields enter 7 context sites, followed by 15 future categorical sites. Each future site has 33 states; this is a categorical MPS, not a 22-qubit hardware experiment.',42,y,PW-84)
    formulas=['amplitude: psi_theta(c) = A1(c1) A2(c2) ... AL(cL)',
              'evidence mass: Z_theta(e) = sum_c |psi_theta(c)|^2 product_j e_j(c_j)',
              'conditional likelihood: p_theta(c_obs | x) = Z_theta(e(x), c_obs) / Z_theta(e(x))',
              'loss: mean_i [ log Z_theta(e(x_i)) - log Z_theta(e(x_i), c_obs_i) ]',
              'missing target: e_j(s) = 1 for every state s (exact sum, no filled label)']
    c.setFillColor(HexColor('#132e49'));c.roundRect(42,y-158,PW-84,152,8,fill=1,stroke=0)
    c.setFillColor(white);c.setFont('Courier',12)
    for ii,line in enumerate(formulas):c.drawString(60,y-30-ii*27,line)
    y-=183
    para('Sequential sampling evaluates p(c_j | input evidence, already sampled prefix). It draws all 15 coordinates jointly. Independent draws from the one-site marginals would lose the learned trajectory dependence. Exact double-layer contractions avoid enumerating 33^15 future combinations.',42,y,PW-84)
    c.showPage()
    begin('Evaluation / same formulas as v3','Whole-subject validation and observed-only metrics')
    y=PH-123
    y=para('Three subject folds x three partitions (seeds 11, 29, 47), identical subject sets to v3. All three sites from a subject stay together. Settings are fixed before scoring; no test-based hyperparameter search. Each record has 256 predictive joint draws.',42,y,PW-84)
    data=[['Metric','What it measures','Support / interpretation'],
          ['CRPS','Univariate predictive distribution','Observed cells; lower is better'],
          ['Energy','Joint R0/R1/R6 within a visit','Complete observed triplets; divided by sqrt(3)'],
          ['Variogram','Within-outcome time-pair structure','Observed pairs; power 0.5; lower is better'],
          ['MAE','Predictive median accuracy','Observed cells; lower is better'],
          ['Coverage90','Observed values inside central 90%','Target near 0.90; inspect with width and CRPS'],
          ['Width90','Predictive interval spread','Not a quality score by itself'],
          ['TrajectoryEnergy','Joint whole-trajectory diagnostic','All observed coordinates in the record']]
    y=table(data,42,y,[135,300,PW-519],11.5)-25
    y=para('Normalization uses each horizon/outcome SD from observed outer-training values, with the original v3 floors. These statistics belong to the scorer and are never predictor parameters or inference inputs. First average sites/repeats within subject, then average the 26 subjects.',42,y,PW-84)
    para('The original CRPS, scale, point-loss and descriptive paired-t functions are preserved verbatim. Bootstrap intervals are descriptive subject-cluster intervals; CV training sets overlap. No unknown follow-up is relabelled or included in a denominator. Paired-t reproduction is not a clinical efficacy test.',42,y,PW-84)
    c.showPage()
    begin('Results / one model','TNBM held-out results and remaining uncertainty')
    interval=pd.read_csv(ROOT/'results/score_intervals.csv')
    data=[['Metric','Estimate','Descriptive 95% range']]
    for r in interval.itertuples():data.append([r.metric,f'{r.estimate:.6f}',f'{r.low95:.6f} - {r.high95:.6f}'])
    table(data,42,PH-125,[150,135,230],12)
    y=PH-430
    y=para('<b>Main issue:</b> central 90% intervals cover only 85.3% of observed values overall. Periorbital coverage is 76.8%, rejuvenation 94.8%, acne scar 84.4%. These are different sites within one TNBM, not different models.',42,y,485)
    para('Seven of nine outer fits reach the 300-iteration limit. Two report optimizer success. The final full-data fit also reaches the budget. A falling training loss does not establish convergence or generalization.',42,y,485)
    figure('05_calibration.png',555,PH-125,PW-597,PH-210)
    c.showPage()
    entries=[
      ('03_trajectories.png','Forecasts / all sites and outcomes','Observed vs predicted R0, R1 and R6',[
          'OOF repeat 1. Each month compares predictions and observations on the same available-case records.',
          'Bands show a 90% predictive mixture over people and draws. They are not confidence intervals for the mean.',
          'Native errors are also exported by month/outcome. R0/R1 use mm; R6 uses percentage points.']),
      ('06_probability_sampling.png','Probability / sampler audit','Does sampling follow the learned distribution?',[
          'Full-data descriptive example: case 8, rejuvenation. Exact marginals versus 20,000 joint sampled trajectories.',
          f'Maximum absolute frequency discrepancy across 15 x 33 entries: {n["probability_sampling_max_abs_gap"]:.4f}. This audits sampling, not predictive accuracy.',
          'Sequential path log probabilities match exact conditional log probabilities in numerical checks. Raw code probabilities are before R1 projection.']),
      ('07_missing_cases.png','Missing follow-up / honest scoring','Predictions without invented target values',[
          'Cases 8 and 24 have missing follow-ups. The predictor sees baseline fields only.',
          'Gray columns have no observed truth: the model can forecast them, but no paired accuracy is reported there.',
          'Exact marginalization integrates missing target categories. It does not model the attendance process or correct MNAR automatically.']),
      ('08_by_sex.png','Subgroups / descriptive only','Sex: error and coverage tell different stories',[
          'Female / male CRPS: 0.2822 / 0.2188, while Coverage90 is about 85.4% / 85.3%.',
          'Each group has 13 subjects. Similar coverage does not imply equal distribution accuracy.',
          'Compare within the same site and outcome. Repeated visits are dependent observations.']),
      ('09_by_age.png','Subgroups / descriptive only','Older subjects remain harder in this mock',[
          'Age 50-60: CRPS 0.3095, N=10. Age 40-49: CRPS 0.2066, N=8. Age 20-39: N=8.',
          'Inspect the fixed input evidence and the conditioning capacity carried by a bond-two chain.',
          'This is a diagnostic of synthetic demographic stress patterns, not an estimated clinical age effect.']),
      ('10_by_fitzpatrick.png','Subgroups / descriptive only','Fitzpatrick III has the largest residual error',[
          'Type III: CRPS 0.3583, N=9. Type V: CRPS 0.1621, N=8. Type IV: N=9.',
          'Sparse strata and intentionally designed mock effects limit interpretation. No demographic significance tests are claimed.',
          'Check uncertainty, mean bias and temporal shape together; changing only sample count will not repair a learned-distribution error.']),
      ('11_correlations.png','Dependence / joint trajectory','Marginals are only part of the task',[
          f'Mean off-diagonal absolute correlation gap: {n["correlation_mean_abs_gap"]:.3f}.',
          'Observed matrices use pairwise observed support within site. Generated correlations average 256 sampled cohorts.',
          'The difference panels expose lost dependence. R1 projection can also induce dependence; raw/projected audits are separate.']),
      ('12_quantization.png','Representation / no training','Measure what the fixed codec discards',[
          f'Largest site-wise round-trip MAE: R0 {n["max_quantization_MAE_R0"]:.4f} mm; R1 {n["max_quantization_MAE_R1"]:.4f} mm; R6 {n["max_quantization_MAE_R6"]:.3f} pp.',
          'No observed ratio overflows the fixed range in this dataset. New data still require an overflow check.',
          f'R1 projection affects {n["mean_R1_projection_fraction"]:.1%} of sampled record-draw-visits. Quantization error is a codec audit, not a held-out score.']),
      ('13_sampling_sensitivity.png','Monte Carlo / weights unchanged','More draws do not create more evidence',[
          'One held-out fold, one fixed TNBM, nested prefixes of the same 1,024 joint draws.',
          'CRPS: 0.248468 at 256 draws, 0.246783 at 1,024. This small change concerns Monte Carlo approximation.',
          'The independent sample size remains 26 subjects. More draws do not repair model bias or missing dependence.'])]
    for file,kicker,title,notes in entries:
        begin(kicker,title);y=PH-125
        for note in notes:y=para(note,42,y,242,small)-7
        figure(file,302,PH-115,PW-340,PH-168)
        c.showPage()
    begin('Next steps / TNBM development only','A focused development plan and honest limits')
    y=PH-123
    for title,desc in [
       ('1. Fixed representation','Audit bin resolution and overflow before increasing capacity. More bins lower representation loss but increase physical dimension and sparsity.'),
       ('2. Tensor optimization','Inspect terminal train NLL, gradients and iteration limits. Study steps, bond dimension and initialization using inner subject folds only.'),
       ('3. Conditional capacity','A limited bond must carry early input evidence through the chain. Interleaving fixed context sites is a future TNBM architecture experiment, not a demonstrated improvement in this run.'),
       ('4. Predictive quality','Prioritize periorbital calibration, outcome-specific native errors, temporal structure and raw versus projected distributions.'),
       ('5. Fresh evaluation','Lock changes inside training/inner validation. Outer scores already viewed here must not be reused as independent confirmation.')]:
        y=para(f'<b>{title}.</b> {desc}',42,y,PW-84)
    y=para('<b>Limits.</b> Synthetic mock only. No clinical efficacy/validity or quantum computational advantage claim. Classical CPU contractions. No cross-site joint distribution for the same person. Baselines must be complete. Fixed evidence grids can saturate outside their intended range. Missingness is not explicitly modeled.',42,y,PW-84)
    para('<b>Reference.</b> Han et al. (2018), Unsupervised Generative Modeling Using Matrix Product States, Phys. Rev. X 8, 031012. https://arxiv.org/abs/1709.01662. The conditional evidence, clinical codec and implementation are specific to this v4 package.',42,y,PW-84,small)
    c.save()


def md_cell(text):
    return {'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)}


def code_cell(source):
    return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':source.splitlines(keepends=True)}


def make_notebook():
    # A small embedded archive supplies sources, data and REAL cached CV results.
    # All arrays are our own generated files, and all NPZs load without pickle.
    files=[]
    for p in ROOT.rglob('*'):
        if not p.is_file():continue
        rel=p.relative_to(ROOT)
        if (p.suffix=='.py' and len(rel.parts)==1) or rel.parts[0]=='data' or (rel.parts[0]=='results' and p.suffix in {'.csv','.json','.npz','.md'}):
            files.append(p)
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(files):z.write(p,p.relative_to(ROOT))
    payload=base64.b64encode(b.getvalue()).decode()
    setup='''import os, sys, io, json, base64, zipfile
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
WORK = (Path.cwd() / 'Rejurun_v4_notebook_run').resolve()
WORK.mkdir(exist_ok=True)
PAYLOAD = """'''+payload+'''"""
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))) as archive:
    for member in archive.infolist():
        target=(WORK/member.filename).resolve()
        if not target.is_relative_to(WORK): raise ValueError('Invalid embedded archive path')
    archive.extractall(WORK)
sys.path.insert(0,str(WORK))
import numpy as np
import pandas as pd
from trajectory_v4 import Config, FixedCodec, TNBMTrajectory, table_arrays, baseline, OFFSETS
from evaluation_v4 import point_losses, run_cv
print('Loaded embedded v4 sources, original mock data and cached 3x3 subject-CV artifacts.')
'''
    cells=[md_cell('''# Rejurun Trajectory Lab v4 — TNBM only

Train only the TNBM tensors, sample joint categorical trajectories, and decode them with the fixed inverse. This notebook applies the existing metrics and explains the results with figures.

**Data.** The 26 independent synthetic mock subjects each have 3 sites, for 78 records. These results provide no clinical validation or evidence of efficacy or quantum computational advantage. The notebook embeds the source, data, checkpoints, and cached CV results so it can run on its own after installing numpy, scipy, pandas, and matplotlib.

**Default run.** `RUN_CV=False` uses the embedded results from the completed experiment. Set it to `True` to train the 9 outer TNBMs again. Opening the notebook or reading the HTML view does not train the model.
'''),md_cell('## 1. Preparing the embedded files\n\nThe next bootstrap cell unpacks the bundle to `Rejurun_v4_notebook_run` in the working directory. It runs without v3 files or internet access. For a new experiment, edit the source or configuration after this cell.'),code_cell(setup),
      code_cell("wide=pd.read_csv(WORK/'data/Rejuran_Mock_v2_Wide_78.csv')\nX,Y,subject_id=table_arrays(wide)\nprint('Input:',X.shape,'Target:',Y.shape)\nprint('Subjects:',len(np.unique(subject_id)),'Observed:',np.isfinite(Y).sum(),'Missing:',np.isnan(Y).sum())\nprint(X.head(3).to_string(index=False))\n"),
      md_cell(r'''## 2. The TNBM is the only trained component

v4 excludes EVS, Gaussian models, kernel outcome regression, learned scaling, SVD, factor decoding, ridge readouts, and residual-noise fitting.

The fixed codec and numeric evidence constants are specified before evaluation. They have no `fit()` step and estimate no outcome parameters. The TNBM has 7 context sites and 15 categorical outcome sites, with 2,020 trainable tensor entries at bond dimension 2.

$$\psi_\theta(c)=A_1^{c_1}A_2^{c_2}\cdots A_L^{c_L},\qquad p_\theta(c)=|\psi_\theta(c)|^2/Z_\theta.$$

The calculations use classical CPU contractions. Each outcome site has 33 states, while a single qubit has only two. The contractions avoid enumerating $33^{15}$ possible future trajectories.
'''),code_cell("from trajectory_v4 import NUMERIC_EVIDENCE, CONTEXT_ORDER\nprint('Context order:',CONTEXT_ORDER)\nprint('Fixed numeric evidence:',json.dumps(NUMERIC_EVIDENCE,indent=2))\nmodel=TNBMTrajectory.load(WORK/'results/final_TNBM.npz')\nprint(json.dumps(model.audit,indent=2))\n"),
      md_cell(r'''## 3. Fixed target encoding and inverse decoding

$$r_{itk}=y_{itk}/(b_{ik}+u_k),\quad u=(0.01\text{ mm},0.01\text{ mm},1\text{ pp}).$$

Code 0 represents an exact zero, and codes 1–32 represent 32 positive bins in (0,2]. A missing value uses the sentinel -1 outside the state space. For $c>0$, $\hat r=(c-0.5)2/32$ and $\hat y=\hat r(b+u)$. After decoding, apply the fixed rule $R1\leftarrow\min(R1,R0)$.

Inverse decoding uses a fixed formula. The midpoint loses within-bin detail, which the quantization audit measures. The optional `decode_mode='uniform'` assumes fixed uniform dequantization. The main results use the midpoint.
'''),code_cell("codes,audit=model.codec.encode(X,Y)\nprint(audit)\nroundtrip=model.codec.decode(X,np.maximum(codes,0)[:,None],project=False)[:,0]\nprint('Round-trip MAE by outcome:',np.nanmean(np.abs(roundtrip-Y),axis=(0,1)))\nprint(pd.read_csv(WORK/'results/quantization_audit.csv').to_string(index=False))\n"),
      md_cell(r'''## 4. Conditional likelihood and missing targets

For fixed evidence $e_j(c_j)$ define

$$Z_\theta(e)=\sum_c |\psi_\theta(c)|^2\prod_j e_j(c_j).$$

Observed outputs use one-hot evidence. Missing outputs use all-ones evidence, which sums over every possible code for the missing target.

$$p_\theta(c_{\mathrm{obs}}\mid x)=\frac{Z_\theta(e(x),c_{\mathrm{obs}})}{Z_\theta(e(x))},\qquad
\mathcal L(\theta)=\frac1N\sum_i\left[\log Z_\theta(e(x_i))-\log Z_\theta(e(x_i),c_{i,\mathrm{obs}})\right].$$

Training uses an analytic gradient and L-BFGS-B. Normalizing the density matrices at each site prevents underflow. The model does not fit attendance, so marginalizing missing outcomes alone does not resolve MNAR bias.
'''),code_cell("print('Final fit:',json.dumps(model.mps.optimization,indent=2))\nprint('Log probability of observed codes, first 3 records:',model.log_prob(X.iloc[:3],Y[:3]))\nempty=np.zeros_like(Y[:3],dtype=bool)\nprint('No observed targets -> log p = 0:',model.log_prob(X.iloc[:3],Y[:3],target_mask=empty))\n"),
      md_cell('''## 5. Numerical correctness checks

The checks cover brute-force enumeration on a small MPS, a finite-difference check of the conditional gradient, joint sampling frequencies, exact marginalization, sequential probability paths, invariance to future fields and IDs, hidden-target masking, the fixed-code error bound, and checkpoint equivalence.
'''),code_cell("from validation_checks import numerical_checks, data_checks\nchecks={**numerical_checks(),**data_checks(WORK)}\nprint(json.dumps(checks,indent=2))\n"),
      md_cell('''## 6. Training and evaluation with whole-subject CV

The experiment retains the 3 folds × 3 partitions from v3 and keeps all sites for each subject in one fold. The configuration was locked so the test results could not guide parameter selection. `training_scale` computes a standard deviation from the outer training fold and uses it only for scoring.
'''),code_cell("RUN_CV=False\nconfig=Config()\nif RUN_CV:\n    run_cv(WORK,config)\nelse:\n    print('Using embedded completed CV: 9 TNBM fits, 26 independent subjects.')\nprint(pd.read_csv(WORK/'results/optimizer_status.csv')[['repeat','fold','iterations','success','initial_nll','final_nll']].to_string(index=False))\n"),
      md_cell(r'''## 7. Sampling and inverse decoding after fitting

$$p(c_1,\ldots,c_{15}\mid x)=\prod_{j=1}^{15}p(c_j\mid x,c_{<j}).$$

The sampled prefix preserves joint and temporal dependence. Independent draws from individual marginals would lose that dependence. This cell uses the final full-data fit to illustrate the process. Held-out scoring uses OOF draws.
'''),code_cell("example=wide.index[(wide.reference_case_no==8)&(wide.group=='rejuvenation')][0]\ncase=X.iloc[[example]]\nsampled,logp,trace=model.sample_codes(case,n_draws=10,seed=9103,return_trace=True)\nnative=model.codec.decode(case,sampled)\nprint('Sampled codes:',sampled[0,0])\nprint('Inverse native trajectory:',native[0,0])\nprint('Path log p:',logp[0,0],'Sum sequential log p:',sum(np.log(t['selected_probability']) for t in trace))\nprint('Output shape:',native.shape)\n"),
      md_cell('''## 8. Existing metrics and held-out results

CRPS measures marginal distribution accuracy, Energy scores joint outcomes within each visit, and Variogram captures temporal dependence. MAE measures median forecast accuracy, while Coverage90 and Width90 describe uncertainty. The evaluation also includes whole-trajectory Energy, native-unit scores, calibration, and the reproduced descriptive paired t-tests. It scores only observed values and gives independent subjects equal weight.
'''),code_cell("print(pd.read_csv(WORK/'results/summary.csv').to_string(index=False))\nprint(pd.read_csv(WORK/'results/score_intervals.csv').to_string(index=False))\nprint(pd.read_csv(WORK/'results/subgroups.csv').to_string(index=False))\n"),
      md_cell('''## 9. Visual diagnostics and interpretation

OOF plots use held-out draws. The learned-probability audit uses the final fit for illustration, as the captions indicate. Figure numbers match the HTML report and the files in figures/.
''')]
    # Embedded image outputs are actual generated figure files; no notebook kernel needed to read them.
    for file,title,caption in figure_sections():
        cells.append(md_cell('### '+title+'\n\n'+caption))
        cell=code_cell(f"# Actual figure from this completed run.\nshow_figure('{file}')\n")
        cell['outputs']=[{'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode((ROOT/'figures'/file).read_bytes()).decode(),'text/plain':[title]}}]
        cells.append(cell)
    # Add the figure helper before use; reruns rebuild pictures from cached scores and final TNBM.
    helper=code_cell("from report_v4 import build_analysis\nbuild_analysis(WORK,model)\ndef show_figure(name):\n    try:\n        from IPython.display import display, Image\n        display(Image(filename=str(WORK/'figures'/name)))\n    except ImportError:\n        print('Figure artifact:',name)\nprint('Rebuilt figure diagnostics from cached OOF draws and the final TNBM.')\n")
    position=next(i for i,c in enumerate(cells) if c['cell_type']=='markdown' and '## 9. Visual' in ''.join(c['source']))+1
    cells.insert(position,helper)
    cells.extend([md_cell('''## 10. Findings, limitations, and next steps

- Coverage90 is 85.3%, below the 90% target. Start by investigating periorbital, where coverage is 76.8%.
- The 7/9 outer fits that reached the budget leave convergence unconfirmed. The budget stayed fixed after test scoring.
- The mean absolute correlation gap is about 0.187. A sampler that follows the learned probabilities can still draw from an inaccurate distribution.
- Projection affects R1 in about 12.6% of draw-visits and changes the distribution.
- Fitzpatrick III and ages 50–60 have higher residual errors in the small mock subgroups. The results provide no evidence of clinical demographic effects.
- Use inner subject validation to tune the fixed bins, step count, bond dimension, order of input and output sites, and TNBM regularization.
- The model requires complete baseline data and leaves cross-site dependence within subjects and MNAR unmodeled.
- More draws do not add independent subjects. The synthetic mock study provides no clinical validation or evidence of quantum computational advantage.

The underlying approach follows Han et al. (2018), [Unsupervised Generative Modeling Using Matrix Product States](https://arxiv.org/abs/1709.01662). v4 defines its own conditional evidence and fixed clinical codec.
'''),code_cell("print((WORK/'results/Insights_TH.md').read_text(encoding='utf-8'))\n"),
      md_cell('''## 11. Optional final TNBM refit

The existing checkpoint is ready for inference. An optional refit in this cell trains only the TNBM, just as CV does. Use OOF predictions for held-out scores.
'''),code_cell("RETRAIN_FINAL=False\nif RETRAIN_FINAL:\n    model=TNBMTrajectory(config).fit(X,Y,subject_id)\n    model.save(WORK/'results/final_TNBM.npz')\nfuture_draws=model.impute(X.iloc[:2],n_draws=256,seed=123)\nprint('Baseline-only inference:',future_draws.shape)\n")])
    # The teaching expansion adds definitions, concrete data-flow tables and worked examples.
    from notebook_explanations import enrich_notebook
    cells=enrich_notebook(cells,ROOT)
    # Execute all code cells. Image fallback supports a plain Python verification runtime.
    namespace={};count=0
    for cell in cells:
        if cell['cell_type']!='code':continue
        count+=1;cell['execution_count']=count
        source=''.join(cell['source'])
        capture=io.StringIO()
        qa_work=ROOT.parent/'qa_notebook'
        qa_work.mkdir(exist_ok=True)
        with contextlib.chdir(qa_work),contextlib.redirect_stdout(capture):
            exec(compile(source,'<v4-notebook-cell>','exec'),namespace)
        output=capture.getvalue()
        if "show_figure('" not in source and output:
            cell['outputs']=[{'output_type':'stream','name':'stdout','text':output.splitlines(keepends=True)}]
        for name,path in namespace.get('doc_render_queue',[]):
            png=Path(path).read_bytes()
            cell['outputs'].append({'output_type':'display_data','metadata':{},
                'data':{'image/png':base64.b64encode(png).decode(),'text/plain':[name]}})
            destination=ROOT/'figures'/name
            if Path(path)!=destination:destination.write_bytes(png)
        namespace.get('doc_render_queue',[]).clear()
    nb=dict(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
                                'language_info':{'name':'python','version':'3.12.14'},
                                'rejurun_v4':{'source':'executed CPU TNBM-only experiment','CV':'3x3 whole-subject folds',
                                              'image_outputs':'actual generated PNGs; included for offline viewing',
                                              'teaching_edition':'Detailed English variable definitions and end-to-end Case 8 walkthrough'}},
            nbformat=4,nbformat_minor=5)
    for i,cell in enumerate(cells):cell['id']=f'v4-cell-{i:03d}'
    (ROOT/'Rejurun_Trajectory_Lab_v4.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')


def main():
    make_html();make_pdf();make_notebook()
    print('Built offline English HTML, self-contained notebook with real outputs, and English PDF.')


if __name__=='__main__':main()
