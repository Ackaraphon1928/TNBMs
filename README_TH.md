# Rejurun Trajectory Lab v4 — TNBM only

ฝึกเฉพาะ **TNBM/MPS tensors** แล้วสุ่ม joint trajectory ตาม Born probabilities และแปลงกลับด้วยสูตรคงที่ ไม่มี model comparison

## เริ่มอ่าน

1. `Rejurun_Trajectory_Lab_v4.html` — รายงานภาษาไทยแบบ offline มีกราฟ 15 ภาพ คำอธิบายผล และตัวเลือกดู OOF trajectory / learned probability รายคน
2. `Rejurun_Trajectory_Lab_v4.ipynb` — notebook ฉบับอธิบายละเอียด: นิยามตัวแปร/หน่วย/shapes, แยก training/inference flow, ไล่ Case 8 ตั้งแต่ input evidence → target coding → TNBM likelihood → sampling → inverse → trajectory summary พร้อมผลรันและ source/data/checkpoints/results ที่ฝังไว้ เปิดแยกเดี่ยวได้
3. `Rejurun_Trajectory_Lab_v4_Summary_EN.pdf` — รายงานภาษาอังกฤษพร้อมกราฟ สำหรับอ่านและนำเสนอ
4. `results/Insights_TH.md` — insight, ข้อจำกัด และลำดับพัฒนา TNBM

## ออกแบบใหม่ตรงไหน

| ส่วน | v4 |
|---|---|
| Predictive inputs | age, sex, Fitzpatrick, site, baseline R0/R1/R6 เท่านั้น |
| Fixed target encoding | `ratio = y / (baseline + [0.01,0.01,1])` ในหน่วย mm/mm/percentage points |
| Target code | 0 = exact zero; 1–32 = 32 bins ใน ratio (0,2] |
| Context | hard evidence สำหรับ category และ fixed numeric evidence grids สำหรับ age/baseline |
| สิ่งที่ train | real open-boundary MPS tensors เท่านั้น จำนวน 2,020 entries เมื่อ bond=2 |
| Loss | observed-data conditional negative log likelihood |
| Missing follow-up | sum over all target codes ที่หายด้วย exact double-layer MPS contractions |
| Sampling | sequential conditional categorical probabilities ของ 15 targets; หนึ่ง draw คือ trajectory ทั้งเส้น |
| Inverse | bin midpoint × (baseline + offset) แล้ว cap R1 <= R0 |
| Noise | ไม่มี learned noise model; default inverse ไม่เติม random jitter |

ตัด EVS ทั้งวงจรและ readout, Gaussian baselines/controls, SVD/factor fitting, kernel outcome prediction, learned scaler และ residual covariance ออกทั้งหมด กราฟและผลเก่าของโมเดลเหล่านี้ไม่ได้ติดมาด้วย

**สำคัญ:** v4 เปลี่ยน representation จาก rank-3 latent / 12 binary sites เป็น 7 context sites + 15 categorical outcome sites (33 states ต่อ outcome) จึงไม่มี learned decoder ซ่อนอยู่ MPS เป็น categorical Born machine ไม่ใช่ผลรันวงจร 22 qubits หรือ 33^15-state enumeration

## Input / output contract

```python
from trajectory_v4 import TNBMTrajectory, table_arrays
import pandas as pd

wide = pd.read_csv('data/Rejuran_Mock_v2_Wide_78.csv')
X, Y, subject_id = table_arrays(wide)
model = TNBMTrajectory.load('results/final_TNBM.npz')
draws = model.impute(X.iloc[:2], n_draws=256, seed=123)
assert draws.shape == (2, 256, 5, 3)

# หากต้องการ fit ใหม่: มีเพียง TNBM tensors ที่ถูก optimize
# model = TNBMTrajectory().fit(X, Y, subject_id)
codes, logp, trace = model.sample_codes(X.iloc[:1], 10, 123, return_trace=True)
```

Axes: record × draw × month × outcome. เดือน `[1,2,3,5,8]`; outcomes `R0,R1,R6`. R0/R1 เป็น mm; R6 เป็น percent (30 หมายถึง 30%, ไม่ใช่ 0.30) และไม่มีการ cap R6 ที่ 100 ตาม mock scenario เดิม

Baseline ต้องครบ Future missing เป็น NaN; observed zero เป็น zero atom จริง IDs/attendance/future fields ไม่เข้า inference `impute()` เป็น local baseline-only compatibility interface ไม่ใช่ official SkinBench adapter

## ผลรันจริง

26 independent synthetic mock subjects × 3 sites = 78 records; observed 1,107 / missing 63 cells. ใช้ 3 whole-subject folds × 3 partitions เดิมจาก v3 (seeds 11/29/47), 256 draws ต่อ record และเฉลี่ย sites/repeats ภายใน subject ก่อนเฉลี่ยผู้ป่วย

| Metric | ค่า |
|---|---:|
| CRPS ↓ | 0.250520 |
| Energy ↓ | 0.308355 |
| Variogram ↓ | 0.057927 |
| MAE (normalized) ↓ | 0.347489 |
| Coverage90 (เป้าหมาย 0.90) | 0.853324 |
| Width90 (normalized) | 1.325524 |
| Whole-trajectory Energy ↓ | 0.335738 |

สูตร `crps_samples`, `training_scale`, `point_losses`, `paired_t_details` คงจาก v3 แบบ verbatim และใช้ train-only evaluation normalization เช่นเดิม SD ใน scorer ไม่ใช่ predictor parameter และไม่ถูกใช้ตอน inference

Coverage90 ยังต่ำกว่าเป้าหมาย โดย periorbital มี coverage 76.8% เทียบ rejuvenation 94.8%; มี subgroup/correlation/quantization diagnostics เพื่อเจาะจุดที่ TNBM ยังอธิบายไม่ได้ ไม่อ้างว่า improve จาก v3 เพราะ pipeline เปลี่ยน

Optimizer: outer fits 7/9 ถึง 300-iteration budget; 2/9 มี success flag. Final full-data fit ถึง budget เช่นกัน ยังไม่อ้าง convergence ไม่มีการเพิ่ม steps หรือเลือก setting จาก test results ที่เห็นแล้ว

## รันซ้ำบน CPU

```bash
python -m pip install -r requirements.txt
python validation_checks.py
python run_experiment.py
```

ใช้ `python run_experiment.py --reuse-scores` เพื่อคง cached CV แล้ว fit final TNBM / สร้าง analysis ใหม่ ค่า config ต้องตรง cache

ปุ่มหลักที่แก้ได้มีเฉพาะ TNBM capacity/training หรือ fixed codec/sampling settings:

```bash
python run_experiment.py --bond 2 --steps 300 --draws 256
```

`Config(positive_bins=32, ratio_upper=2, decode_mode='midpoint')` กำหนด representation ล่วงหน้า ส่วน `decode_mode='uniform'` เป็นตัวเลือก uniform within-bin dequantization ที่ไม่ train และ **ไม่ได้ใช้ในผลหลัก** ไม่ควรอ้างว่า within-bin density นี้เรียนรู้แล้ว

ถ้าจะสร้าง HTML / notebook / PDF ใหม่หลังรันครบ:

```bash
python -m pip install -r requirements_report.txt
python build_artifacts.py
```

Notebook ค่าเริ่มต้น `RUN_CV=False` อ่านผล CV ที่ฝังไว้เพื่อเปิดใช้งานเร็ว เปลี่ยนเป็น True เพื่อฝึก/ประเมิน 9 outer TNBMs ใหม่ ทั้งสองทางมี checkpoint ที่ใช้ inference ได้ทันที ไม่มีการ train เมื่อเปิด HTML/PDF

## หลักฐานและไฟล์สำคัญ

- `results/final_TNBM.npz`: checkpoint มีแค่ MPS weights, metadata และ training history ไม่มี learned encoder/decoder/reference donor table
- `results/checkpoints/`: TNBM ของ 9 folds แยกไว้ตรวจซ้ำ
- `oof_TNBM_draws.npz`, `oof_TNBM_codes.npz`: joint draws / codes ของแต่ละ repeat
- `oof_predictions_long.csv`: true values (NaN เมื่อหาย), median/mean/interval, score ของทุก record/month/outcome
- `fold_manifest.json`, `run_manifest.json`: subjects ในแต่ละ fold, fixed config, hash ข้อมูล
- `probability_sampling_audit.csv`: exact final-fit conditional marginals เทียบความถี่สุ่ม 20,000 trajectories
- `worked_sample_trace.csv/.json`: uniform draw → conditional probability → code → ratio → native values
- `quantization_audit.csv`, `projection_audit.csv`: representation loss และสัดส่วน R1 ที่ถูก cap
- `correlations.csv`, `subgroups.csv`, `observed_support.csv`: dependence / strata / จำนวนคนที่รองรับ
- `validation_checks.json`, `deliverable_QA.json`: numerical / data / deliverable checks
- `MANIFEST_SHA256.json`: checksums ทั้งชุด (ยกเว้น manifest เอง)

## ขอบเขต

Synthetic mock เท่านั้น ไม่ใช่ clinical validation หรือหลักฐาน efficacy/quantum computational advantage การรันนี้ใช้ classical CPU tensor contractions จำนวน draws ไม่เพิ่ม independent sample size. ไม่ได้จำลอง joint dependence ข้าม 3 sites ของคนเดียวกัน แม้ split ผู้ป่วยพร้อมทุก site

Missing marginalization ไม่ได้แก้ MNAR ด้วยตัวเอง Bootstrap intervals และ paired-t reproduction เป็น descriptive diagnostics ของ repeated CV ไม่ใช่ independent confirmatory inference

แนวคิดหลักอ้างอิง Han et al. (2018), [Unsupervised Generative Modeling Using Matrix Product States](https://arxiv.org/abs/1709.01662). Fixed clinical codec, input evidence และ conditional training implementation เป็นการออกแบบ v4 ในชุดนี้
