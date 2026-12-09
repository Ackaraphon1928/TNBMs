"""Thai teaching expansion for the v4 notebook. Does not change the predictor.

The explanations follow the actual fixed codec, conditional MPS contractions,
observed-data likelihood and sequential sampler implemented in trajectory_v4.
"""
import textwrap
import re


def enrich_notebook(cells, root):
    def md(text):
        # Dollar delimiters work consistently in classic Notebook and JupyterLab.
        text=re.sub(r'(?<!\\)\\\(', '$', text)
        text=re.sub(r'(?<!\\)\\\)', '$', text)
        text=re.sub(r'(?<!\\)\\\[', '$$', text)
        text=re.sub(r'(?<!\\)\\\]', '$$', text)
        return dict(cell_type='markdown', metadata={'tnbm_teaching':True},
                    source=textwrap.dedent(text).strip().splitlines(keepends=True))

    def code(text):
        return dict(cell_type='code', execution_count=None, metadata={'tnbm_teaching':True}, outputs=[],
                    source=textwrap.dedent(text).strip().splitlines(keepends=True))

    replacements={
    0:r'''
    # Rejurun Trajectory Lab v4 — TNBM only
    ## คู่มืออ่านโมเดลตั้งแต่ข้อมูลหนึ่งแถวจนถึง trajectory ที่ทำนาย

    เป้าหมายคือทำความเข้าใจว่า **ข้อมูลเข้าแต่ละตัวเดินทางไปที่ไหน แต่ละขั้นคำนวณอะไร และผลที่ได้ใช้ทำอะไรต่อ** ไม่ต้องอ่าน source ทุกบรรทัดก่อนจึงจะเข้าใจภาพรวม

    โมเดลรับ **demographics + baseline 7 fields** แล้วให้ predictive distribution ของ **R0 / R1 / R6 ในเดือน 1, 2, 3, 5, 8** โดยเรียนรู้เพียง TNBM tensors เท่านั้น Encoding, input evidence, inverse และ constraint เป็นสูตรคงที่ ไม่มี learned decoder

    เอกสารนี้ใช้ **Case 8 / rejuvenation** เป็นตัวอย่างหลักตลอดบท: ชาย อายุ 20 ปี, Fitzpatrick III, baseline R0=0.359 mm, R1=0.026 mm, R6=13.9 percent. ตัวอย่างการคำนวณใช้ weights เดิมจริง ไม่ได้สร้าง ground truth เพิ่ม

    | สิ่งที่ควรรู้ก่อนเปิดดูผล | ความหมาย |
    |---|---|
    | ข้อมูล | 26 independent synthetic mock subjects × 3 sites = 78 person-site records |
    | ค่าที่มี / หาย | 1,107 observed target cells / 63 missing target cells |
    | สิ่งที่ train | real MPS tensor entries 2,020 ค่า เมื่อ bond=2 |
    | Notebook ค่าเริ่มต้น | โหลด weights และผล CV ที่รันไว้; `RUN_CV=False`, `RETRAIN_FINAL=False` |
    | การทำนาย | ไม่ต้อง train ใหม่ต่อคน และไม่รับ future truth เป็น input |
    | ขอบเขต | เป็น synthetic-mock research; ยังไม่ใช่ clinical validation หรือหลักฐาน quantum computational advantage |

    **วิธีอ่าน:** อ่านภาพรวมกับตารางตัวแปรก่อน แล้วตาม Case 8 ในบท 1 → 2 → 3 → 4 → 7. บท 5–6 อธิบายการตรวจความถูกต้องและแยก train/test. บท 8–10 อธิบายวิธีประเมินและตีความ. สมการ MPS แบบละเอียดมีไว้ให้ย้อนตรวจการคำนวณจริง
    ''',
    1:r'''
    ## 1. เริ่มจากไฟล์ข้อมูล: หนึ่งแถวคืออะไร และจะทำนายช่วงไหน

    **หนึ่ง record คือหนึ่งคนในหนึ่ง site/project** ไม่ใช่หนึ่งคนอิสระใหม่: Case 8 จะมีหนึ่งแถว rejuvenation, หนึ่งแถว periorbital และหนึ่งแถว acne_scar. อายุ เพศ และ Fitzpatrick เป็นของคนเดียวกัน แต่ baseline และ outcomes อาจต่างกันตาม site

    ### 1.1 แกนเวลา: เริ่มนับจาก baseline

    | ชื่อใน CSV | เดือนจาก baseline | ความหมายใน protocol | เป็น predictive input หรือ target |
    |---|---:|---|---|
    | `BL` | 0 | baseline / session แรก | baseline input |
    | `S2` | 1 | session ที่ 2 | target horizon ที่ 1 |
    | `S3` | 2 | session ที่ 3 / complete treatment | target horizon ที่ 2 |
    | `FU1` | 3 | 1 เดือนหลัง complete treatment | target horizon ที่ 3 |
    | `FU3` | 5 | 3 เดือนหลัง complete treatment | target horizon ที่ 4 |
    | `FU6` | 8 | 6 เดือนหลัง complete treatment | target horizon ที่ 5 |

    ดังนั้นเดือน `[1,2,3,5,8]` **ไม่ได้หมายถึงทุกเดือนหลังฉีดครบ** แต่เป็นเดือนจาก baseline. ข้อมูลไม่ได้มี target เดือน 4,6,7 และโมเดลนี้ไม่ได้ฝึก continuous-time interpolation

    ### 1.2 Input contract: รู้เพียง 7 fields ตอนเริ่มต้น

    | Python column | ตัวแปร | หน่วย / ค่าที่รับ | ตัวอย่าง Case 8 | นำไปใช้ที่ไหน |
    |---|---|---|---|---|
    | `age_baseline_years` | อายุเริ่มต้น | ปี | 20 | fixed numeric evidence |
    | `sex` | เพศ | M / F | M | hard categorical evidence |
    | `Fitzpatrick` | skin-type category | III / IV / V | III | hard categorical evidence |
    | `group` | site/project | rejuvenation / periorbital / acne_scar | rejuvenation | hard categorical evidence |
    | `R0_BL_mm` | $b_{i0}$ | mm | 0.359 | numeric evidence และ inverse scale ของ R0 |
    | `R1_BL_mm` | $b_{i1}$ | mm | 0.026 | numeric evidence และ inverse scale ของ R1 |
    | `R6_BL_pct` | $b_{i2}$ | percent | 13.9 | numeric evidence และ inverse scale ของ R6 |

    R0/R1/R6 ใน notebook คือชื่อตัวแปรผลวัดตาม data contract ของ mock นี้. **R6=13.9 หมายถึง 13.9%** ไม่ใช่ 0.139; error 1 หน่วยของ R6 คือ 1 percentage point (pp). ไม่ cap R6 ที่ 100 เพราะ contract ของ mock นี้อนุญาตค่ามากกว่า 100

    ### 1.3 แยกข้อมูลออกเป็นสามส่วนด้วย `table_arrays()`

    | ผลลัพธ์ | ชนิด / shape | ความหมาย | ใช้ตอนใด |
    |---|---|---|---|
    | `X` | DataFrame `(78,7)` | baseline + demographic inputs | train และ inference |
    | `Y` | array `(78,5,3)` | future labels; NaN ถ้าไม่มี follow-up | train และ evaluation เท่านั้น |
    | `subject_id` | array `(78,)` | ตัวเชื่อมว่า record ไหนเป็นคนเดียวกัน | split / audit; ไม่เป็น predictor feature |

    `Y[i,t,k]` หมายถึง record ที่ `i`, target month index `t`, outcome index `k`. Month index 0,1,2,3,4 ตรงกับเดือน 1,2,3,5,8; outcome index 0,1,2 ตรงกับ R0,R1,R6

    **สิ่งที่ต้องแยกให้ได้:** การมี `Y` ในไฟล์สำหรับ train/score ไม่ได้แปลว่าโมเดลใช้ `Y` ของคนใหม่ตอนทำนาย. การทำนายจะเรียก `model.impute(X_new, ...)` ด้วย `X_new` เท่านั้น

    Cell ถัดไป unpack source, mock data, weights และ cached results ที่ฝังไว้ลง `Rejurun_v4_notebook_run`. `WORK` คือ path ของโฟลเดอร์นี้; `PAYLOAD` คือ bundle สำหรับพกไฟล์ ไม่ใช่ตัวแปรทางสถิติและไม่เป็น predictive input. Bootstrap cell ถูกย่อไว้เพื่อให้ตามบทเรียนง่าย
    ''',
    4:r'''
    ## 2. จาก input เป็นสิ่งที่ TNBM อ่านได้

    **รับเข้า:** `X` ที่ตรวจแล้วว่ามี 7 fields ครบ → **ทำ:** แปลงแต่ละ field เป็น evidence vector ด้วยสูตรคงที่ → **ได้:** list ของ 7 evidence arrays. ตอนนี้ยังไม่มีการทำนาย outcome และไม่มีการ fit อะไร

    ### 2.1 Evidence vector คืออะไร

    $e_j(s;x)$ เป็นน้ำหนักที่ input field ลำดับ $j$ ให้กับ categorical state $s$ ภายใน context site. ใช้มันกำหนดเงื่อนไขให้ TNBM ว่าเรากำลังถามถึงคนที่มี input แบบใด

    - **Hard evidence:** บอก category ที่ทราบแน่นอน. `group=rejuvenation` ตามลำดับ `[rejuvenation,periorbital,acne_scar]` ได้ `[1,0,0]`; `sex=M` ตาม `[M,F]` ได้ `[1,0]`
    - **Soft numeric evidence:** ตัวเลขจริง เช่นอายุ 20 หรือ R0=0.359 ถูกเขียนเป็นน้ำหนักบน fixed centers 5 จุด. ช่วยให้ตัวเลขใกล้กันให้ input representation ใกล้กัน แทนการตัดเป็น category แบบกระโดดทันที

    | Numeric input $x_j$ | Fixed centers $\mu_{ja}$ | Fixed width $h_j$ |
    |---|---|---:|
    | อายุ | 20,30,40,50,60 ปี | 10 ปี |
    | baseline R0 | 0,.25,.50,.75,1.00 mm | .15 mm |
    | baseline R1 | 0,.125,.250,.375,.500 mm | .08 mm |
    | baseline R6 | 0,40,80,120,160 percent | 25 pp |

    นิยาม $a$ เป็นดัชนีของ center และ $w_{ja}$ เป็นน้ำหนักก่อน normalize:

    $$
    \ell_{ja}=-\frac12\left(\frac{x_j-\mu_{ja}}{h_j}\right)^2,\qquad
    w_{ja}=\exp\{\max(\ell_{ja}-\max_a\ell_{ja},-28)\},\qquad
    e_j(a;x)=\frac{w_{ja}}{\sum_b w_{jb}}.
    $$

    `logw -= logw.max(...)` ช่วยความเสถียรของตัวเลข; floor -28 ป้องกันน้ำหนักเล็กจนหาย. ทั้งสองขั้นเป็นการคำนวณ ไม่ใช่ parameter ที่ train

    **ตัวอย่างอายุ 20 ปี:** evidence ประมาณ `[0.570350,0.345935,0.077188,0.006336,0.000191]`. น้ำหนักมากสุดอยู่ที่ center 20 แต่ยังส่งน้ำหนักให้ center ใกล้เคียง. ตัวเลขนี้ไม่ได้หมายความว่าอายุคนไข้ไม่แน่นอน หรือมีโอกาส 34.6% ที่คนไข้จะอายุ 30; เป็น fixed feature representation ของเลข 20 เท่านั้น

    Centers/width ไม่ได้เรียนจาก outcome และไม่ได้ใช้ donor outcomes. ส่วนนี้จึงไม่มี `fit()`, regression coefficients หรือ learned feature scales

    ### 2.2 TNBM เก็บอะไรไว้ใน weights

    TNBM ใช้ **Matrix Product State (MPS)** คือชุด tensor ที่ต่อกันเป็น chain. คำว่า site ใน MPS หมายถึงตำแหน่งใน chain; ต่างจาก `group` ซึ่งหมายถึง clinical site/project

    | คำศัพท์ | ความหมายใน v4 |
    |---|---|
    | physical state | category ที่ตำแหน่งหนึ่งใน chain เลือกได้ |
    | physical dimension $q_\ell$ | จำนวน categories ณ chain site $\ell$ |
    | bond index $\alpha_\ell$ | ดัชนีภายในที่เชื่อม tensor สองตัว; ไม่ใช่ patient ID หรือ outcome |
    | bond dimension $\chi$ | ขนาดของดัชนีภายใน; ค่า 2 จำกัด capacity/dependence ที่ chain ส่งต่อได้ |
    | tensor $A^{[\ell]}$ | array shape $(\chi_{\ell-1},q_\ell,\chi_\ell)$; entries เป็นค่าที่ train |
    | $\theta$ | vector ที่ flatten tensor entries ทุก site รวมกัน |

    ลำดับ chain คือ **7 context sites ก่อน**: group, sex, Fitzpatrick, age, baseline R0,R1,R6; แล้วตามด้วย **15 future sites** เรียงเดือนก่อนและ outcome ภายในเดือน:

    $$
    (R0_1,R1_1,R6_1;\ R0_2,R1_2,R6_2;\ R0_3,R1_3,R6_3;\
     R0_5,R1_5,R6_5;\ R0_8,R1_8,R6_8).
    $$

    ดังนั้น $L=22$, $q_{1:7}=(3,2,3,5,5,5,5)$, $q_{8:22}=33$. ขอบ chain มี bond dimension 1; ภายในมี bond=2. จำนวน tensor entries คือ $\sum_{\ell=1}^{22}\chi_{\ell-1}q_\ell\chi_\ell=2020$. เป็นจำนวน entries ที่ optimize ไม่ใช่จำนวน degrees of freedom อิสระหลังหัก gauge redundancy

    เมื่อเลือก state $s_\ell$ ที่แต่ละ site จะได้ slice $A^{[\ell]}(s_\ell)$ เป็น matrix และคูณตลอด chain ได้ scalar amplitude:

    $$
    \psi_\theta(\mathbf h,\mathbf c)
    =A^{[1]}(h_1)\cdots A^{[7]}(h_7)
     A^{[8]}(c_1)\cdots A^{[22]}(c_{15}).
    $$

    $\mathbf h$ คือ context-state indices ภายใน representation; $\mathbf c$ คือ future codes 15 ตัว. Amplitude อาจติดลบได้ แต่ Born mass $|\psi|^2$ ไม่ติดลบ. v4 ใช้ real tensors และ classical CPU contractions; ไม่มี EVS หรือ quantum hardware และแต่ละ outcome site ไม่ใช่ qubit หนึ่งตัว เพราะมี 33 states
    ''',
    6:r'''
    ## 3. ฝั่งฝึก: แปลง future truth เป็น codes ด้วย fixed codec

    **รับเข้า:** baseline $b_{ik}$, observed future value $y_{itk}$, observed mask $M_{itk}$ → **ทำ:** scale เทียบ baseline และแบ่ง bins → **ได้:** code array `C.shape=(N,5,3)` พร้อม audit counts. ขั้นนี้ยังไม่ได้เรียน probability

    ### 3.1 ทำไมใช้ baseline-relative ratio

    คนที่ baseline ต่างกันอาจมีค่าทำนายคนละสเกล. v4 เขียน outcome เป็นสัดส่วนเทียบ baseline ของ record นั้น:

    $$
    r_{itk}=\frac{y_{itk}}{b_{ik}+u_k},\qquad
    (u_0,u_1,u_2)=(0.01\ {\rm mm},0.01\ {\rm mm},1\ {\rm pp}).
    $$

    $u_k$ คือ **fixed offset** ที่หน่วยตรงกับ outcome ช่วยให้ตัวหารไม่เป็นศูนย์เมื่อ baseline เล็ก/เป็นศูนย์. ไม่ใช่ uniform random variable และไม่ใช่ learned noise. Ratio $r$ ไม่มีหน่วย; ค่า native $y$ และ baseline $b$ มีหน่วย

    ข้อดี: ไม่มี learned scaling/decoder และ inverse เป็นเพียงการคูณ. ข้อจำกัด: distribution ของ ratio ยังต้องเรียนจากข้อมูล, baseline เล็กอาจทำให้ ratio ไวต่อความคลาดเคลื่อน, fixed range อาจไม่ครอบคลุมข้อมูลใหม่

    ### 3.2 กำหนด bins และความหมายของ code ให้ชัด

    กำหนด $K=32$ positive bins, ratio upper bound $\rho_{\max}=2$, ความกว้าง $\Delta r=\rho_{\max}/K=0.0625$:

    $$
    C_{itk}=\begin{cases}
    -1,&M_{itk}=0\\
    0,&M_{itk}=1,\ y_{itk}=0\\
    1+\operatorname{clip}\left(\left\lfloor r_{itk}/\Delta r\right\rfloor,0,K-1\right),
     &M_{itk}=1,\ y_{itk}>0 .
    \end{cases}
    $$

    | ค่า code | ความหมาย | เป็นหนึ่งใน 33 physical states หรือไม่ |
    |---:|---|---|
    | -1 | ไม่มี observed target | ไม่เป็น state; ใช้ all-ones evidence |
    | 0 | observed value เท่ากับศูนย์จริง | ใช่: zero atom |
    | 1–32 | positive ratio อยู่ใน bin นั้น | ใช่ |

    Positive bins ใช้ขอบล่างรวม/ขอบบนไม่รวมตาม `floor`, ยกเว้นขอบ $\rho_{\max}=2$ ถูกเก็บใน bin 32. Code 1 ใช้กับ (0<r<0.0625); $r=0$ แยกเป็น atom 0. ค่าเกิน 2 ถูก clip ที่ bin สุดท้ายใน implementation และนับ `overflow_cells`; ต้องตรวจ audit นี้ก่อนใช้กับข้อมูลใหม่. ชุดปัจจุบัน overflow=0

    ### 3.3 ตัวอย่าง truth ของ Case 8, เดือน 1, R0

    $$
    b=0.359,\quad y=0.165,\quad b+u=0.369,\quad
    r=0.165/0.369=0.447154,\quad
    C=1+\lfloor0.447154/0.0625\rfloor=8.
    $$

    Code 8 คือ ratio bin ([0.4375,0.5)). ถ้า decode ที่ midpoint จะได้ $\hat r=0.46875$, $\hat y=0.46875(0.369)=0.17296875$ mm. ไม่เท่ากับ 0.165 พอดี เพราะ quantization ทิ้งรายละเอียดภายใน bin

    **นี่เป็นตัวอย่าง encoding ของ label เพื่อฝึก ไม่ใช่การทำนาย.** ตอนทำนายเราไม่รู้ 0.165; โมเดลต้องเลือก code จาก learned probability แทน และอาจสุ่มได้ code อื่น

    Case 8 ไม่มี truth ในเดือน 3 และ 5 จึงได้ codes `[-1,-1,-1]` ของแต่ละเดือน. ห้ามเปลี่ยนเป็น `[0,0,0]` เพราะจะเปลี่ยน “ไม่ทราบค่า” เป็น “ทราบว่ามีค่าเป็นศูนย์”
    ''',
    8:r'''
    ## 4. TNBM ฝึกอย่างไร: likelihood, missing data และ tensor contraction

    **รับเข้า:** fixed input evidence และ observed-code evidence → **ทำ:** คำนวณ conditional negative log likelihood และ gradient → **ได้:** tensors $\theta$ ที่ทำให้ observed codes มี conditional probability สูงขึ้น

    ### 4.1 แยก amplitude, unnormalized mass และ probability

    $|\psi_\theta(\mathbf h,\mathbf c)|^2$ เป็น nonnegative mass แต่ยังไม่ใช่ probability ที่รวม 1 จนกว่าจะ normalize. กำหนด evidence mass

    $$
    Z_\theta(e)=\sum_{\mathbf h,\mathbf c}
     |\psi_\theta(\mathbf h,\mathbf c)|^2
     \prod_{\ell=1}^{L}e_\ell(s_\ell),
     \qquad \mathbf s=(\mathbf h,\mathbf c).
    $$

    $Z_\theta(e)$ เป็น scalar positive สำหรับ evidence ชุดหนึ่ง. ถ้า $e_\ell=1$ ทุก state ทุก site จะเป็น normalization mass ของ joint Born model. เมื่อเป็น soft numeric input evidence เรารวม **squared amplitudes ตาม context weights** ไม่ใช่บวก amplitudes ก่อนแล้วค่อย square ซึ่งจะเป็นอีกการคำนวณหนึ่ง

    สำหรับ input $x_i$ กำหนด

    $$
    p_\theta(\mathbf c\mid x_i)=
    \frac{\sum_{\mathbf h}|\psi_\theta(\mathbf h,\mathbf c)|^2
                     \prod_{j=1}^{7}e_j(h_j;x_i)}
         {\sum_{\mathbf h,\mathbf c'}|\psi_\theta(\mathbf h,\mathbf c')|^2
                     \prod_{j=1}^{7}e_j(h_j;x_i)} .
    $$

    จึงเป็น predictive distribution ที่ conditional บน fixed evidence representation ของ input ไม่ใช่การทำนาย age/sex/site ใหม่ และไม่มี outcome regression อีกชุด

    ### 4.2 Missing targets: รวมทุกค่าที่เป็นไปได้แทนการเติม label

    Target evidence ที่ตำแหน่ง $a$ ของ future code ใช้

    $$
    e^Y_{ia}(s)=\begin{cases}
    \mathbf 1[s=C_{ia}],&\text{ถ้ามี observed code}\\
    1,&\text{ถ้า target หาย}.
    \end{cases}
    $$

    Observed code 8 ได้ one-hot vector มี 1 ตำแหน่งเดียว; observed zero ได้ one-hot ที่ state 0; missing ได้ `[1,1,...,1]` ครบ 33 ตำแหน่ง. All-ones เป็น **คำสั่งให้ sum over categories** ไม่ใช่การยืนยันว่า outcome missing มี uniform distribution หลัง condition ทุกอย่างแล้ว

    กำหนด $\mathcal O_i$ เป็นเซต targets ที่สังเกตได้. Likelihood ของสิ่งที่สังเกตคือ

    $$
    P_i=p_\theta(C_{i,\mathcal O_i}\mid x_i)
    =\sum_{\mathbf c_{\mathrm{mis}}}
       p_\theta(C_{i,\mathcal O_i},\mathbf c_{\mathrm{mis}}\mid x_i)
    =\frac{Z_\theta(e(x_i),e^Y_i)}
           {Z_\theta(e(x_i),\mathbf1_{\mathrm{future}})} .
    $$

    Case 8 มี 6 cells หายในเดือน 3/5. เราไม่ต้องเลือก truth สมมติจาก $33^6$ possibilities แต่ให้ contraction รวมทั้งหมด. ถ้าไม่มี observed targets เลย numerator=denominator, $P_i=1$, $-\log P_i=0$: record นั้นไม่ให้ข้อมูล outcome เพื่อฝึก

    การ marginalize นี้ไม่เติมค่าเป็น ground truth และไม่ได้สร้างผู้ป่วยใหม่ แต่ก็ไม่ได้เรียน attendance/missingness mechanism. ถ้าการหายเป็น MNAR อาจยังมี bias

    ### 4.3 Loss function และวิธี optimize

    $$
    \mathcal L(\theta)
    =-\frac1{N_{\mathrm{rec}}}\sum_i\log P_i
    =\frac1{N_{\mathrm{rec}}}\sum_i
     \left[\log Z_\theta(e(x_i),\mathbf1)
           -\log Z_\theta(e(x_i),e^Y_i)\right] .
    $$

    | สัญลักษณ์ / code | นิยาม | สิ่งที่ไม่ควรสับสน |
    |---|---|---|
    | `joint` | log evidence mass ที่ clamp targets ที่ทราบ | ไม่ใช่ log probability ที่ normalize เสร็จแล้ว |
    | `context` | log evidence mass ที่ condition input และปล่อย future ทั้งหมด | ไม่ใช่ learned kernel mean |
    | `context - joint` | negative log likelihood ต่อ record | log probability คือ `joint - context` |
    | `gjoint`, `gcontext` | gradient ของ mean log evidence mass ต่อ $\theta$ | ไม่ใช่ parameter ของ component อื่น |
    | gradient ของ loss | `gcontext - gjoint` shape `(2020,)` | บอกทิศ sensitivity ไม่ใช่ค่าทำนาย R0/R1/R6 |

    NLL ใช้ natural logarithm จึงวัดเป็น nats ต่อ record. L-BFGS-B ใช้ loss และ analytic gradient เพื่อเสนอการเปลี่ยน tensors พร้อม line search และข้อมูล curvature โดยประมาณ. ไม่ใช่การสุ่มผู้ป่วยเพื่อแก้ weights และไม่ใช่การฝึก decoder. ค่า 300 คือ iteration budget ไม่ใช่จำนวนผู้ป่วยหรือจำนวน predictive draws

    Training objective เฉลี่ย **joint observed-code NLL ต่อ record** ไม่ใช่ CRPS และไม่ใช่ NLL ต่อ observed cell. Record ที่มีเป้าหมายมากกว่ามี joint event ที่ต้องอธิบายมากกว่า. ในข้อมูลนี้แต่ละคนมี 3 site records จึงมี 3 contributions ต่อ training objective

    ค่า train NLL final fit เดิมลดจาก 58.2841 เป็น 25.3240 แต่ถึง iteration budget; loss ลดไม่ได้รับประกัน generalization หรือ convergence. **การขยายคำอธิบายนี้ไม่ได้ fit weights ใหม่หรือเปลี่ยนคะแนนที่รายงาน**

    ### 4.4 ทำไมใช้ double-layer tensor contraction

    ให้ $F_{\ell}$ เป็น forward environment matrix หลัง site $\ell$, มี shape $(\chi_\ell,\chi_\ell)$. ค่าเริ่มต้น $F_0=[1]$. สำหรับ real tensors:

    $$
    \widetilde F_\ell[a,b]
    =\sum_{\alpha,\beta,s}
     F_{\ell-1}[\alpha,\beta]\,
     A^{[\ell]}_{\alpha,s,a}
     A^{[\ell]}_{\beta,s,b}\,e_\ell(s).
    $$

    มี $A$ สองตัวเพราะ Born mass เป็น amplitude squared. ดัชนี $\alpha,\beta$ เป็น left bonds ของสอง layer; (a,b) เป็น right bonds; $s$ เป็น physical state ที่ sum ตาม evidence. $F_\ell$ เป็น matrix ที่ใช้คำนวณ ไม่ใช่ข้อมูลผู้ป่วยหรือ learnable state เพิ่ม

    แต่ละขั้น normalize ด้วย $t_\ell=\operatorname{tr}(\widetilde F_\ell)>0$, $F_\ell=\widetilde F_\ell/t_\ell$, และเก็บ $\log t_\ell$. ที่ขอบขวา bond=1 จะได้

    $$
    \log Z_\theta(e)=\sum_{\ell=1}^{L}\log t_\ell .
    $$

    ช่วยหลีกเลี่ยงการคูณเลขเล็กจน underflow. `left` / `right` ใน source คือ environments ของการ contraction; ไม่ใช่ clinical R0/R1/R6 และไม่เพิ่มพารามิเตอร์. Exact contraction หมายถึงไม่ approximate ด้วยการ enumerate สุ่ม state จำนวนจำกัดสำหรับ normalization; ยังอยู่ภายใต้ floating-point precision
    ''',
    10:r'''
    ## 5. ตรวจว่าคำนวณถูกก่อนตีความว่าโมเดลดีหรือไม่

    ความถูกต้องของ implementation กับความแม่นยำต่อคนใหม่เป็นคนละคำถาม

    | Check | ทำอะไร | ผ่านแล้วบอกอะไร |
    |---|---|---|
    | Exact enumeration ใน chain เล็ก | รวม state ทุกชุดด้วย brute force เทียบ contraction | สูตร normalization/evidence ถูกในระบบที่ตรวจตรงได้ |
    | Finite-difference gradient | เปลี่ยน tensor entry เล็กน้อยเทียบ analytic gradient | optimizer ได้ sensitivity ที่ถูกต้องใน tolerance |
    | Joint sampler frequency | สุ่มจำนวนมากเทียบ tiny joint distribution | sampler ไม่ได้สุ่ม marginals แยกกันผิดวิธี |
    | Path log probability | รวม log sequential probabilities เทียบ exact joint log p | การต่อ conditional probabilities สอดคล้องกัน |
    | Missing marginalization | ปล่อย evidence=1 และตรวจ no-target log p=0 | missing ไม่ถูกแปลงเป็น zero label |
    | Future/ID poisoning | เพิ่ม fields ที่ไม่ควรใช้แล้ว prediction คงเดิม | inference ใช้ 7 inputs ที่อนุญาต |
    | Codec half-bin bound | ตรวจ round-trip error ก่อน projection | quantization ตรงกับนิยาม bins |
    | Save/load equivalence | โหลด checkpoint แล้วใช้ seed เดิม | inference weights ถูกเก็บครบ ไม่มี hidden fitted decoder |

    บาง validation checks fit **TNBM ขนาดการทดลองเพียง 3 iterations** เพื่อทดสอบ interface/checkpoint ไม่ใช่การ retrain final model และไม่แก้ weights/OOF scores ที่รายงาน. การผ่าน checks เหล่านี้ยังไม่พิสูจน์ว่าข้อมูลน้อยเพียงพอ หรือ clinical predictions ใช้ได้จริง
    ''',
    12:r'''
    ## 6. แยก “ฝึก”, “ทำนายคนที่ไม่อยู่ใน train” และ “final fit”

    ### 6.1 Out-of-fold evaluation: ทำไมต้อง split ตามคน

    ถ้า Case 8 rejuvenation อยู่ train แต่ Case 8 periorbital อยู่ test จะเป็นคนเดียวกันทั้งสองฝั่ง. การประเมินจึงแบ่ง **subject IDs ก่อน** แล้วเก็บ 3 sites ของคนเดียวกันไว้ fold เดียวกัน

    | ขั้นใน outer fold | รับอะไร | ทำอะไร / ได้อะไร |
    |---|---|---|
    | Split | 26 subject IDs | train 17 หรือ 18 คน; test 9 หรือ 8 คน |
    | Train TNBM | `X_train`, `Y_train` ที่ mask ตาม observation | fit tensors จาก train เท่านั้น |
    | Predict | `X_test` อย่างเดียว | draws `(N_test,256,5,3)` |
    | Score | draws, `Y_test`, train-only score scale | ใช้ truth เฉพาะ observed support หลัง predict |
    | Aggregate | site/repeat scores | เฉลี่ยภายใน subject แล้วเฉลี่ย subjects |

    ทำ 3 folds × 3 partitions (split seeds 11,29,47) รวม **9 fits ของ TNBM แบบเดียวกัน** ไม่ใช่การเปรียบเทียบ 9 model families. แต่ละคนถูก held out 1 ครั้งต่อ repeat; repeated CV ใช้คนเดิม จึงไม่ได้กลายเป็น 78 independent people

    ### 6.2 Final fit และตัวอย่างเดิน flow

    `results/final_TNBM.npz` เป็น TNBM ที่ fit ทั้ง 26 คนเพื่อโหลดใช้ / อธิบายการคำนวณ. Case 8 อยู่ใน final training data ดังนั้นตัวอย่าง detailed flow ในบท 7 เป็น **descriptive inference walkthrough** ไม่ใช่ผล generalization ของ Case 8

    คะแนนที่รายงานใช้ OOF weights ที่ไม่ได้เห็น subject นั้น. Notebook จะแสดง OOF ของ Case 8 แยกไว้เพื่อไม่ปนกับตัวอย่าง final-fit. ผู้ป่วยใหม่ที่มี input ตาม contract ใช้ขั้น inference เดียวกัน แต่ไม่ต้องมี future truth

    `RUN_CV=False` อ่านผล 9 fits ที่ฝังไว้; ถ้า True จะ fit/evaluate ใหม่. เมื่อเปลี่ยน bond/bins/evidence/steps ควรเลือกด้วย inner subject validation ไม่เลือกค่าที่ชนะ outer scores ที่เห็นแล้ว
    ''',
    14:r'''
    ## 7. หลังฝึกเสร็จ: baseline → learned probability → trajectory

    **รับเข้า:** `X_new` 7 fields และ frozen TNBM tensors → **ทำ:** condition input, สุ่ม 15 future codes แบบ sequential, inverse → **ได้:** joint predictive draws shape `(B,D,5,3)` โดย $B$ คือจำนวน person-site inputs และ $D$ คือจำนวน draws ต่อ input

    ### 7.1 ทำไมไม่มี future truth ในฟังก์ชันทำนาย

    `model.impute(X_new,n_draws=256,seed=123)` เรียก `predict_draws()` → `sample_codes()` → `FixedCodec.decode()`. เส้นทางนี้ไม่อ่าน `Y`, attendance หรือ mask ของ future คนใหม่. ชื่อ `impute` เป็นชื่อ interface ที่เก็บไว้; พฤติกรรมจริงเป็น baseline-only forecasting ไม่ใช่การเติม target โดยอาศัย future visits ที่มองเห็น

    ### 7.2 คำนวณ distribution ของ code ถัดไปจาก frozen tensors

    หลัง contract 7 context evidence vectors ได้ forward environment $F_7(x)$. Backward environment $B_{\ell+1}$ รวม future sites ที่ยังไม่สุ่มโดยปล่อย evidence=1 ทั้งหมด. สำหรับ code candidate $s$ ที่ site $\ell$:

    $$
    q_\ell(s)=\sum_{\alpha,\beta,a,b}
     F_{\ell-1}[\alpha,\beta]\,
     A^{[\ell]}_{\alpha,s,a}
     A^{[\ell]}_{\beta,s,b}B_{\ell+1}[a,b],
     \qquad
     p_\ell(s)=\frac{q_\ell(s)}{\sum_vq_\ell(v)} .
    $$

    $q_\ell(s)$ คือ unnormalized mass ของ candidate code; $p_\ell(s)$ คือ probability vector ความยาว 33 ที่รวม 1. $B$ ในสมการนี้คือ backward matrix ไม่ใช่จำนวน inputs $B$ ใน shape; ใน code เรียก `right`. ทั้งหมดคำนวณจาก tensors และ sampled prefix ไม่มี outcome parameters อีกชุด

    สุ่ม $U_\ell\sim\operatorname{Uniform}(0,1)$ แล้วเลือก code ที่ CDF ครอบคลุมค่านั้น. จากนั้น update forward environment ด้วย **code ที่เลือกจริง** ก่อนคำนวณ probability ของ site ถัดไป

    $$
    p_\theta(c_1,\ldots,c_{15}\mid x)
    =\prod_{a=1}^{15}p_\theta(c_a\mid x,c_1,\ldots,c_{a-1}).
    $$

    นี่คือการรักษา joint/temporal dependence: การเลือก R0 เดือน 1 อาจเปลี่ยน conditional distribution ของ R1/R6 เดือน 1 และเดือนต่อไป. ถ้าสุ่มจาก one-site marginals ทุกค่าแยกกัน จะไม่ได้ distribution เดียวกับ TNBM โดยทั่วไป

    ### 7.3 ตัวเลขจริงของตัวอย่างสุ่มหนึ่ง trajectory

    ใช้ Case 8 กับ `n_draws=1, seed=9103`. ที่ target แรก R0 เดือน 1:

    - uniform draw $U=0.53982223$
    - CDF ถึง code 9 ประมาณ 0.49453627; ถึง code 10 ประมาณ 0.59566923
    - $0.49453627<U\le0.59566923$ จึงเลือก **code 10** ซึ่งมี conditional probability 0.10113295
    - ไม่ใช่การเลือก code ที่ p มากสุด: วิธีนั้นคือ mode/argmax ไม่ใช่การสุ่มตาม distribution

    เมื่อได้ code 10 จะใช้ prefix `[10]` สำหรับ R1 เดือน 1 แล้วทำซ้ำจนได้ 15 codes. ตัวอย่างก่อนหน้านี้ที่ใช้ draws=10 หรือ trace ที่ export ด้วย draws=20,000 อาจได้ prefix หลัง site แรกต่างกันแม้ seed เดียว เพราะ implementation ใช้ random numbers แบบ batched ทีละ site; เมื่อล็อก **ทั้ง seed, จำนวน draws และ input batch** จะทำซ้ำได้

    ### 7.4 Fixed inverse: code ไม่ใช่ค่าผิวหนังโดยตรง

    $$
    \widehat r(c)=\begin{cases}
    0,&c=0\\
    (c-0.5)\Delta r,&c=1,\ldots,32
    \end{cases},
    \qquad
    \widehat y_{itk}=\widehat r(C_{itk})(b_{ik}+u_k).
    $$

    R0 เดือน 1 ที่สุ่มได้ code 10:

    $$
    \widehat r=9.5(0.0625)=0.59375,\qquad
    \widehat y=0.59375(0.359+0.01)=0.21909375\ {\rm mm}.
    $$

    ค่า 0.21909 เป็น **หนึ่ง sampled possibility** ไม่ใช่ predictive median และไม่จำเป็นต้องเท่ากับ truth 0.165. ความแม่นยำต้องประเมิน distribution ของ draws หลายครั้งบน held-out subjects

    สุดท้าย enforce $R1\leftarrow\min(R1,R0)$ ต่อ draw/month เพื่อให้ตรงกับ mock-domain constraint. ตัวอย่างสมมติ raw R0=0.040, raw R1=0.055 จะกลายเป็น R1=0.040 mm. ไม่ได้ train parameter เพิ่ม แต่ projection เปลี่ยน distribution ของ native outputs; raw code probabilities กับ projected outcome probabilities จึงต้องแยกกัน

    ### 7.5 จาก draws เป็น output สำหรับอ่านผล

    | ผลลัพธ์ | Shape เมื่อมี 1 input และ D=256 | ความหมาย |
    |---|---|---|
    | sampled codes | `(1,256,5,3)` | categorical joint samples ก่อน inverse |
    | `draws` | `(1,256,5,3)` | joint native trajectories หลัง inverse/projection |
    | median / mean | `(1,5,3)` | point summary แยก coordinate |
    | low90 / high90 | `(1,5,3)` | empirical 5th / 95th percentiles |

    Draw index เดียวกันคือ trajectory ครบ 15 ค่า. ถ้าเลือก R0 จาก draw 1 และ R1 จาก draw 20 มาประกอบเป็นเส้นเดียวกันจะไม่ใช่ joint draw เดิม. Coordinate-wise median เป็น summary และอาจไม่ตรงกับ trajectory ใดที่สุ่มได้จริง

    90% predictive interval แสดงความกระจายที่ model เรียนรู้ใน setup นี้ ไม่ใช่ confidence interval ของ clinical mean หรือการรวม parameter uncertainty เต็มแบบ Bayesian. การเพิ่ม D ทำให้ประมาณ distribution ของ frozen model ละเอียดขึ้น แต่ไม่เพิ่มจำนวน training subjects หรือ expressive capacity
    ''',
    16:r'''
    ## 8. ประเมิน output อย่างไรด้วย metrics เดิม

    **รับเข้า:** projected predictive draws, held-out observed truth และ normalization จาก training fold → **ทำ:** masked scoring → **ได้:** record/site/subject summaries โดยไม่มีการ fit predictor component เพิ่ม

    ให้ $s_{tk}$ เป็น observed outer-training SD ของ outcome $k$ ที่เดือน $t$ โดยมี floor `[0.005 mm,0.005 mm,1 pp]`. ใช้ $\widetilde y=y/s_{tk}$, $\widetilde x_d=\wide\hat y_d/s_{tk}$ ใน normalized metrics. SD เป็น **สถิติของ scorer** ไม่เข้า `sample_codes()` หรือ `decode()` และไม่เป็น learned scaler ของ predictor

    ### 8.1 CRPS: ตรวจ distribution รายค่า ไม่ใช่เฉพาะจุดกลาง

    $$
    \operatorname{CRPS}
    =\frac1D\sum_d|\widetilde x_d-\widetilde y|
     -\frac1{2D^2}\sum_{d,d'}|\widetilde x_d-\widetilde x_{d'}| .
    $$

    เทอมแรกวัดระยะจาก draws ถึง truth; เทอมสองปรับตาม spread ของ predictive samples. ไม่ควรตีความว่าทำ samples แคบหรือกว้างที่สุดแล้วจะดีเสมอ. ค่าต่ำดีกว่า. ใช้ empirical V-statistic denominator $D^2$ ตาม v3

    ### 8.2 Energy: ตรวจ R0/R1/R6 ร่วมกันใน visit

    เปลี่ยน absolute distance ของ CRPS เป็น Euclidean norm ของ vector 3 outcomes แล้วหาร $\sqrt3$. คำนวณเฉพาะ visit ที่ truth ครบทั้ง 3 ค่า จึงทดสอบ multivariate predictive distribution. `TrajectoryEnergy` เพิ่ม diagnostic ที่รวมทุก observed coordinate ของเส้น แล้วหารรากของจำนวน coordinates ที่ใช้

    ### 8.3 Variogram: ตรวจโครงสร้างความต่างระหว่างเดือน

    สำหรับคู่เดือน $t<u$ ของ outcome เดียวกัน เปรียบเทียบ

    $$
    \left[
     \frac1D\sum_d|\widetilde x_{dtk}-\widetilde x_{duk}|^{0.5}
     -|\widetilde y_{tk}-\widetilde y_{uk}|^{0.5}
    \right]^2 .
    $$

    เฉลี่ยเฉพาะคู่ที่ truth มีทั้งสองเดือน. มีคู่เวลาได้มากสุด 10 คู่ต่อ outcome. Marginals อาจใกล้ truth แต่ Variogram ยังสูงได้ถ้า TNBM รักษาความสัมพันธ์ข้ามเวลาไม่ดี

    ### 8.4 MAE และ uncertainty metrics

    | Metric | คำนวณจากอะไร | อ่านอย่างไร |
    |---|---|---|
    | normalized MAE | abs(median ของ normalized draws − normalized truth) | point forecast error; ต่ำดีกว่า |
    | Coverage90 | truth อยู่ระหว่าง quantile .05/.95 หรือไม่ | nominal target .90; ต้องอ่านคู่ width/CRPS |
    | Width90 | (high90−low90)/$s_{tk}$ | ช่วงทำนายกว้างแค่ไหน; ต่ำไม่จำเป็นต้องดีกว่า |
    | native MAE / RMSE / CRPS | ใช้หน่วย native แยก outcome | R0/R1 เป็น mm, R6 เป็น pp |

    `M=isfinite(Y)` ระบุ truth ที่นำมาคิดคะแนน. ไม่มี truth จะไม่เพิ่ม numerator หรือ denominator; observed zero ยังถูก score. การวาดเส้นผ่านเดือนที่ไม่มี truth ไม่ได้สร้างคะแนนความถูกต้องของเดือนนั้น

    ### 8.5 Aggregation: ไม่ให้ draws หรือ visits กลายเป็นจำนวนคนใหม่

    ภายใน record คำนวณ metric บน support ที่มี → เฉลี่ย sites ใน subject/repeat → เฉลี่ย repeats ภายใน subject → เฉลี่ย 26 independent subjects. Subject ที่ follow-up หายบางส่วนยังมี record-level score จากส่วนที่สังเกตได้; จำนวน observed support แสดงแยกใน results

    ผลเดิม: CRPS=0.250520, Energy=0.308355, Variogram=0.057927, MAE=0.347489, Coverage90=0.853324, Width90=1.325524. เป็น OOF ไม่ใช่ final-fit walkthrough. Bootstrap intervals เป็น descriptive subject-cluster summaries เพราะ CV fits แชร์ข้อมูล ไม่ใช่ independent confirmatory CIs
    ''',
    18:r'''
    ## 9. อ่านภาพและ insight โดยย้อนกลับไปที่ data flow

    กราฟต่อไปนี้เก็บไว้จากการทดลองเดิมครบถ้วน โดย cell ก่อนภาพเรียก `build_analysis()` เพื่อสร้าง diagnostics จาก cached OOF draws / frozen final TNBM. ไม่มีการเพิ่ม model family หรือ fit outcome decoder

    | กราฟ | ตรวจขั้นใดใน flow | สิ่งที่ตอบได้ | สิ่งที่ยังตอบไม่ได้ |
    |---|---|---|---|
    | Attendance | data/mask | ground truth รองรับตรงไหน | missing mechanism เป็น MCAR/MAR/MNAR หรือไม่ |
    | Training loss | tensor optimization | train likelihood ดีขึ้นไหม | generalization ดีขึ้นตามหรือไม่ |
    | Probability vs frequencies | sampler | สุ่มตาม learned p หรือไม่ | learned p ถูกกับคนใหม่หรือไม่ |
    | Quantization | fixed codec | representation เสียรายละเอียดเท่าไร | model prediction accuracy ทั้งหมด |
    | OOF curves/errors | full forecast | held-out prediction bias/error | clinical efficacy |
    | Calibration/Width | predictive distribution | uncertainty แคบ/กว้างหรือคลาดตำแหน่ง | full Bayesian uncertainty |
    | Correlation/Variogram | joint dependence | รักษา structure ระหว่าง targets ไหม | quantum computational advantage |
    | Demographics | conditional performance | subgroup ใดมี residual difficulty | causal clinical demographic effects |

    **OOF figures** ใช้คนที่ไม่อยู่ใน training fold; **final-fit probability figures** ใช้ weights ที่ fit ทั้งข้อมูลเพื่ออธิบาย implementation. อ่าน caption ก่อนนำภาพไปใช้ในรายงาน
    ''',
    50:r'''
    ## 10. สรุปสิ่งที่เรียนรู้จาก flow และผลจริง

    ถ้า model ให้ผลไม่ดี ควรแยกถามว่าเกิดจากขั้นใด แทนการเพิ่ม draws หรือพารามิเตอร์พร้อมกันทั้งหมด

    | จุดที่สงสัย | หลักฐานที่ดู | ทางพัฒนาเฉพาะ TNBM ที่ควรทดลอง |
    |---|---|---|
    | fixed representation หยาบ | quantization / overflow audit | bins และ fixed target scaling; ยอมรับ trade-off dimension/sparsity |
    | input conditioning ไม่เพียงพอ | subgroup curves และ site-specific calibration | fixed evidence settings / context-output site order |
    | tensor capacity จำกัด | dependence errors + train/validation behavior | bond dimension; ต้องระวัง overfit |
    | optimization ยังไม่สุด | terminal NLL / gradient / status | iterations, initialization, regularization ด้วย inner validation |
    | sampler ผิด | exact tiny-system tests / learned-p frequencies | ตรวจ contraction, prefix update และ normalization |
    | Monte Carlo ยังไม่นิ่ง | fixed-weights draw sensitivity | เพิ่ม D โดยย้ำว่าไม่ได้ train ใหม่ |

    ผลที่ควรรายงานตรงไปตรงมา:

    - Coverage90 85.3% ยังต่ำกว่า 90%; periorbital 76.8% เป็นจุดเด่นที่ควรตรวจ
    - 7/9 outer fits และ final full-data fit ถึง budget ไม่อ้าง convergence
    - Mean off-diagonal correlation gap ประมาณ 0.187; sampler ถูกต้องไม่ได้แปลว่า learned distribution ถูกต้อง
    - R1 projection กระทบประมาณ 12.6% ของ record-draw-visits จึงต้องแยก raw code distribution กับ native outputs
    - Fitzpatrick III / อายุ 50–60 มี residual errors สูงกว่าใน mock แต่ N ย่อยเล็กและ mock มี designed demographic stress patterns
    - มี 26 independent subjects เท่าเดิม แม้จะสร้าง predictive draws หลายพันเส้น

    ยังไม่จำลอง joint dependence ข้ามสาม clinical sites ในคนเดียวกัน, ไม่จำลอง MNAR, baseline ต้องครบ และ fixed grids อาจอิ่มตัวนอกช่วงเดิม. การปรับ settings หลังเห็นผล outer CV ต้องใช้ validation/test protocol ที่เหมาะสมใหม่

    อ้างอิงหลักการ MPS Born machine: Han et al. (2018), [Unsupervised Generative Modeling Using Matrix Product States](https://arxiv.org/abs/1709.01662). Fixed clinical codec, conditional evidence และ implementation ใน notebook เป็นการออกแบบ v4 ชุดนี้
    ''',
    52:r'''
    ## 11. ใช้งานจริงหลังมี weights: ไม่ต้อง train ต่อคน

    `TNBMTrajectory.load(...)` โหลดเฉพาะ tensors, fixed-config metadata และ history. ไม่มี learned decoder หรือ reference donor outcomes ที่ต้อง fit เพิ่ม

    | การกระทำ | ใช้ future labels หรือไม่ | เปลี่ยน tensors หรือไม่ |
    |---|---|---|
    | `load()` | ไม่ใช้ | โหลดค่าที่เคยเรียนแล้ว |
    | `impute(X_new,...)` | ไม่ใช้ | ไม่เปลี่ยน |
    | `sample_codes(X_new,...)` | ไม่ใช้ | ไม่เปลี่ยน |
    | `codec.decode(X_new,codes)` | ไม่ใช้ | ไม่เปลี่ยน |
    | `fit(X_train,Y_train,...)` | ใช้ observed labels | เปลี่ยนเฉพาะ TNBM tensors |
    | `point_losses(draws,Y_test,...)` | ใช้ truth เพื่อ score หลัง predict | ไม่เปลี่ยน predictor |

    `RETRAIN_FINAL=False` เป็นค่าเริ่มต้น. เปลี่ยน True เฉพาะเมื่อต้องการ fit final TNBM ใหม่ด้วย data/config ที่ตั้งไว้; ไม่ควรใช้ final-fit predictions แทน OOF score

    ตรวจ input ก่อนใช้: 7 fields ครบ ไม่มี NaN, category ตรง schema, native units ถูกต้อง, R0>0 และ 0≤R1≤R0 ตาม mock contract. ถ้าต้องการ forecast อีก clinical site ให้เปลี่ยน group และ baseline ของ site นั้นตามข้อมูลจริง ไม่ใช่คัดลอก baseline ไปโดยสมมติว่าเหมือนกัน
    '''}

    glossary=md(r'''
    ## แผนที่ตัวแปร: อ่านสัญลักษณ์และ shapes ก่อนเดิน flow

    ### A. ดัชนีและข้อมูล

    | สัญลักษณ์ / Python | นิยาม | ช่วง / shape ในชุดนี้ |
    |---|---|---|
    | $N_{\rm subj}$ | จำนวน independent subjects | 26 |
    | $N_{\rm rec}$, `len(X)` | จำนวน person-site records | 78 ใน full fit; 51/54 ใน outer train |
    | $i$ | record index | Python 0…N_rec−1; ไม่ใช่หมายเลข case โดยอัตโนมัติ |
    | $t$, `MONTHS[t]` | horizon index และเดือนจริง | t=0…4 → month=1,2,3,5,8 |
    | $k$, `METRICS[k]` | outcome index และชื่อ | k=0,1,2 → R0,R1,R6 |
    | $d$ | predictive draw index | 0…D−1 |
    | $B_{\rm input}$ | จำนวน inputs ใน prediction batch | 1 ใน walkthrough; ไม่ใช่ bond dimension |
    | $D$, `n_draws` | จำนวน joint draws ต่อ input | 256 ในผลหลัก; ไม่ใช่จำนวนผู้ป่วย/quantum shots |
    | $X$, $\mathbf x_i$ | input table / input ของหนึ่ง record | `(N_rec,7)` / 7 fields |
    | $b_{ik}$, `baseline(X)` | baseline outcome ของ record | `(N_rec,3)`; mm,mm,percent |
    | $Y$, $y_{itk}$ | future labels / หนึ่ง observed value | `(N_rec,5,3)`; NaN เมื่อหาย |
    | $M_{itk}$ | observed mask | true ถ้า `isfinite(Y[i,t,k])`; zero จริงยัง true |
    | `subject_id` | record-to-person mapping | ใช้ split/aggregation ไม่เข้า predictor |

    ### B. Encoding และ probability

    | สัญลักษณ์ / Python | นิยาม | สถานะ |
    |---|---|---|
    | $u_k$, `OFFSETS` | fixed denominator offsets `[.01,.01,1]` | ไม่ train |
    | $r_{itk}$ | ratio (y/(b+u)) | คำนวณจาก observed targets ตอน train |
    | $K$, `positive_bins` | จำนวน positive bins | 32; รวม zero atom เป็น 33 states |
    | $\rho_{\max}$, `ratio_upper` | ขอบบน fixed ratio | 2.0 |
    | $\Delta r$ | ความกว้าง positive bin | .0625 |
    | $C_{itk}$, `codes` | discrete target codes | -1 missing, 0 exact zero, 1…32 positive |
    | $e_\ell(s)$ | evidence weight ของ state s ที่ chain site $\ell$ | context soft/hard, observed output one-hot, missing output all-ones |
    | $\mu_{ja},h_j$ | numeric evidence centers / width | fixed hyperparameters ไม่ train |
    | $\mathbf h$ | internal categorical context indices | sum over ตาม fixed input evidence |
    | $\mathbf c$ | future code vector เรียง 15 targets | `(15,)` ต่อ joint draw |
    | $\psi_\theta$ | scalar MPS amplitude | real; square แล้วจึงเป็น nonnegative mass |
    | $Z_\theta(e)$ | summed Born mass ภายใต้ evidence | scalar; numerator/denominator ของ conditional p |
    | $p_\theta(\mathbf c\mid x)$ | learned joint conditional code probability | distribution ที่ใช้สุ่ม ไม่ใช่ค่า R โดยตรง |
    | $U$ | Uniform(0,1) random draw สำหรับ inverse CDF | ตัวสุ่ม ไม่ใช่ offset $u_k$ |

    ### C. Tensor model และผลลัพธ์

    | สัญลักษณ์ / Python | นิยาม | Shape / ค่า |
    |---|---|---|
    | $L$ | จำนวน chain sites | 22 = 7 context + 15 future |
    | $\ell$ | chain-site index ในสมการ | 1…22; code loops ใช้ 0…21 |
    | $q_\ell$, `physical_dims` | จำนวน states ของ chain site | 3/2/3/5/5/5/5 แล้ว 33 × 15 |
    | $\alpha_\ell,\chi_\ell$ | bond index / bond dimension | ขอบ 1, ภายใน 2 |
    | $A^{[\ell]}$, `unpack()` | tensor / list ของ tensors | `(left_bond,physical_state,right_bond)` |
    | $\theta$, `mps.theta` | flatten entries ของ tensors ทั้งหมด | `(2020,)`; train เฉพาะชุดนี้ |
    | $F_\ell,B_\ell$ | forward/backward environments | bond×bond matrices; ไม่เป็น trainable parameters |
    | $\mathcal L$ | mean observed-code conditional NLL | training objective ไม่ใช่ CRPS |
    | `draws` | sampled native trajectories หลัง inverse/project | `(B_input,D,5,3)` |
    | `median`, `mean`, `low90`, `high90` | summaries ข้าม draw axis | `(B_input,5,3)` |
    | $s_{tk}$, `training_scale` | train-only scale สำหรับ normalized score | `(5,3)`; scorer statistic ไม่เข้า inference |

    คำว่า **fixed** หมายถึงประกาศไว้โดยไม่ fit จาก training outcomes แต่ยังเป็น design choice/hyperparameter ที่ส่งผลต่อคุณภาพ; ไม่ได้แปลว่าเลือกได้ดีที่สุดแล้ว. ส่วน **learned** ใน v4 หมายถึง tensor entries ที่ optimizer เปลี่ยนตาม likelihood

    ### D. Config และตัวแปรควบคุมการรัน

    | ชื่อใน code | ค่าเริ่มต้น | ทำหน้าที่อะไร | เป็น learned parameter หรือไม่ |
    |---|---|---|---|
    | `seed` ใน Config | 20261103 | สุ่มค่าเริ่มต้นของ tensors; fold ใช้ base+100×repeat+fold | ไม่ใช่; เป็น reproducibility setting |
    | `bond` | 2 | กำหนด capacity/ขนาด bond ภายใน MPS | เป็น hyperparameter; entries ภายใน tensor ต่างหากที่ train |
    | `positive_bins` | 32 | ความละเอียดของ positive ratio codes | fixed codec hyperparameter |
    | `ratio_upper` | 2.0 | ขอบบนของ ratio range | fixed codec hyperparameter |
    | `mps_steps` | 300 | จำนวน optimizer iterations สูงสุด | training budget |
    | `n_draws` | 256 | จำนวน joint samples ต่อ input | sampling budget; ไม่ทำให้ weights เปลี่ยน |
    | `decode_mode` | midpoint | inverse ที่จุดกึ่งกลาง bin | fixed rule; uniform เป็นตัวเลือก jitter ที่ไม่ได้ใช้ในผลหลัก |
    | `seed` ของ `impute/sample_codes` | เช่น123 หรือ9103 | ควบคุม uniform draws ที่ใช้สุ่ม predictive trajectories | แยกจาก seed การฝึก |
    | split seeds | 11,29,47 | แบ่ง subject folds แต่ละ CV repeat | แยกจาก seeds การฝึกและ sampling |
    | `RUN_CV` | False | ใช้ cached CV หรือรัน9 outer TNBMs ใหม่ | ตัวเลือกการรัน |
    | `RETRAIN_FINAL` | False | โหลด final weights หรือ fit final TNBM ใหม่ | ตัวเลือกการรัน |

    Seed เดียวไม่ได้มีความหมายเดียวกันทุกจุด: seed แบ่ง fold, seed เริ่ม weights และ seed สุ่ม output เป็นคนละหน้าที่. การทำซ้ำ sampling ต้องล็อกทั้ง seed, input batch, จำนวน draws และ weights
    ''')

    after={0:[glossary]}
    after[3]=[
    md(r'''
    ### 1.4 ภาพรวม: training flow กับ inference flow เป็นคนละเส้นทาง

    | Checkpoint ของข้อมูล | Train | Inference คนใหม่ | ผลที่ส่งต่อ |
    |---|---|---|---|
    | ตรวจ schema/units | ใช้ X_train | ใช้ X_new | valid seven-field inputs |
    | Fixed context evidence | ใช้ X_train | ใช้ X_new | 7 evidence vectors ต่อ record |
    | Fixed target codec | ใช้ observed Y_train | ไม่ทำเพราะไม่รู้ Y_new | target codes + mask เฉพาะฝั่ง train |
    | Likelihood optimization | update tensors | ไม่ทำ | learned $\theta$ |
    | Sequential sampling | ใช้ได้เพื่อ diagnostics | ใช้ frozen $\theta$ + evidence$X_new$ | 15 codes ต่อ joint draw |
    | Fixed inverse/projection | ใช้สูตรเดียวกัน | ใช้สูตรเดียวกัน | native trajectory draws |
    | Evaluation | แยก held-out truth | ต้องรอมี future truth จึง score ได้ | observed-only metrics |

    **ตัวเชื่อมสำคัญคือ baseline:** baseline เข้า TNBM ทาง evidence เพื่อ condition distribution และกลับมาใช้ inverse scale อีกครั้ง. จึงมีลูกศร baseline → evidence และ baseline → inverse โดยไม่ใช่การเรียน outcome regression เพิ่ม
    '''),
    code(r'''
    # Shared helpers for teaching-only figures; they never modify TNBM weights.
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    doc_render_queue=[]
    def doc_figure(fig,name):
        out=WORK/'figures'/name
        out.parent.mkdir(exist_ok=True)
        fig.savefig(out,dpi=155,bbox_inches='tight',facecolor='white')
        plt.close(fig)
        doc_render_queue.append((name,str(out)))
        try:
            from IPython.display import display,Image
            display(Image(filename=str(out)))
        except ImportError:
            pass

    doc_fig,doc_ax=plt.subplots(figsize=(14,8.3))
    doc_ax.set_axis_off()
    doc_ax.text(.02,.97,'TRAIN: future observations teach only the TNBM tensors',fontsize=15,weight='bold',color='#2158a8')
    doc_ax.text(.02,.45,'INFERENCE: baseline inputs + frozen tensors -> joint predictive trajectories',fontsize=15,weight='bold',color='#008c88')
    doc_boxes=[
        (.02,.76,.21,.13,'X_train (N, 7)','Fixed context evidence'),
        (.02,.56,.21,.13,'Y_train (N, 5, 3)','Fixed ratio bins + mask'),
        (.31,.66,.25,.15,'Conditional TNBM loss','Observed labels; sum missing'),
        (.68,.66,.26,.15,'Learned tensors theta','Only trained weights: 2,020'),
        (.02,.22,.20,.15,'X_new (B, 7)','Fixed context evidence'),
        (.28,.22,.23,.15,'Frozen TNBM + sampling','15 sequential codes / draw'),
        (.57,.22,.20,.15,'Fixed inverse','Reuse baseline + projection'),
        (.82,.22,.16,.15,'Native draws','(B, D, 5, 3)')]
    for xx,yy,ww,hh,title,subtitle in doc_boxes:
        doc_ax.add_patch(FancyBboxPatch((xx,yy),ww,hh,boxstyle='round,pad=.008',facecolor='#edf5fa',edgecolor='#7893aa'))
        doc_ax.text(xx+ww/2,yy+hh*.66,title,ha='center',fontsize=10,weight='bold')
        doc_ax.text(xx+ww/2,yy+hh*.28,subtitle,ha='center',fontsize=9)
    for aa,bb in [((.23,.82),(.31,.75)),((.23,.62),(.31,.69)),((.56,.73),(.68,.73)),
                  ((.22,.295),(.28,.295)),((.51,.295),(.57,.295)),((.77,.295),(.82,.295))]:
        doc_ax.annotate('',xy=bb,xytext=aa,arrowprops=dict(arrowstyle='->',lw=1.7,color='#20374c'))
    # Route the frozen-weight connection around the heading, leaving all labels readable.
    doc_ax.plot([.94,.995,.995,.40],[.735,.735,.405,.405],color='#20374c',lw=1.5,ls='--')
    doc_ax.annotate('',xy=(.40,.37),xytext=(.40,.405),arrowprops=dict(arrowstyle='->',lw=1.5,color='#20374c'))
    doc_ax.text(.5,.10,'No Y_new is needed for inference. Ground truth is used only later for observed-only scoring.',ha='center',fontsize=12)
    doc_figure(doc_fig,'doc_01_training_vs_inference.png')
    '''),
    code(r'''
    # One person-site record, tracked through all following examples.
    doc_index=int(wide.index[(wide.reference_case_no==8)&(wide.group=='rejuvenation')][0])
    doc_X=X.iloc[[doc_index]].copy()
    doc_Y=Y[[doc_index]].copy()
    doc_baseline=baseline(doc_X)[0]
    print('Record index:',doc_index,'Subject:',subject_id[doc_index])
    print(doc_X.to_string(index=False))
    doc_visit_table=pd.DataFrame(doc_Y[0],index=[1,2,3,5,8],columns=['R0_mm','R1_mm','R6_percent'])
    doc_visit_table.index.name='month'
    print('\nObserved future labels (not inference inputs):')
    print(doc_visit_table.to_string())
    print('\nShapes: doc_X',doc_X.shape,'doc_Y',doc_Y.shape,'baseline',doc_baseline.shape)
    ''')]

    after[5]=[
    md(r'''
    ### 2.3 ลงตัวเลขจริง: input evidence และ 22 tensors

    Case 8 มี evidence list ที่ shapes ตามลำดับ `(1,3),(1,2),(1,3),(1,5),(1,5),(1,5),(1,5)`. มิติแรกคือจำนวน records ไม่ใช่จำนวน draws. ตอนนี้ยังไม่มี output เดือนใด

    ตารางด้านล่างแสดง weights ที่คำนวณจาก baseline จริง ตามด้วย tensor shapes/entries ทุกตำแหน่ง. ตัวอย่างแรก `A[0]` มี shape `(1,3,2)`; เลือก `group=rejuvenation` แล้วใช้ slice shape `(1,2)`. Future site แรกมี tensor shape `(2,33,2)` จึงมี candidate slices สำหรับ code 0…32
    '''),
    code(r'''
    from trajectory_v4 import CONTEXT_ORDER,NUMERIC_EVIDENCE,METRICS,MONTHS,CATEGORIES
    doc_evidence=model.codec.evidence(doc_X)
    doc_e_rows=[]
    for name,weights in zip(CONTEXT_ORDER,doc_evidence):
        states=CATEGORIES[name] if name in CATEGORIES else NUMERIC_EVIDENCE[name][0]
        for state,weight in zip(states,weights[0]):
            doc_e_rows.append(dict(field=name,state_or_center=state,weight=float(weight)))
    print(pd.DataFrame(doc_e_rows).to_string(index=False,float_format=lambda v:f'{v:.8f}'))
    doc_labels=CONTEXT_ORDER+[f'{metric}_month{month}' for month in MONTHS for metric in METRICS]
    doc_shape_table=pd.DataFrame([dict(chain_site=l+1,variable=name,left_bond=shape[0],states=shape[1],right_bond=shape[2],entries=int(np.prod(shape)))
        for l,(name,shape) in enumerate(zip(doc_labels,model.mps.shapes))])
    print('\nTensor layout:')
    print(doc_shape_table.to_string(index=False))
    assert doc_shape_table.entries.sum()==len(model.mps.theta)==2020
    print('\nFirst actual tensor A[0]:',model.mps.unpack()[0])
    '''),
    code(r'''
    doc_fig,doc_axes=plt.subplots(1,2,figsize=(12,3.8))
    for doc_ax,field in zip(doc_axes,['age_baseline_years','R0_BL_mm']):
        j=CONTEXT_ORDER.index(field)
        centers=NUMERIC_EVIDENCE[field][0]
        doc_ax.bar(range(len(centers)),doc_evidence[j][0],color='#2158a8')
        doc_ax.set(xticks=range(len(centers)),xticklabels=centers,ylabel='Fixed evidence weight',xlabel='Declared numeric center',title=f'{field} = {doc_X[field].iloc[0]}')
        doc_ax.set_ylim(0,1)
    doc_fig.suptitle('One fixed numeric input -> five evidence weights (not learned parameters)',fontsize=12)
    doc_fig.tight_layout()
    doc_figure(doc_fig,'doc_02_fixed_input_evidence.png')
    ''')]

    after[7]=[
    md(r'''
    ### 3.4 ตรวจ encoding ทุกค่าของผู้ป่วยตัวอย่าง

    ตารางนี้มีทั้ง native truth, ratio, code และ midpoint round trip. ช่อง missing จะแสดง NaN / -1 และ **ไม่ถือ round-trip placeholder เป็น label**. ในโค้ด audit เดิมมี `maximum(codes,0)` เพื่อให้ decoder รับ complete codes ได้ขณะตรวจเฉพาะ observed cells; เมื่ออธิบายตาราง เราซ่อนค่าของ missing cells กลับเป็น NaN ชัดเจน
    '''),
    code(r'''
    doc_target_codes,doc_codec_audit=model.codec.encode(doc_X,doc_Y)
    doc_rebuilt=model.codec.decode(doc_X,np.maximum(doc_target_codes,0)[:,None],project=False)[0,0]
    doc_coding_rows=[]
    for t,month in enumerate(MONTHS):
        for k,metric in enumerate(METRICS):
            observed=bool(np.isfinite(doc_Y[0,t,k]))
            value=doc_Y[0,t,k]
            doc_coding_rows.append(dict(month=int(month),outcome=metric,observed=observed,truth_native=value,
                baseline=doc_baseline[k],offset=OFFSETS[k],ratio=value/(doc_baseline[k]+OFFSETS[k]) if observed else np.nan,
                code=int(doc_target_codes[0,t,k]),roundtrip_native=doc_rebuilt[t,k] if observed else np.nan))
    doc_coding_table=pd.DataFrame(doc_coding_rows)
    print(doc_coding_table.to_string(index=False,float_format=lambda v:f'{v:.6f}'))
    print('Codec audit:',doc_codec_audit)
    doc_target_evidence=model.codec.target_evidence(doc_target_codes)
    for target in [0,6]:
        print('Target',target,': code',doc_target_codes.reshape(1,15)[0,target],
              '; evidence shape',doc_target_evidence[target].shape,
              '; sum of evidence',doc_target_evidence[target][0].sum())
    assert doc_target_evidence[0][0].sum()==1
    assert np.all(doc_target_evidence[6]==1)
    ''')]

    after[9]=[
    md(r'''
    ### 4.5 ตัวอย่าง likelihood จริง และการเดิน forward environments

    แถวแรกด้านล่างใช้ target ที่ Case 8 สังเกตได้จริง. แถวที่สองซ่อน observed cell เพิ่มอีกหนึ่งค่า จึงกลายเป็น event ที่กว้างขึ้นและ probability ต้องไม่ลดลง. แถวสุดท้ายซ่อนทั้งหมด ได้ log p=0. ไม่ได้เปลี่ยน Y จริงหรือ fit TNBM ใหม่

    จากนั้นเดิน chain 22 sites สองรอบ: **denominator** ใช้ input evidence + free future, **numerator** ใช้ input evidence + observed/missing target evidence. ตารางเก็บ cumulative log scale ซึ่งสุดท้ายตรงกับ log Z; ผลต่างตรงกับ `model.log_prob()`
    '''),
    code(r'''
    doc_masks=[np.isfinite(doc_Y),np.isfinite(doc_Y).copy(),np.zeros_like(doc_Y,dtype=bool)]
    doc_masks[1][0,0,0]=False
    doc_lp_rows=[]
    for label,mask in zip(['Observed support','Hide one more observed cell','Hide all targets'],doc_masks):
        lp=float(model.log_prob(doc_X,doc_Y,target_mask=mask)[0])
        doc_lp_rows.append(dict(condition=label,observed_cells=int(mask.sum()),log_probability=lp,negative_log_probability=-lp,probability=float(np.exp(lp))))
    print(pd.DataFrame(doc_lp_rows).to_string(index=False,float_format=lambda v:f'{v:.8g}'))
    assert doc_lp_rows[1]['log_probability']>=doc_lp_rows[0]['log_probability']-1e-10
    assert abs(doc_lp_rows[2]['log_probability'])<1e-10
    from trajectory_v4 import transfer_left,normalize_density
    doc_free=doc_evidence+[np.ones((1,model.codec.n_states)) for _ in range(15)]
    doc_observed=doc_evidence+doc_target_evidence
    doc_forward_rows=[]
    doc_logz=[]
    for branch,evidence in [('denominator',doc_free),('numerator',doc_observed)]:
        F=np.ones((1,1,1));total=0.
        for l,(A,w) in enumerate(zip(model.mps.unpack(),evidence)):
            F,logscale=normalize_density(transfer_left(F,A,w))
            total+=float(logscale[0])
            doc_forward_rows.append(dict(branch=branch,chain_site=l+1,variable=doc_labels[l],
                physical_states=A.shape[1],forward_shape=str(F.shape[1:]),
                local_log_scale=float(logscale[0]),cumulative_log_Z=total))
        doc_logz.append(total)
    print('\nExact forward contraction trace:')
    print(pd.DataFrame(doc_forward_rows).to_string(index=False,float_format=lambda v:f'{v:.6f}'))
    print('\nlog p = log Z numerator - log Z denominator =',doc_logz[1]-doc_logz[0])
    assert np.isclose(doc_logz[1]-doc_logz[0],model.log_prob(doc_X,doc_Y)[0],atol=1e-10)
    ''')]

    after[13]=[
    md(r'''
    ### 6.3 เห็น train/test IDs จริงของ Case 8

    Cell นี้อ่าน manifest แทนการ fit ใหม่ แสดงว่า subject ของ Case 8 อยู่ test ใน fold ใดของ repeat 0 และไม่อยู่ training IDs. ทุก site ของคนนี้ใช้ held-out TNBM เดียวกันใน fold นั้น. แสดงแถวทำนายของ Case 8 rejuvenation จาก OOF CSV โดยแยก `observed` ชัดเจน
    '''),
    code(r'''
    doc_folds=json.loads((WORK/'results/fold_manifest.json').read_text())
    doc_subject=str(subject_id[doc_index])
    doc_fold=next(f for f in doc_folds if f['repeat']==0 and doc_subject in f['test_subjects'])
    assert doc_subject not in doc_fold['training_subjects']
    print('Subject:',doc_subject,'OOF repeat:',doc_fold['repeat'],'fold:',doc_fold['fold'])
    print('Train subjects:',len(doc_fold['training_subjects']),'Test subjects:',len(doc_fold['test_subjects']))
    print('Subject leakage:',doc_subject in doc_fold['training_subjects'])
    doc_oof=pd.read_csv(WORK/'results/oof_predictions_long.csv')
    doc_oof_case=doc_oof[(doc_oof.repeat==0)&(doc_oof.record_index==doc_index)]
    print(doc_oof_case[['month','metric','observed','truth','median','low90','high90']].to_string(index=False,float_format=lambda v:f'{v:.5f}'))
    ''')]

    after[15]=[
    md(r'''
    ### 7.6 Walkthrough ที่ล็อกให้เป็นหนึ่ง draw ตั้งแต่ต้นจนจบ

    Cell เดิมด้านบนแสดง sample batch 10 draws. ต่อไปล็อกอีกตัวอย่างเป็น **หนึ่ง draw, seed=9103** เพื่อให้ตารางและสมการ code 10 ตรงกันทุกขั้น. ทุก probability เป็นค่าจาก frozen TNBM จริง ไม่ใช่ตัวเลขสมมติ
    '''),
    code(r'''
    doc_codes_one,doc_logp_one,doc_trace_one=model.sample_codes(doc_X,n_draws=1,seed=9103,return_trace=True)
    doc_native_raw=model.codec.decode(doc_X,doc_codes_one,project=False)[0,0]
    doc_native_one=model.codec.decode(doc_X,doc_codes_one)[0,0]
    doc_sampling_rows=[]
    for j,step in enumerate(doc_trace_one):
        p=np.array(step['probabilities']);c=step['selected_code'];t,k=divmod(j,3)
        doc_sampling_rows.append(dict(order=j+1,month=int(MONTHS[t]),outcome=METRICS[k],
            uniform_U=step['uniform_draw'],CDF_before=float(p[:c].sum()),CDF_through=float(p[:c+1].sum()),
            code=c,p_selected=step['selected_probability'],
            ratio_midpoint=0. if c==0 else (c-.5)*model.config.ratio_upper/model.config.positive_bins,
            raw_native=doc_native_raw[t,k],output_native=doc_native_one[t,k]))
    doc_sampling_table=pd.DataFrame(doc_sampling_rows)
    print(doc_sampling_table.to_string(index=False,float_format=lambda v:f'{v:.8f}'))
    print('\nSample path log probability:',doc_logp_one[0,0])
    print('Sum log selected probabilities:',np.log(doc_sampling_table.p_selected).sum())
    print('One sampled trajectory (native units):')
    print(pd.DataFrame(doc_native_one,index=MONTHS,columns=['R0_mm','R1_mm','R6_percent']).to_string())
    assert np.isclose(doc_logp_one[0,0],np.log(doc_sampling_table.p_selected).sum(),atol=1e-10)
    assert np.isclose(doc_native_one[0,0],.21909375,atol=1e-10)
    '''),
    code(r'''
    doc_first=doc_trace_one[0]
    doc_p=np.array(doc_first['probabilities']);doc_cdf=np.cumsum(doc_p)
    doc_selected=doc_first['selected_code'];doc_U=doc_first['uniform_draw']
    doc_fig,doc_axes=plt.subplots(1,2,figsize=(12,4.2))
    doc_colors=['#d39724' if j==doc_selected else '#2158a8' for j in range(len(doc_p))]
    doc_axes[0].bar(range(len(doc_p)),doc_p,color=doc_colors)
    doc_axes[0].set(xlabel='R0 month-1 code',ylabel='Conditional probability',title='Learned p for first future site; orange = sampled code')
    doc_axes[1].step(range(len(doc_p)),doc_cdf,where='post',color='#2158a8')
    doc_axes[1].axhline(doc_U,color='#d39724',ls='--',label=f'U = {doc_U:.6f}')
    doc_axes[1].axvline(doc_selected,color='#008c88',ls=':',label=f'selected code {doc_selected}')
    doc_axes[1].scatter([doc_selected],[doc_cdf[doc_selected]],color='#008c88',zorder=4)
    doc_axes[1].set(xlabel='Code',ylabel='Cumulative probability',ylim=(0,1.03),title='Inverse-CDF sampling: locate the uniform draw')
    doc_axes[1].legend(fontsize=9)
    doc_fig.suptitle('Case 8 / rejuvenation / frozen full-data TNBM (descriptive walkthrough)',fontsize=12)
    doc_fig.tight_layout()
    doc_figure(doc_fig,'doc_03_probability_to_code.png')
    '''),
    md(r'''
    ### 7.7 สุ่ม 256 joint trajectories แล้วสรุปเป็นตารางทำนาย

    Cell นี้สร้าง prediction ใหม่จาก weights เดิมโดยรับ `doc_X` เท่านั้น. `axis=1` คือ draw axis; quantile .05/.50/.95 จึงยุบ 256 possibilities เป็น summary ต่อ month/outcome. ค่า truth ใส่ในตารางภายหลังเพื่ออธิบายเท่านั้น ไม่เคยส่งเข้า `impute()`

    ค่า R6 ของ prediction/interval bounds เป็น percent ส่วน error และ interval width เป็น percentage points. ตารางนี้ใช้ final-fit weights จึงยังเป็น descriptive walkthrough ไม่ใช่ test accuracy; OOF ของคนเดียวกันแสดงแยกไว้ในบท 6. แถบ 90% ในรูปเป็น **individual predictive interval** สำหรับ input นี้ ต่างจาก predictive mixture ระหว่างหลายคนในกราฟ overview เดิม
    '''),
    code(r'''
    doc_draws=model.impute(doc_X,n_draws=256,seed=123)
    doc_low,doc_median,doc_high=np.quantile(doc_draws,[.05,.5,.95],axis=1)
    doc_mean=doc_draws.mean(axis=1)
    doc_prediction_rows=[]
    for t,month in enumerate(MONTHS):
        for k,metric in enumerate(METRICS):
            doc_prediction_rows.append(dict(month=int(month),outcome=metric,unit='percent' if k==2 else 'mm',
                mean=doc_mean[0,t,k],median=doc_median[0,t,k],low90=doc_low[0,t,k],high90=doc_high[0,t,k],
                observed_truth=doc_Y[0,t,k],truth_available=bool(np.isfinite(doc_Y[0,t,k]))))
    print('Model input shape:',doc_X.shape,'Returned draws:',doc_draws.shape)
    print(pd.DataFrame(doc_prediction_rows).to_string(index=False,float_format=lambda v:f'{v:.6f}'))
    assert doc_draws.shape==(1,256,5,3)
    assert np.isfinite(doc_draws).all() and (doc_draws>=0).all()
    assert (doc_draws[...,1]<=doc_draws[...,0]).all()
    doc_fig,doc_axes=plt.subplots(1,3,figsize=(13,4.4))
    for k,doc_ax in enumerate(doc_axes):
        doc_ax.fill_between(MONTHS,doc_low[0,:,k],doc_high[0,:,k],alpha=.16,color='#2158a8',label='Predictive 90%')
        doc_ax.plot(MONTHS,doc_median[0,:,k],'o-',color='#2158a8',label='Median of 256 draws')
        doc_ax.plot(MONTHS,doc_native_one[:,k],'--',color='#8f5ec3',label='One joint sample')
        doc_ax.scatter(MONTHS,doc_Y[0,:,k],color='#008c88',marker='s',label='Observed values',zorder=4)
        for month,truth in zip(MONTHS,doc_Y[0,:,k]):
            if not np.isfinite(truth):doc_ax.axvspan(month-.12,month+.12,color='#9eabb8',alpha=.25)
        doc_ax.set(title=METRICS[k],xlabel='Month from baseline',ylabel='percent' if k==2 else 'mm',xticks=MONTHS)
    doc_axes[0].legend(fontsize=7)
    doc_fig.suptitle('Case 8: from baseline to predictive trajectories | final fit, not an OOF test score',fontsize=12)
    doc_fig.tight_layout()
    doc_figure(doc_fig,'doc_04_input_to_trajectory.png')
    ''')]

    after[17]=[
    md(r'''
    ### 8.6 ตัวอย่าง score ที่ใช้ held-out weights จริง

    โหลด checkpoint ของ fold ที่ Case 8 อยู่ test แล้วค่อย predict จาก 7 inputs. จากนั้นจึงนำ `doc_Y` และ `score_scale` ของ outer train มาคิด metric. เลือก seed/draw count ให้ตรงการทดลองเดิมได้ด้วย `700000 + 100*repeat + fold`

    การรันเฉพาะ Case 8 อาจได้ draws ต่างจากการรันทั้ง test batch เพราะ batched RNG order ต่างกัน ดังนั้น cell นี้อ่าน **OOF draws ที่บันทึกจาก test batch จริง** เพื่อ reproduce record scores โดยไม่สุ่มใหม่และไม่ fit ใหม่. NPZ ใช้ float32 จึงยอม tolerance ในเลขท้ายเมื่อเทียบ CSV ที่คำนวณก่อน save
    '''),
    code(r'''
    with np.load(WORK/'results/oof_TNBM_draws.npz',allow_pickle=False) as doc_archive:
        doc_heldout_draws=doc_archive['r0'][[doc_index]].astype(float)
    doc_losses=point_losses(doc_heldout_draws,doc_Y,np.asarray(doc_fold['score_scale']))
    doc_record_scores=pd.read_csv(WORK/'results/record_scores.csv')
    doc_saved=doc_record_scores[(doc_record_scores.repeat==0)&(doc_record_scores.record_index==doc_index)].iloc[0]
    doc_score_rows=[]
    for metric,value in doc_losses.items():
        doc_score_rows.append(dict(metric=metric,recomputed=float(value[0]),saved_record_score=float(doc_saved[metric]),
                                  absolute_difference=abs(float(value[0])-float(doc_saved[metric]))))
    print(pd.DataFrame(doc_score_rows).to_string(index=False,float_format=lambda v:f'{v:.9f}'))
    assert max(r['absolute_difference'] for r in doc_score_rows)<1e-5
    print('Observed cells:',int(np.isfinite(doc_Y).sum()),'Missing cells excluded:',int(np.isnan(doc_Y).sum()))
    print('These are ONE-record scores. They are not the 26-subject aggregate summary.')
    ''')]

    after[53]=[
    md(r'''
    ## 12. ตรวจความเข้าใจด้วยการเล่า flow ของ Case 8 ให้ครบ

    | ลำดับ | ทำอะไร | ได้อะไร / ตัวอย่างจริง |
    |---:|---|---|
    | 1 | รับ 7 baseline/demographic fields | ชาย อายุ20, Fitz III, rejuvenation, baseline [.359,.026,13.9] |
    | 2 | สร้าง context evidence แบบ fixed | เช่น age weights [.57035,.34593,.07719,.00634,.00019] |
    | 3 (train เท่านั้น) | scale future truth และแบ่ง bins | R0 เดือน1 .165 → ratio .447154 → code8; เดือน3/5เป็น missing -1 |
    | 4 (train เท่านั้น) | maximize conditional observed-code likelihood | ปรับ TNBM entries; marginalize missing; ได้ learned tensors |
    | 5 (predict) | contract evidence กับ frozen tensors | distribution ของ code แรก; ไม่ต้องใช้ future truth |
    | 6 | สุ่มจาก sequential conditional probabilities | U=.539822 → code10; update prefix แล้วสุ่มจนได้ 15 codes |
    | 7 | fixed inverse และ projection | code10 → ratio .59375 → R0เดือน1 .21909375 mm |
    | 8 | ทำซ้ำ D=256 | draws shape (1,256,5,3) |
    | 9 | สรุปตาม draw axis | mean, median, 5th/95th quantile shape (1,5,3) |
    | 10 (evaluate เท่านั้น) | เทียบกับ held-out observed truth | CRPS/Energy/Variogram/MAE/Coverage/Width โดยไม่ score missing |

    **คำถามทบทวนพร้อมคำตอบย่อ**

    1. ทำไม baseline ไปถึง inverse อีกครั้ง? — เพราะ codes แทน ratio เทียบ baseline; ต้องคูณกลับเพื่อคืน native units
    2. ทำไม missing ใช้ all-ones แทน code0? — all-ones คือรวมทุกค่าที่เป็นไปได้; code0 ยืนยันค่าศูนย์จริง
    3. ทำไมเลือก code ที่ p สูงสุดไม่เท่ากับ sampling? — argmax ให้ mode เดิมซ้ำ; sampling สะท้อน distribution
    4. ทำไมสุ่ม R0/R1/R6 แยกจาก marginals ไม่ได้? — จะละทิ้ง conditional dependence ที่เชื่อม targets ใน TNBM
    5. ทำไมมี 2020 parameters ทั้งที่ output แค่ 15 ค่า? — parameters เป็น entries ของ tensors ที่นิยาม distribution ไม่ใช่ค่าทำนาย 15 ค่าโดยตรง
    6. ทำไมสุ่ม 1000 trajectories ไม่ได้เพิ่ม N เป็น1000? — เป็น samples จาก frozen model เดิม ไม่ใช่ผู้ป่วยอิสระที่สังเกตจริงเพิ่ม
    7. ทำไม normalized score มี train SD ทั้งที่ไม่ train scaler? — SD ใช้แค่ scorer หลัง prediction ไม่เข้า predictor/inverse
    8. ขั้นใดเปลี่ยนได้เมื่อฝึก? — optimizer เปลี่ยน $\theta$ เท่านั้น; fixed constants ต้องแก้เป็น design/config choice และประเมินใหม่
    9. สิ่งที่ส่งออกเป็นเส้นเดียวหรือ distribution? — ส่ง joint draws ก่อน; เส้น median/mean เป็น summary ที่ผู้ใช้คำนวณภายหลัง
    10. ดู Case 8 final fit แล้วอ้าง test accuracy ได้ไหม? — ไม่ได้ เพราะอยู่ใน final train; ใช้ OOF draws สำหรับ held-out score

    ถ้าอธิบายตารางนี้ได้ครบ จะเห็นชัดว่า v4 เหลือ **TNBM เป็น learner เพียงส่วนเดียว** ขณะที่ encoding, evidence และ inverse เป็นเครื่องมือคงที่สำหรับเชื่อม clinical table กับ discrete probability model
    ''')]

    expanded=[]
    for index,cell in enumerate(cells):
        if index in replacements:
            replacement=md(replacements[index]);replacement['id']=cell.get('id',f'v4-original-{index:03d}')
            cell=replacement
        if index==2:
            cell['metadata']={**cell.get('metadata',{}),'jupyter':{'source_hidden':True},'tags':['hide-input','embedded-bundle']}
        expanded.append(cell)
        for extra in after.get(index,[]):
            extra['id']=f'v4-teaching-{len(expanded):03d}'
            expanded.append(extra)
    return expanded
