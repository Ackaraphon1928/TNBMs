"""English teaching expansion for the v4 notebook. Does not change the predictor.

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
    ## A guide from one input record to a predicted trajectory

    The guide traces **where each input goes, what each step computes, and how the result is used**. You can follow the workflow before reading the implementation line by line.

    The model takes **7 demographic and baseline fields** and predicts a distribution over **R0, R1, and R6 at months 1, 2, 3, 5, and 8**. Training learns only the TNBM tensors. Encoding, input evidence, inverse decoding, and the constraint use fixed formulas, so no decoder is learned.

    The running example is **Case 8 / rejuvenation**, a 20-year-old male with Fitzpatrick type III and baseline R0=0.359 mm, R1=0.026 mm, and R6=13.9 percent. The calculations use the original fitted weights and preserve the recorded ground truth.

    | What to know before reading the results | Details |
    |---|---|
    | Data | 26 independent synthetic mock subjects × 3 sites = 78 person-site records |
    | Observed and missing values | 1,107 observed target cells / 63 missing target cells |
    | Trainable parameters | 2,020 real MPS tensor entries at bond dimension 2 |
    | Notebook defaults | Load the fitted weights and cached CV results with `RUN_CV=False` and `RETRAIN_FINAL=False` |
    | Prediction | Reuse the fitted model for each subject with baseline inputs and demographics only |
    | Scope | Synthetic mock research with no clinical validation or evidence of quantum computational advantage |

    Start with the overview and variable tables. Follow Case 8 through sections 1, 2, 3, 4, and 7. Sections 5–6 cover correctness checks and the train/test split. Sections 8–10 explain evaluation and interpretation. Use the detailed MPS equations to trace the calculations.
    ''',
    1:r'''
    ## 1. Reading the data records and forecast horizons

    **One record represents one subject at one site or project.** Case 8 has one row each for rejuvenation, periorbital, and acne_scar. Age, sex, and Fitzpatrick type describe the same subject, while baseline measurements and outcomes can differ by site.

    ### 1.1 Time axis measured from baseline

    | CSV label | Months from baseline | Protocol event | Role in the model |
    |---|---:|---|---|
    | `BL` | 0 | Baseline / first session | Baseline input |
    | `S2` | 1 | Second session | Target horizon 1 |
    | `S3` | 2 | Third session / completion of treatment | Target horizon 2 |
    | `FU1` | 3 | 1 month after treatment completion | Target horizon 3 |
    | `FU3` | 5 | 3 months after treatment completion | Target horizon 4 |
    | `FU6` | 8 | 6 months after treatment completion | Target horizon 5 |

    The forecast months `[1,2,3,5,8]` are **measured from baseline**, including the treatment visits listed above. The data contain no targets at months 4, 6, or 7, and the model was trained only at the given horizons, without continuous-time interpolation.

    ### 1.2 The 7 fields available at baseline

    | Python column | Variable | Units or accepted values | Case 8 example | Use |
    |---|---|---|---|---|
    | `age_baseline_years` | Baseline age | Years | 20 | Fixed numeric evidence |
    | `sex` | Sex | M / F | M | Hard categorical evidence |
    | `Fitzpatrick` | skin-type category | III / IV / V | III | hard categorical evidence |
    | `group` | site/project | rejuvenation / periorbital / acne_scar | rejuvenation | hard categorical evidence |
    | `R0_BL_mm` | $b_{i0}$ | mm | 0.359 | Numeric evidence and inverse scale for R0 |
    | `R1_BL_mm` | $b_{i1}$ | mm | 0.026 | Numeric evidence and inverse scale for R1 |
    | `R6_BL_pct` | $b_{i2}$ | percent | 13.9 | Numeric evidence and inverse scale for R6 |

    R0, R1, and R6 are the outcome names in the mock data contract. The proportion 0.139 is stored as **R6=13.9** to represent 13.9%. An error of 1 R6 unit is 1 percentage point (pp). The mock contract allows values above 100, so the decoder applies no cap at 100.

    ### 1.3 The three outputs of `table_arrays()`

    | Output | Type and shape | Meaning | Use |
    |---|---|---|---|
    | `X` | DataFrame `(78,7)` | Baseline and demographic inputs | Training and inference |
    | `Y` | Array `(78,5,3)` | Future labels, with NaN for missing follow-up | Training and evaluation only |
    | `subject_id` | Array `(78,)` | Links records for the same subject | Splitting and auditing only |

    `Y[i,t,k]` indexes record `i`, target month index `t`, and outcome index `k`. Month indices 0, 1, 2, 3, and 4 correspond to months 1, 2, 3, 5, and 8. Outcome indices 0, 1, and 2 correspond to R0, R1, and R6.

    The training and scoring code uses `Y`. To predict for a new subject, call `model.impute(X_new, ...)` with `X_new` alone.

    The next cell unpacks the embedded source, mock data, weights, and cached results into `Rejurun_v4_notebook_run`. `WORK` is the path to that folder. `PAYLOAD` is the file bundle and is used only for setup. The bootstrap cell is collapsed to keep the walkthrough easy to follow.
    ''',
    4:r'''
    ## 2. Converting input fields into TNBM evidence

    After validating that `X` contains all 7 fields, apply the fixed formula to convert each field into an evidence vector. This produces a list of 7 evidence arrays before any fitting or outcome prediction.

    ### 2.1 Evidence vectors

    $e_j(s;x)$ is the weight that input field $j$ assigns to categorical state $s$ at its context site. These weights specify the inputs on which to condition the TNBM.

    - **Hard evidence** specifies a known category. `group=rejuvenation` gives `[1,0,0]` in the order `[rejuvenation,periorbital,acne_scar]`, and `sex=M` gives `[1,0]` in the order `[M,F]`.
    - **Soft numeric evidence** represents a number such as age 20 or R0=0.359 as weights over 5 fixed centers. Nearby values receive similar representations without abrupt category boundaries.

    | Numeric input $x_j$ | Fixed centers $\mu_{ja}$ | Fixed width $h_j$ |
    |---|---|---:|
    | Age | 20,30,40,50,60 years | 10 years |
    | baseline R0 | 0,.25,.50,.75,1.00 mm | .15 mm |
    | baseline R1 | 0,.125,.250,.375,.500 mm | .08 mm |
    | baseline R6 | 0,40,80,120,160 percent | 25 pp |

    Let $a$ index the centers and $w_{ja}$ denote the weights before normalization.

    $$
    \ell_{ja}=-\frac12\left(\frac{x_j-\mu_{ja}}{h_j}\right)^2,\qquad
    w_{ja}=\exp\{\max(\ell_{ja}-\max_a\ell_{ja},-28)\},\qquad
    e_j(a;x)=\frac{w_{ja}}{\sum_b w_{jb}}.
    $$

    Subtracting the maximum with `logw -= logw.max(...)` improves numerical stability. The floor of -28 keeps very small weights from vanishing. Both steps are fixed computations.

    **Age 20 example.** The evidence is approximately `[0.570350,0.345935,0.077188,0.006336,0.000191]`. The largest weight is at center 20, with smaller weights at nearby centers. These are features for the known age of 20. For instance, the 34.6% weight at center 30 belongs to the encoding and carries no uncertainty about the subject's age.

    The centers and widths are fixed independently of the outcomes. This step uses no donor outcomes, `fit()`, regression coefficients, or learned feature scales.

    ### 2.2 The tensor weights

    The TNBM uses a **matrix product state (MPS)**, a chain of tensors. In this section, an MPS site is a position in that chain. The data column `group` identifies the clinical site or project.

    | Term | Meaning in v4 |
    |---|---|
    | Physical state | A category available at one position in the chain |
    | Physical dimension $q_\ell$ | Number of categories at chain site $\ell$ |
    | Bond index $\alpha_\ell$ | Internal index connecting two neighboring tensors, independent of patient IDs and outcomes |
    | Bond dimension $\chi$ | Size of the internal index. A value of 2 limits the capacity and dependence the chain can represent. |
    | Tensor $A^{[\ell]}$ | Array of shape $(\chi_{\ell-1},q_\ell,\chi_\ell)$ whose entries are trained |
    | $\theta$ | Vector containing the flattened tensor entries from every site |

    The chain starts with **7 context sites** in the order group, sex, Fitzpatrick, age, and baseline R0, R1, and R6. The **15 future sites** follow, ordered first by month and then by outcome.

    $$
    (R0_1,R1_1,R6_1;\ R0_2,R1_2,R6_2;\ R0_3,R1_3,R6_3;\
     R0_5,R1_5,R6_5;\ R0_8,R1_8,R6_8).
    $$

    Thus $L=22$, $q_{1:7}=(3,2,3,5,5,5,5)$, and $q_{8:22}=33$. The boundary bond dimensions are 1 and the internal bond dimension is 2. The number of optimized tensor entries is $\sum_{\ell=1}^{22}\chi_{\ell-1}q_\ell\chi_\ell=2020$. This count includes gauge redundancy, so it can exceed the number of independent degrees of freedom.

    Choosing a state $s_\ell$ at each site selects a matrix slice $A^{[\ell]}(s_\ell)$. Multiplying these matrices along the chain gives a scalar amplitude.

    $$
    \psi_\theta(\mathbf h,\mathbf c)
    =A^{[1]}(h_1)\cdots A^{[7]}(h_7)
     A^{[8]}(c_1)\cdots A^{[22]}(c_{15}).
    $$

    $\mathbf h$ contains the context-state indices and $\mathbf c$ contains the 15 future codes. The amplitude may be negative, while the Born mass $|\psi|^2$ is always nonnegative. v4 uses real tensors and classical CPU contractions without EVS or quantum hardware. Each outcome site has 33 states, beyond the two states of a single qubit.
    ''',
    6:r'''
    ## 3. Training targets and the fixed codec

    The codec takes the baseline $b_{ik}$, observed future value $y_{itk}$, and observation mask $M_{itk}$. It scales the observations relative to baseline and bins them, producing a code array `C.shape=(N,5,3)` and audit counts. The codec itself learns no probabilities.

    ### 3.1 Baseline-relative ratios

    Subjects with different baselines may have predictions on different scales. v4 expresses each outcome relative to the baseline for its record.

    $$
    r_{itk}=\frac{y_{itk}}{b_{ik}+u_k},\qquad
    (u_0,u_1,u_2)=(0.01\ {\rm mm},0.01\ {\rm mm},1\ {\rm pp}).
    $$

    $u_k$ is a **fixed offset** in the same unit as the outcome. It keeps the denominator nonzero when the baseline is small or zero. The offset is deterministic and uses no uniform draw or learned noise. The ratio $r$ is unitless, while the native value $y$ and baseline $b$ carry units.

    The fixed scaling needs no learned decoder, and inversion requires only multiplication. The model still needs to learn the ratio distribution from data. Small baselines can make the ratio sensitive to error, and the fixed range may fail to cover new data.

    ### 3.2 Bin boundaries and code meanings

    Use $K=32$ positive bins with an upper ratio bound of $\rho_{\max}=2$ and a width of $\Delta r=\rho_{\max}/K=0.0625$.

    $$
    C_{itk}=\begin{cases}
    -1,&M_{itk}=0\\
    0,&M_{itk}=1,\ y_{itk}=0\\
    1+\operatorname{clip}\left(\left\lfloor r_{itk}/\Delta r\right\rfloor,0,K-1\right),
     &M_{itk}=1,\ y_{itk}>0 .
    \end{cases}
    $$

    | Code | Meaning | Role among the 33 physical states |
    |---:|---|---|
    | -1 | Target is unobserved | Missing-value sentinel outside the state space. Use all-ones evidence. |
    | 0 | Observed value is exactly zero | Zero atom |
    | 1–32 | Positive ratio within the corresponding bin | Positive-bin state |

    The `floor` operation includes lower bin boundaries and excludes upper boundaries, with $\rho_{\max}=2$ included in bin 32. Code 1 covers $0<r<0.0625$ and $r=0$ has its own atom at code 0. The implementation clips ratios above 2 to the last bin and records them in `overflow_cells`. Check that audit before using the codec on new data. The current dataset has zero overflow cells.

    ### 3.3 Observed R0 for Case 8 at month 1

    $$
    b=0.359,\quad y=0.165,\quad b+u=0.369,\quad
    r=0.165/0.369=0.447154,\quad
    C=1+\lfloor0.447154/0.0625\rfloor=8.
    $$

    Code 8 represents the ratio bin $[0.4375,0.5)$. Its midpoint gives $\hat r=0.46875$ and $\hat y=0.46875(0.369)=0.17296875$ mm. Quantization discards the original position within the bin, which accounts for the difference from 0.165 mm.

    **This example encodes an observed label for training.** At prediction time, the value 0.165 is unavailable. The model samples a code from its learned probabilities and may draw a different code.

    Case 8 has missing ground truth at months 3 and 5, so each month has codes `[-1,-1,-1]`. Using `[0,0,0]` would incorrectly record all three outcomes as observed zeros.
    ''',
    8:r'''
    ## 4. TNBM training with likelihood, missing data, and tensor contractions

    Training takes fixed input evidence and evidence for observed codes. It computes the conditional negative log likelihood and its gradient to fit tensors $\theta$ that assign higher conditional probability to the observed codes.

    ### 4.1 Amplitude, unnormalized mass, and probability

    $|\psi_\theta(\mathbf h,\mathbf c)|^2$ is nonnegative mass. To turn the masses into probabilities that sum to 1, first define the evidence mass.

    $$
    Z_\theta(e)=\sum_{\mathbf h,\mathbf c}
     |\psi_\theta(\mathbf h,\mathbf c)|^2
     \prod_{\ell=1}^{L}e_\ell(s_\ell),
     \qquad \mathbf s=(\mathbf h,\mathbf c).
    $$

    $Z_\theta(e)$ is a positive scalar for a set of evidence vectors. Setting $e_\ell=1$ at every state and site gives the normalization mass of the joint Born model. With soft numeric evidence, the formula **sums squared amplitudes weighted by the context**. Squaring a weighted sum of amplitudes would give a different quantity.

    For input $x_i$, the predictive distribution is

    $$
    p_\theta(\mathbf c\mid x_i)=
    \frac{\sum_{\mathbf h}|\psi_\theta(\mathbf h,\mathbf c)|^2
                     \prod_{j=1}^{7}e_j(h_j;x_i)}
         {\sum_{\mathbf h,\mathbf c'}|\psi_\theta(\mathbf h,\mathbf c')|^2
                     \prod_{j=1}^{7}e_j(h_j;x_i)} .
    $$

    This conditions predictions on the fixed evidence representation of the inputs. Age, sex, and site are given, and the TNBM is the sole outcome model.

    ### 4.2 Marginalizing missing target codes

    At future code position $a$, the target evidence is

    $$
    e^Y_{ia}(s)=\begin{cases}
    \mathbf 1[s=C_{ia}],&\text{if the code is observed}\\
    1,&\text{if the target is missing}.
    \end{cases}
    $$

    Observed code 8 gives a one-hot vector with a single 1 at state 8. An observed zero puts the 1 at state 0. A missing target gives `[1,1,...,1]` across all 33 states. All-ones evidence **sums over the possible categories** and allows their conditional probabilities to differ.

    Let $\mathcal O_i$ be the set of observed targets. The likelihood of the observed codes is

    $$
    P_i=p_\theta(C_{i,\mathcal O_i}\mid x_i)
    =\sum_{\mathbf c_{\mathrm{mis}}}
       p_\theta(C_{i,\mathcal O_i},\mathbf c_{\mathrm{mis}}\mid x_i)
    =\frac{Z_\theta(e(x_i),e^Y_i)}
           {Z_\theta(e(x_i),\mathbf1_{\mathrm{future}})} .
    $$

    Case 8 is missing 6 cells at months 3 and 5. The contraction sums over all $33^6$ possibilities for those cells without imputing ground truth. If all targets are missing, the numerator equals the denominator, so $P_i=1$ and $-\log P_i=0$. That record supplies no outcome information for training.

    Marginalization uses the observed data without filling in missing ground truth or adding subjects. The model does not fit attendance or the missingness mechanism, so bias can persist if data are missing not at random (MNAR).

    ### 4.3 Loss and optimization

    $$
    \mathcal L(\theta)
    =-\frac1{N_{\mathrm{rec}}}\sum_i\log P_i
    =\frac1{N_{\mathrm{rec}}}\sum_i
     \left[\log Z_\theta(e(x_i),\mathbf1)
           -\log Z_\theta(e(x_i),e^Y_i)\right] .
    $$

    | Symbol or code | Definition | Interpretation |
    |---|---|---|
    | `joint` | Log evidence mass with the known targets clamped | Unnormalized log mass |
    | `context` | Log evidence mass conditioned on the input and summed over all future codes | The log normalizer for the conditional distribution |
    | `context - joint` | Negative log likelihood per record | The log probability is `joint - context` |
    | `gjoint`, `gcontext` | Gradients of the mean log evidence masses with respect to $\theta$ | Derivatives with respect to the TNBM weights |
    | Loss gradient | `gcontext - gjoint` with shape `(2020,)` | Sensitivity of the loss to the tensor entries, measured separately from any R0/R1/R6 prediction |

    The NLL uses natural logarithms, so its unit is nats per record. L-BFGS-B uses the loss, analytic gradient, line search, and approximate curvature to update the tensors. It does not sample patients for these updates or fit a decoder. The budget of 300 counts optimizer iterations. Subject counts and predictive draw counts are separate.

    The training objective averages the **joint NLL of the observed codes per record**. CRPS is an evaluation score, and the training objective uses no further division by the number of observed cells. Records with more observed targets have a larger joint event to explain. Each subject has 3 site records and contributes 3 terms to the objective.

    The original final fit reduced training NLL from 58.2841 to 25.3240 and reached the iteration budget. Falling training loss alone establishes neither generalization nor convergence. **This walkthrough uses the original weights and reported scores.**

    ### 4.4 Double-layer tensor contractions

    Let $F_{\ell}$ be the forward environment matrix after site $\ell$, with shape $(\chi_\ell,\chi_\ell)$ and initial value $F_0=[1]$. For real tensors, the update is

    $$
    \widetilde F_\ell[a,b]
    =\sum_{\alpha,\beta,s}
     F_{\ell-1}[\alpha,\beta]\,
     A^{[\ell]}_{\alpha,s,a}
     A^{[\ell]}_{\beta,s,b}\,e_\ell(s).
    $$

    The two copies of $A$ account for the squared amplitude in the Born mass. The indices $\alpha,\beta$ are the left bonds of the two layers, and $(a,b)$ are their right bonds. The contraction sums over physical state $s$ using the evidence weights. $F_\ell$ is an intermediate matrix computed from the tensors and evidence.

    Normalize each step with $t_\ell=\operatorname{tr}(\widetilde F_\ell)>0$ and $F_\ell=\widetilde F_\ell/t_\ell$, and store $\log t_\ell$. The bond dimension of 1 at the right boundary gives

    $$
    \log Z_\theta(e)=\sum_{\ell=1}^{L}\log t_\ell .
    $$

    This avoids underflow from multiplying small numbers. In the source, `left` and `right` are contraction environments and add no parameters. R0, R1, and R6 are separate clinical outcome labels. The contraction computes the exact normalization instead of estimating it with sampled states, subject to floating-point precision.
    ''',
    10:r'''
    ## 5. Implementation checks before interpreting model performance

    These checks establish whether the implementation computes the intended quantities. Held-out evaluation addresses accuracy on new subjects.

    | Check | Procedure | What passing shows |
    |---|---|---|
    | Exact enumeration on a small chain | Enumerate all state combinations and compare with the contraction | Correct normalization and evidence handling on a system that can be checked directly |
    | Finite-difference gradient | Perturb a tensor entry and compare with the analytic gradient | The sensitivity given to the optimizer is correct within tolerance |
    | Joint sampler frequency | Compare many samples with the exact joint distribution of a small system | The sampler preserves the joint distribution |
    | Path log probability | Sum the sequential log probabilities and compare with the exact joint log probability | The conditional probabilities compose correctly |
    | Missing marginalization | Set evidence to 1 for every code and verify log p=0 when no targets are observed | The model marginalizes missing targets and preserves the distinction from observed zeros |
    | Invariance to future fields and IDs | Add excluded fields and check that predictions stay the same | Inference uses the 7 permitted inputs |
    | Codec half-bin bound | Check round-trip error before projection | Quantization follows the specified bin boundaries |
    | Save/load equivalence | Load the checkpoint and reuse the same seed | The checkpoint retains all inference weights and the decoder requires no fitted parameters |

    Some checks fit a **small test TNBM for only 3 iterations** to test the interface and checkpoint. The published weights and OOF scores come from the original run. Passing the checks does not establish that the data are sufficient or that the clinical predictions are ready to use.
    ''',
    12:r'''
    ## 6. Training, out-of-fold prediction, and the final fit

    ### 6.1 Out-of-fold evaluation with whole-subject splits

    Placing Case 8's rejuvenation record in training and its periorbital record in testing would put the same subject on both sides. The evaluation therefore splits **subject IDs first** and keeps each subject's 3 sites in the same fold.

    | Outer-fold step | Input | Operation or result |
    |---|---|---|
    | Split | 26 subject IDs | 17 or 18 training subjects and 9 or 8 test subjects, respectively |
    | Train TNBM | `X_train` and `Y_train` masked to observed values | Fit the tensors on training data only |
    | Predict | `X_test` alone | Draws of shape `(N_test,256,5,3)` |
    | Score | Draws, `Y_test`, and the training-only score scale | Use observed ground truth after prediction |
    | Aggregate | Site and repeat scores | Average within subjects, then across subjects |

    There are 3 folds × 3 partitions with split seeds 11, 29, and 47, for **9 fits of the same TNBM**. Each subject is held out once per repeat. The repeats reuse the 26 subjects and do not create 78 independent subjects.

    ### 6.2 Final fit and worked example

    `results/final_TNBM.npz` contains the model fit to all 26 subjects for reuse and illustration. Case 8 is in those training data, so the detailed example in section 7 serves as a **descriptive inference walkthrough**. Its generalization performance must be assessed with held-out weights.

    Reported scores use OOF weights fitted without the evaluated subject. The notebook presents OOF results for Case 8 separately from the final-fit example. Inference for a new subject follows the same steps with inputs that meet the contract and requires no future ground truth.

    `RUN_CV=False` loads the results of the 9 embedded fits. Set it to `True` to fit and evaluate again. Use inner subject validation to select changes to bond dimension, bins, evidence, or steps. Previously viewed outer scores are reserved for evaluation.
    ''',
    14:r'''
    ## 7. From baseline to learned probabilities and trajectories

    Given the 7 fields in `X_new` and frozen TNBM tensors, condition on the inputs, sample 15 future codes sequentially, and decode them. The joint predictive draws have shape `(B,D,5,3)`, where $B$ is the number of person-site inputs and $D$ is the number of draws per input.

    ### 7.1 Baseline-only forecasting

    `model.impute(X_new,n_draws=256,seed=123)` calls `predict_draws()`, which calls `sample_codes()` and then `FixedCodec.decode()`. The retained interface name `impute` refers to baseline-only forecasting here. This path uses no `Y`, attendance data, future mask, or observed future visits for the new subject.

    ### 7.2 Computing the next code's distribution from the frozen tensors

    Contracting the 7 context evidence vectors produces the forward environment $F_7(x)$. The backward environment $B_{\ell+1}$ sums over future sites that have yet to be sampled by setting their evidence to 1. For candidate code $s$ at site $\ell$, the mass and probability are

    $$
    q_\ell(s)=\sum_{\alpha,\beta,a,b}
     F_{\ell-1}[\alpha,\beta]\,
     A^{[\ell]}_{\alpha,s,a}
     A^{[\ell]}_{\beta,s,b}B_{\ell+1}[a,b],
     \qquad
     p_\ell(s)=\frac{q_\ell(s)}{\sum_vq_\ell(v)} .
    $$

    $q_\ell(s)$ is the unnormalized mass for a candidate code. The entries $p_\ell(s)$ form a 33-element probability vector that sums to 1. Here $B_{\ell+1}$ is the backward matrix, called `right` in the code. In the output shape, $B$ counts inputs. The calculation uses the fitted tensors and sampled prefix, with no additional outcome parameters.

    Draw $U_\ell\sim\operatorname{Uniform}(0,1)$ and choose the code whose CDF interval contains that value. Update the forward environment with **the actual selected code** before computing the probabilities for the next site.

    $$
    p_\theta(c_1,\ldots,c_{15}\mid x)
    =\prod_{a=1}^{15}p_\theta(c_a\mid x,c_1,\ldots,c_{a-1}).
    $$

    This preserves joint and temporal dependence. Choosing R0 at month 1 may change the conditional distributions for R1 and R6 at month 1 and for later months. Sampling each one-site marginal independently would generally produce a different joint distribution.

    ### 7.3 Numerical example of one sampled trajectory

    For Case 8, use `n_draws=1, seed=9103`. The first target is R0 at month 1.

    - uniform draw $U=0.53982223$
    - The CDF is approximately 0.49453627 through code 9 and 0.59566923 through code 10.
    - Since $0.49453627<U\le0.59566923$, the draw selects **code 10**, which has conditional probability 0.10113295.
    - Inverse-CDF sampling uses the random draw and the full distribution. The mode or argmax answers the separate question of which code has the highest probability.

    After selecting code 10, use prefix `[10]` for R1 at month 1 and continue until all 15 codes are sampled. The earlier example with 10 draws and the exported trace from 20,000 draws may use different prefixes after the first site even with the same seed. The implementation batches random numbers site by site, so fix **the seed, draw count, and input batch** to reproduce the example.

    ### 7.4 Fixed inverse from code to native units

    $$
    \widehat r(c)=\begin{cases}
    0,&c=0\\
    (c-0.5)\Delta r,&c=1,\ldots,32
    \end{cases},
    \qquad
    \widehat y_{itk}=\widehat r(C_{itk})(b_{ik}+u_k).
    $$

    For the sampled code 10 at month 1 for R0, the decoded ratio and value are

    $$
    \widehat r=9.5(0.0625)=0.59375,\qquad
    \widehat y=0.59375(0.359+0.01)=0.21909375\ {\rm mm}.
    $$

    The value 0.21909 is **one sampled possibility**. The predictive median summarizes multiple draws, and an individual draw can differ from the observed value 0.165. Assess accuracy with distributions from many draws on held-out subjects.

    Finally, enforce $R1\leftarrow\min(R1,R0)$ for every draw and month to satisfy the mock-domain constraint. If raw R0=0.040 and raw R1=0.055, the projected R1 is 0.040 mm. This rule adds no learned parameters. It changes the native output distribution, so raw code probabilities and projected outcome probabilities describe different quantities.

    ### 7.5 Summarizing predictive draws

    | Output | Shape for one input with D=256 | Meaning |
    |---|---|---|
    | Sampled codes | `(1,256,5,3)` | Joint categorical samples before decoding |
    | `draws` | `(1,256,5,3)` | Joint trajectories in native units after decoding and projection |
    | Median / mean | `(1,5,3)` | Point summaries computed separately for each coordinate |
    | low90 / high90 | `(1,5,3)` | empirical 5th / 95th percentiles |

    Each draw index holds one trajectory with all 15 values. Combining R0 from draw 1 and R1 from draw 20 breaks that original joint draw. The coordinate-wise median is a summary and may differ from every sampled trajectory.

    A 90% predictive interval describes the spread learned in this setup. It does not estimate a confidence interval for the clinical mean or integrate full Bayesian parameter uncertainty. Increasing $D$ gives a finer approximation to the frozen model's distribution. The training sample size and model capacity stay fixed.
    ''',
    16:r'''
    ## 8. Evaluating predictions with the existing metrics

    Scoring uses projected predictive draws, observed held-out truth, and the normalization from the training fold. The observation mask restricts the scores to available ground truth. Aggregation produces record, site, and subject summaries without fitting any additional predictor.

    Let $s_{tk}$ denote the observed outer-training SD for outcome $k$ at month $t$, with floors `[0.005 mm,0.005 mm,1 pp]`. Normalized metrics use $\widetilde y=y/s_{tk}$ and $\widetilde x_d=\wide\hat y_d/s_{tk}$. The SD is **a scoring statistic**. Neither `sample_codes()` nor `decode()` uses it, and no predictor scaler is learned.

    ### 8.1 CRPS for individual outcome distributions

    $$
    \operatorname{CRPS}
    =\frac1D\sum_d|\widetilde x_d-\widetilde y|
     -\frac1{2D^2}\sum_{d,d'}|\widetilde x_d-\widetilde x_{d'}| .
    $$

    The first term measures the distance from the draws to the truth. The second adjusts for the spread among predictive samples. Lower CRPS is better, but narrowing or widening the samples alone does not guarantee a better score. The formula retains the empirical V-statistic denominator $D^2$ from v3.

    ### 8.2 Energy score for R0, R1, and R6 jointly within a visit

    Replace the absolute distance in CRPS with the Euclidean norm of the vector of 3 outcomes, then divide by $\sqrt3$. Use only visits with all 3 true values, so the score tests the multivariate predictive distribution. `TrajectoryEnergy` adds a diagnostic across all observed coordinates of the trajectory and divides by the square root of the number used.

    ### 8.3 Variogram score for differences between months

    For a pair of months $t<u$ for the same outcome, compare

    $$
    \left[
     \frac1D\sum_d|\widetilde x_{dtk}-\widetilde x_{duk}|^{0.5}
     -|\widetilde y_{tk}-\widetilde y_{uk}|^{0.5}
    \right]^2 .
    $$

    Average over pairs with observations at both months. Each outcome can contribute up to 10 month pairs. The Variogram score can remain high despite good marginal predictions if the TNBM captures temporal dependence poorly.

    ### 8.4 MAE and uncertainty metrics

    | Metric | Calculation | Interpretation |
    |---|---|---|
    | Normalized MAE | Absolute difference between the median normalized draw and normalized truth | Point forecast error. Lower is better. |
    | Coverage90 | Whether the truth falls between the .05 and .95 quantiles | Nominal target .90. Interpret with Width90 and CRPS. |
    | Width90 | (high90−low90)/$s_{tk}$ | Predictive interval width. Smaller widths do not necessarily improve forecasts. |
    | Native MAE / RMSE / CRPS | Compute each outcome in its native units | R0 and R1 in mm, R6 in pp |

    `M=isfinite(Y)` identifies ground truth for scoring. Missing values contribute to neither the numerator nor the denominator, while observed zeros are scored. A plotted forecast through a missing month has no accuracy score at that month.

    ### 8.5 Subject-balanced aggregation

    Compute each record's metric on its observed support. Average sites within each subject and repeat, then repeats within each subject, then across the 26 independent subjects. A record with some missing follow-up can still be scored on observed values. The results report the amount of observed support separately.

    The original held-out OOF results are CRPS=0.250520, Energy=0.308355, Variogram=0.057927, MAE=0.347489, Coverage90=0.853324, and Width90=1.325524. The final-fit walkthrough illustrates the calculations separately. The CV fits share data, so bootstrap intervals are descriptive summaries clustered by subject and do not support independent confirmatory inference.
    ''',
    18:r'''
    ## 9. Reading each figure in the context of the workflow

    These figures come from the original experiment. The preceding cell calls `build_analysis()` to recreate the diagnostics from cached OOF draws and the frozen final TNBM, with no additional model family or fitted outcome decoder.

    | Figure | Workflow step | What it addresses | Beyond its scope |
    |---|---|---|---|
    | Attendance | Data and observation mask | Where ground truth is available | Whether missingness is MCAR, MAR, or MNAR |
    | Training loss | Tensor optimization | Whether training likelihood improves | Whether generalization improves |
    | Probability vs. frequency | Sampler | Whether sampling follows the learned probabilities | Whether the learned probabilities are accurate for new subjects |
    | Quantization | Fixed codec | How much detail the representation loses | Overall predictive accuracy |
    | OOF curves/errors | full forecast | held-out prediction bias/error | clinical efficacy |
    | Calibration and width | Predictive distribution | Whether intervals are too narrow, too wide, or poorly centered | Full Bayesian uncertainty |
    | Correlation and Variogram | Joint dependence | Whether the model preserves relationships between targets | Quantum computational advantage |
    | Demographics | Conditional performance | Which subgroups remain more difficult to predict | Causal clinical demographic effects |

    **OOF figures** use subjects held out of the training fold. **Final-fit probability figures** use the weights fit to the full dataset to illustrate the implementation. Read the caption before using a figure in a report.
    ''',
    50:r'''
    ## 10. Findings and development priorities

    If model performance falls short, use the diagnostics to identify the responsible step before increasing draw counts or changing model capacity.

    | Potential issue | Evidence to review | TNBM development option to test |
    |---|---|---|
    | Coarse fixed representation | Quantization and overflow audits | Adjust the bins or fixed target scaling while accounting for dimension and sparsity |
    | Insufficient input conditioning | Subgroup curves and site-specific calibration | Test fixed evidence settings or the order of context and output sites |
    | Limited tensor capacity | Dependence errors and train/validation behavior | Test bond dimension while monitoring overfitting |
    | Incomplete optimization | Final NLL, gradient, and optimizer status | Test iterations, initialization, or regularization through inner validation |
    | Sampler error | Exact tests on a small system and frequency audits against learned probabilities | Check contractions, prefix updates, and normalization |
    | Monte Carlo variability | Sensitivity to draw count with fixed weights | Increase $D$ while reusing the same weights |

    Report these findings and limitations.

    - Coverage90 is 85.3%, below the 90% target. Investigate periorbital, where coverage is 76.8%.
    - The iteration budget was reached by 7/9 outer fits and by the final full-data fit. Convergence remains unconfirmed.
    - The mean off-diagonal correlation gap is about 0.187. Sampler correctness shows that draws follow the fitted distribution. The quality of that distribution requires separate evaluation.
    - R1 projection affects about 12.6% of record-draw-visits. Use raw codes for probability audits and projected native outputs for forecast assessments.
    - Fitzpatrick type III and ages 50–60 have higher residual errors in the mock data. The subgroups are small and the dataset deliberately includes demographic stress patterns.
    - The experiment has 26 independent subjects even when it generates thousands of predictive trajectories.

    The model handles each subject's three clinical sites separately and leaves cross-site joint dependence and MNAR unmodeled. Baseline fields must be complete, and fixed numeric grids may saturate outside the original range. Changes made after reviewing the outer CV results require a fresh, appropriate validation and test protocol.

    The MPS Born machine approach follows Han et al. (2018), [Unsupervised Generative Modeling Using Matrix Product States](https://arxiv.org/abs/1709.01662). This v4 notebook uses its own fixed clinical codec, conditional evidence, and implementation.
    ''',
    52:r'''
    ## 11. Making predictions with fitted weights

    `TNBMTrajectory.load(...)` loads only the tensors, fixed configuration metadata, and training history. No learned decoder or reference donor outcomes are needed.

    | Operation | Use of future labels | Effect on tensors |
    |---|---|---|
    | `load()` | None | Loads previously fitted values |
    | `impute(X_new,...)` | None | Reuses fitted values |
    | `sample_codes(X_new,...)` | None | Reuses fitted values |
    | `codec.decode(X_new,codes)` | None | Applies the fixed decoder |
    | `fit(X_train,Y_train,...)` | Uses observed labels | Updates only the TNBM tensors |
    | `point_losses(draws,Y_test,...)` | Uses ground truth to score after prediction | Scores the fitted predictor |

    `RETRAIN_FINAL=False` is the default. Set it to `True` only to refit the final TNBM with the configured data and settings. Use OOF predictions for held-out scoring.

    Before forecasting, check that all 7 fields are present with no NaN values, categories follow the schema, units match the data contract, and R0>0 and 0≤R1≤R0. To forecast for another clinical site, use that site's actual group and baseline values.
    '''}

    glossary=md(r'''
    ## Variable reference and array shapes

    ### A. Indices and data

    | Symbol or Python name | Definition | Range or shape in this experiment |
    |---|---|---|
    | $N_{\rm subj}$ | Number of independent subjects | 26 |
    | $N_{\rm rec}$, `len(X)` | Number of person-site records | 78 in the full fit, 51 or 54 in outer training |
    | $i$ | Record index | Python 0…N_rec−1. Look up the case number separately. |
    | $t$, `MONTHS[t]` | Horizon index and corresponding month | t=0…4 → month=1,2,3,5,8 |
    | $k$, `METRICS[k]` | Outcome index and name | k=0,1,2 → R0,R1,R6 |
    | $d$ | predictive draw index | 0…D−1 |
    | $B_{\rm input}$ | Number of records in a prediction batch | 1 in the walkthrough. The model's bond dimension is separate. |
    | $D$, `n_draws` | Number of joint draws per input | 256 in the main results. Counts simulated draws only, without quantum hardware or additional subjects. |
    | $X$, $\mathbf x_i$ | Input table and inputs for one record | `(N_rec,7)` / 7 fields |
    | $b_{ik}$, `baseline(X)` | Baseline outcome for a record | `(N_rec,3)` in mm, mm, and percent |
    | $Y$, $y_{itk}$ | Future labels and one observed value | `(N_rec,5,3)`, with NaN when missing |
    | $M_{itk}$ | Observation mask | True if `isfinite(Y[i,t,k])`, including observed zeros |
    | `subject_id` | Record-to-subject mapping | Used only for splitting and aggregation |

    ### B. Encoding and probability

    | Symbol or Python name | Definition | Role |
    |---|---|---|
    | $u_k$, `OFFSETS` | Fixed denominator offsets `[.01,.01,1]` | Set before training |
    | $r_{itk}$ | Ratio (y/(b+u)) | Computed from observed targets during training |
    | $K$, `positive_bins` | Number of positive bins | 32 positive bins plus the zero atom for 33 states |
    | $\rho_{\max}$, `ratio_upper` | Fixed upper bound on the ratio | 2.0 |
    | $\Delta r$ | Width of a positive bin | .0625 |
    | $C_{itk}$, `codes` | discrete target codes | -1 missing, 0 exact zero, 1…32 positive |
    | $e_\ell(s)$ | Evidence weight for state $s$ at chain site $\ell$ | Soft or hard context evidence, one-hot observed output, all-ones missing output |
    | $\mu_{ja},h_j$ | Numeric evidence centers and width | Fixed hyperparameters |
    | $\mathbf h$ | Internal categorical context indices | Summed over using fixed input evidence |
    | $\mathbf c$ | Future code vector in the order of the 15 targets | `(15,)` per joint draw |
    | $\psi_\theta$ | Scalar MPS amplitude | A real value whose square gives nonnegative mass |
    | $Z_\theta(e)$ | Total Born mass under the evidence | Scalar used in the numerator and denominator of the conditional probability |
    | $p_\theta(\mathbf c\mid x)$ | Learned joint conditional code probability | Distribution over the codes that are sampled and decoded into R values |
    | $U$ | Uniform(0,1) random draw used for inverse-CDF sampling | Sampling variable. The offset $u_k$ is fixed. |

    ### C. Tensor model and outputs

    | Symbol or Python name | Definition | Shape or value |
    |---|---|---|
    | $L$ | Number of chain sites | 22 = 7 context + 15 future |
    | $\ell$ | Chain-site index in equations | 1…22 in equations and 0…21 in code loops |
    | $q_\ell$, `physical_dims` | Number of states at each chain site | 3/2/3/5/5/5/5 followed by 33 × 15 |
    | $\alpha_\ell,\chi_\ell$ | Bond index and bond dimension | 1 at the boundaries, 2 in the interior |
    | $A^{[\ell]}$, `unpack()` | Tensor and list of tensors | `(left_bond,physical_state,right_bond)` |
    | $\theta$, `mps.theta` | Flattened entries of all tensors | `(2020,)`, the only trainable entries |
    | $F_\ell,B_\ell$ | Forward and backward environments | Computed bond×bond matrices |
    | $\mathcal L$ | Mean observed-code conditional NLL | Optimized during training. CRPS is an evaluation metric. |
    | `draws` | Sampled trajectories in native units after decoding and projection | `(B_input,D,5,3)` |
    | `median`, `mean`, `low90`, `high90` | Summaries along the draw axis | `(B_input,5,3)` |
    | $s_{tk}$, `training_scale` | Training-only scale for normalized scores | `(5,3)`, used only for scoring |

    **Fixed** settings are specified without fitting to training outcomes. These choices can affect performance and may need validation. In v4, **learned** refers to the tensor entries the optimizer updates using the likelihood.

    ### D. Configuration and run controls

    | Code name | Default | Purpose | Role in training or prediction |
    |---|---|---|---|
    | `seed` in Config | 20261103 | Initialize the tensors randomly. Each fold uses base+100×repeat+fold. | Reproducibility setting |
    | `bond` | 2 | Set the internal MPS bond dimension and capacity | Hyperparameter. Training updates the tensor entries. |
    | `positive_bins` | 32 | Set the resolution of the positive ratio codes | Fixed codec hyperparameter |
    | `ratio_upper` | 2.0 | Set the upper bound of the ratio range | Fixed codec hyperparameter |
    | `mps_steps` | 300 | Limit the number of optimizer iterations | Training budget |
    | `n_draws` | 256 | Set the number of joint samples per input | Sampling budget, with the weights held fixed |
    | `decode_mode` | midpoint | Decode at the bin midpoint | Fixed rule. Uniform jitter is optional and excluded from the main results. |
    | `seed` for `impute/sample_codes` | For example, 123 or 9103 | Control uniform draws used to sample predictive trajectories | Independent of the training seed |
    | Split seeds | 11,29,47 | Partition subjects into folds for each CV repeat | Independent of training and sampling seeds |
    | `RUN_CV` | False | Reuse cached CV or rerun the 9 outer TNBMs | Run option |
    | `RETRAIN_FINAL` | False | Load the final weights or refit the final TNBM | Run option |

    Fold splitting, weight initialization, and output sampling use seeds for different purposes. To reproduce sampling, fix the seed, input batch, draw count, and weights.
    ''')

    after={0:[glossary]}
    after[3]=[
    md(r'''
    ### 1.4 Training and inference workflows

    | Step | Training | Inference for a new subject | Output |
    |---|---|---|---|
    | Validate schema and units | Use X_train | Use X_new | Valid seven-field inputs |
    | Fixed context evidence | Use X_train | Use X_new | 7 evidence vectors per record |
    | Fixed target codec | Use observed Y_train | Skip because Y_new is unavailable | Training target codes and mask |
    | Likelihood optimization | Update tensors | Reuse fitted tensors | Learned $\theta$ |
    | Sequential sampling | Optional for diagnostics | Use frozen $\theta$ and evidence from $X_{\rm new}$ | 15 codes per joint draw |
    | Fixed decoding and projection | Apply the fixed formula | Apply the same formula | Trajectory draws in native units |
    | Evaluation | Reserve held-out ground truth | Score after future truth becomes available | Observed-only metrics |

    **The baseline enters twice.** It conditions the distribution through input evidence and supplies the scale for inverse decoding. The two arrows from baseline in the diagram show these fixed operations, which require no additional outcome regression.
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
    ### 2.3 Case 8 input evidence and the 22 tensors

    The evidence arrays for Case 8 have shapes `(1,3),(1,2),(1,3),(1,5),(1,5),(1,5),(1,5)` in order. The first axis counts input records. This step precedes all forecast draws and monthly predictions.

    The table shows weights computed from the actual inputs, followed by the shapes and entry counts of every tensor. The first tensor `A[0]` has shape `(1,3,2)`. Selecting `group=rejuvenation` gives a slice of shape `(1,2)`. The first future site has shape `(2,33,2)`, with a candidate slice for each code from 0 through 32.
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
    ### 3.4 Encoding every target for the example subject

    The table shows native ground truth, the ratio, the code, and the midpoint round trip. Missing entries appear as NaN or -1 and **carry no round-trip label**. The original audit uses `maximum(codes,0)` so the decoder receives complete codes while the error check uses only observed cells. The display restores NaN for the missing round-trip values.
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
    ### 4.5 The worked likelihood and forward environments

    The first row uses the targets actually observed for Case 8. The second masks one more observed cell. This broadens the event, so its probability cannot decrease. The last row masks all targets and gives log p=0. These checks reuse the original Y values and the fitted TNBM.

    Next, traverse the 22 chain sites twice. The **denominator** uses input evidence and sums over all future codes. The **numerator** uses input evidence and the evidence for observed and missing targets. The table tracks the cumulative log scale, which ends at log Z. The difference agrees with `model.log_prob()`.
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
    ### 6.3 Case 8 train and test IDs

    The cell reads the fold manifest to show which fold holds out Case 8 in repeat 0 and confirm its subject ID is absent from the training set. All sites for this subject use the same held-out TNBM in that fold. The OOF CSV rows for Case 8 / rejuvenation include the `observed` indicator.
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
    ### 7.6 One draw from start to finish

    The earlier cell shows a batch of 10 draws. This example fixes **one draw with seed=9103** so the tables and equations for code 10 agree at each step. Every probability comes from the actual frozen TNBM.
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
    ### 7.7 From 256 joint trajectories to a prediction table

    This cell makes a new prediction with the original weights using only `doc_X`. The draw axis is `axis=1`. The .05, .50, and .95 quantiles reduce 256 possibilities to a summary for each month and outcome. The display adds the truth afterward, so it never enters `impute()`.

    R6 predictions and interval bounds are expressed in percent, while errors and interval widths are in percentage points. The final-fit weights make this a descriptive walkthrough. Section 6 shows the held-out OOF results for the same subject. The 90% band here is an **individual predictive interval** for this input. The earlier overview plot shows a predictive mixture across subjects.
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
    ### 8.6 Scoring example with held-out weights

    To predict for Case 8 in its test fold, load that fold's checkpoint and use the 7 inputs. Then compute the metrics using `doc_Y` and the outer-training `score_scale`. To match the original experiment, use its draw count and the seed `700000 + 100*repeat + fold`.

    Running Case 8 alone can produce different draws from a full held-out batch because the batched RNG order differs. This cell therefore reads the **OOF draws saved from the actual test batch** to reproduce the record scores without resampling or refitting. The NPZ uses float32, so the comparison with the CSV allows for rounding in the final digits. The CSV scores were computed before saving the draws.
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
    ## 12. Review of the Case 8 workflow

    | Step | Operation | Output or worked example |
    |---:|---|---|
    | 1 | Read the 7 baseline and demographic fields | Male, age 20, Fitzpatrick III, rejuvenation, baseline [.359,.026,13.9] |
    | 2 | Compute fixed context evidence | Example age weights [.57035,.34593,.07719,.00634,.00019] |
    | 3 (training only) | Scale and bin the observed future values | Month 1 R0 .165 gives ratio .447154 and code 8. Months 3 and 5 are missing and use -1. |
    | 4 (training only) | Maximize the conditional likelihood of the observed codes | Update the TNBM entries while marginalizing missing targets to obtain fitted tensors |
    | 5 (prediction) | Contract input evidence with the frozen tensors | Distribution for the first code using only baseline and demographic inputs |
    | 6 | Sample from the sequential conditional probabilities | U=.539822 selects code 10. Update the prefix and continue until there are 15 codes. |
    | 7 | Apply the fixed inverse and projection | Code 10 gives ratio .59375 and month 1 R0 of .21909375 mm |
    | 8 | Repeat for D=256 | Draws of shape (1,256,5,3) |
    | 9 | Summarize along the draw axis | Mean, median, and 5th/95th quantiles of shape (1,5,3) |
    | 10 (evaluation only) | Compare with observed held-out truth | CRPS, Energy, Variogram, MAE, Coverage, and Width on observed values only |

    **Review questions and short answers**

    1. **Why does inverse decoding use baseline again?** The codes represent baseline-relative ratios. Multiplying by the baseline plus offset restores the native units.
    2. **Why use all-ones evidence for missing targets?** All-ones evidence sums over every possible code. Code 0 asserts an observed value of exactly zero.
    3. **How does sampling differ from choosing the highest-probability code?** The argmax returns the same mode repeatedly. Sampling reflects the probability distribution.
    4. **Why sample R0, R1, and R6 jointly?** Independent marginal draws would lose the conditional dependence between targets captured by the TNBM.
    5. **Why are there 2020 parameters for 15 outputs?** The tensor entries define the distribution from which the 15 outcomes are drawn.
    6. **How do 1000 sampled trajectories affect the independent sample size?** The draws come from the same frozen model. The observed subjects are the independent sampling units.
    7. **Why do normalized scores use a training SD?** The scorer uses it after prediction. The predictor and fixed inverse do not use a fitted scaler.
    8. **What changes during training?** The optimizer updates only $\theta$. A change to a fixed constant is a configuration or design change that needs a new evaluation.
    9. **What does the model return?** It returns joint draws from the predictive distribution. The user can summarize them afterward as median or mean curves.
    10. **Which Case 8 predictions can be used to assess test accuracy?** Use the held-out OOF draws. Case 8 was included in training the final fit.

    The **TNBM is the only learned component** in this workflow. Fixed encoding, evidence, and inverse decoding connect the clinical data table to the discrete probability model.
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
