"""TNBM-only conditional trajectory generator. NumPy/SciPy, no learned decoder.

Only the real, open-boundary MPS tensor entries are optimized. Fixed numeric
evidence, fixed baseline-relative bins, exact missing-label marginalization,
sequential Born sampling and an arithmetic inverse replace the v3 pipeline.
"""
from dataclasses import dataclass, asdict
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize

MONTHS = np.array([1, 2, 3, 5, 8])
VISITS = ['S2', 'S3', 'FU1', 'FU3', 'FU6']
METRICS = ['R0', 'R1', 'R6']
SITES = ['rejuvenation', 'periorbital', 'acne_scar']
INPUTS = ['age_baseline_years', 'sex', 'Fitzpatrick', 'group',
          'R0_BL_mm', 'R1_BL_mm', 'R6_BL_pct']
TARGETS = [f'{m}_{v}_{"pct" if m == "R6" else "mm"}' for v in VISITS for m in METRICS]
CONTEXT_ORDER = ['group', 'sex', 'Fitzpatrick', 'age_baseline_years',
                 'R0_BL_mm', 'R1_BL_mm', 'R6_BL_pct']
OFFSETS = np.array([.01, .01, 1.])  # native mm, mm, percentage points; fixed
NUMERIC_EVIDENCE = {
    'age_baseline_years': ([20., 30., 40., 50., 60.], 10.),
    'R0_BL_mm': ([0., .25, .5, .75, 1.], .15),
    'R1_BL_mm': ([0., .125, .25, .375, .5], .08),
    'R6_BL_pct': ([0., 40., 80., 120., 160.], 25.),
}
CATEGORIES = {'group': SITES, 'sex': ['M', 'F'], 'Fitzpatrick': ['III', 'IV', 'V']}


@dataclass(frozen=True)
class Config:
    seed: int = 20261103
    bond: int = 2
    positive_bins: int = 32
    ratio_upper: float = 2.
    mps_steps: int = 300
    n_draws: int = 256
    decode_mode: str = 'midpoint'

    def __post_init__(self):
        if self.bond < 1 or self.positive_bins < 2 or self.ratio_upper <= 0:
            raise ValueError('Invalid MPS capacity or fixed codec')
        if self.mps_steps < 1 or self.n_draws < 2:
            raise ValueError('Positive iteration budget and at least two draws required')
        if self.decode_mode not in {'midpoint', 'uniform'}:
            raise ValueError('decode_mode must be midpoint or uniform')


def baseline(X):
    return X[['R0_BL_mm', 'R1_BL_mm', 'R6_BL_pct']].to_numpy(float)


def validate_inputs(X):
    if not len(X) or not set(INPUTS).issubset(X.columns):
        raise ValueError('All seven baseline input fields are required')
    if X[INPUTS].isna().any().any():
        raise ValueError('Baseline inputs must be observed')
    for col, values in CATEGORIES.items():
        if not set(X[col]).issubset(values):
            raise ValueError(f'Unknown {col} category')
    b = baseline(X)
    if not np.isfinite(b).all() or not np.isfinite(X.age_baseline_years.to_numpy(float)).all():
        raise ValueError('Nonfinite input')
    if (b < 0).any() or (b[:, 0] <= 0).any() or (b[:, 1] > b[:, 0]).any():
        raise ValueError('Expected R0>0, 0<=R1<=R0, R6>=0 in native units')


def table_arrays(wide):
    return (wide[INPUTS].copy(),
            wide[TARGETS].to_numpy(float).reshape(-1, 5, 3).copy(),
            wide.subject_id.to_numpy())


def masked_mean(v, mask, axis=None):
    v = np.asarray(v, float)
    mask = np.broadcast_to(np.asarray(mask, bool), v.shape)
    num = np.where(mask, v, 0.).sum(axis=axis)
    den = mask.sum(axis=axis)
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=den > 0)


class FixedCodec:
    """No fit method and no estimated means, scales, basis or regression weights.

    Each future native value is divided by (its own baseline + a fixed offset).
    Code 0 is an exact zero atom; codes 1..K cover (0, ratio_upper] uniformly.
    Missing is -1 and is never converted into a target category.
    """
    def __init__(self, config=Config()):
        self.config = config
        self.n_states = config.positive_bins + 1

    @staticmethod
    def evidence(X):
        validate_inputs(X)
        result = []
        for col in CONTEXT_ORDER:
            if col in CATEGORIES:
                result.append((X[col].to_numpy()[:, None] == np.array(CATEGORIES[col])[None]).astype(float))
            else:
                centers, width = NUMERIC_EVIDENCE[col]
                logw = -.5 * ((X[col].to_numpy(float)[:, None] - np.array(centers)) / width)**2
                logw -= logw.max(axis=1, keepdims=True)
                w = np.exp(np.maximum(logw, -28.))
                result.append(w / w.sum(axis=1, keepdims=True))
        return result

    def encode(self, X, Y, target_mask=None):
        validate_inputs(X)
        y = np.asarray(Y, float)
        if y.shape != (len(X), 5, 3):
            raise ValueError('Targets must have shape (n,5,3)')
        obs = np.isfinite(y) if target_mask is None else np.asarray(target_mask, bool)
        if obs.shape != y.shape or np.any(obs & ~np.isfinite(y)):
            raise ValueError('Invalid observed target mask')
        if np.any(y[obs] < 0):
            raise ValueError('This mock contract uses nonnegative outcomes')
        ratio = np.where(obs, y, 0.) / (baseline(X)[:, None] + OFFSETS)
        positive = np.floor(ratio / self.config.ratio_upper * self.config.positive_bins)
        codes = np.clip(positive, 0, self.config.positive_bins-1).astype(int) + 1
        codes = np.where(y == 0, 0, codes)
        codes = np.where(obs, codes, -1)
        overflow = obs & (ratio > self.config.ratio_upper)
        return codes, dict(observed_cells=int(obs.sum()), missing_cells=int((~obs).sum()),
                           overflow_cells=int(overflow.sum()), zero_cells=int((obs & (y == 0)).sum()))

    def decode(self, X, codes, mode=None, seed=0, project=True):
        validate_inputs(X)
        codes = np.asarray(codes)
        if codes.ndim != 4 or codes.shape[0] != len(X) or codes.shape[2:] != (5, 3):
            raise ValueError('Codes must have shape (record,draw,5,3)')
        if not np.issubdtype(codes.dtype, np.integer) or (codes < 0).any() or (codes >= self.n_states).any():
            raise ValueError('Invalid complete sampled codes')
        mode = self.config.decode_mode if mode is None else mode
        if mode == 'midpoint':
            u = .5
        elif mode == 'uniform':
            u = np.random.default_rng(seed).random(codes.shape)
        else:
            raise ValueError('Unknown inverse mode')
        ratio = np.where(codes == 0, 0.,
                         (codes - 1 + u) * self.config.ratio_upper / self.config.positive_bins)
        y = ratio * (baseline(X)[:, None, None] + OFFSETS)
        if project:
            y[..., 1] = np.minimum(y[..., 1], y[..., 0])
        return y

    def target_evidence(self, codes):
        a = np.asarray(codes).reshape(len(codes), 15)
        eye = np.eye(self.n_states)
        return [np.where((a[:, j] >= 0)[:, None], eye[np.maximum(a[:, j], 0)], 1.)
                for j in range(15)]


def transfer_left(L, A, w):
    return np.einsum('nij,isa,jsb,ns->nab', L, A, A, w, optimize=True)


def transfer_right(R, A, w):
    return np.einsum('isa,jsb,nab,ns->nij', A, A, R, w, optimize=True)


def normalize_density(a):
    a = .5 * (a + a.transpose(0, 2, 1))
    trace = np.trace(a, axis1=1, axis2=2)
    if not np.isfinite(a).all() or (trace <= 0).any():
        raise FloatingPointError('Nonpositive or nonfinite Born evidence mass')
    return a / trace[:, None, None], np.log(trace)


class MPSBorn:
    """Categorical open-boundary real MPS with exact double-layer contractions.

    An outcome is one categorical physical site (not one qubit). This avoids
    enumeration of (K+1)^15 future trajectories. The learned parameters are
    exclusively the entries of A[site][left,state,right].
    """
    def __init__(self, physical_dims, bond=2, seed=0, steps=300):
        self.physical_dims = list(map(int, physical_dims))
        self.bond, self.steps = int(bond), int(steps)
        self.length = len(self.physical_dims)
        dims = [1] + [self.bond] * (self.length-1) + [1]
        self.shapes = [(dims[j], d, dims[j+1]) for j, d in enumerate(self.physical_dims)]
        self.cuts = np.cumsum([0] + [int(np.prod(s)) for s in self.shapes])
        rng = np.random.default_rng(seed)
        tensors = [rng.normal(size=s) for s in self.shapes]
        self.theta = np.concatenate([(t / np.linalg.norm(t)).ravel() for t in tensors])

    def unpack(self, theta=None):
        x = self.theta if theta is None else theta
        return [x[self.cuts[j]:self.cuts[j+1]].reshape(s) for j, s in enumerate(self.shapes)]

    def log_partition(self, evidence, theta=None, gradient=False):
        tensors = self.unpack(theta)
        n = len(evidence[0])
        left = [np.ones((n, 1, 1))]
        logz = np.zeros(n)
        for A, w in zip(tensors, evidence):
            new, logscale = normalize_density(transfer_left(left[-1], A, w))
            left.append(new)
            logz += logscale
        if not gradient:
            return logz
        right = np.ones((n, 1, 1))
        gradients = []
        for j in range(self.length-1, -1, -1):
            A, w = tensors[j], evidence[j]
            Q = np.einsum('nij,jsb,nba->nisa', left[j], A, right, optimize=True)
            Q *= w[:, None, :, None]
            den = np.einsum('isa,nisa->n', A, Q, optimize=True)
            if (den <= 0).any():
                raise FloatingPointError('Nonpositive gradient normalizer')
            gradients.append((2 * np.mean(Q / den[:, None, None, None], axis=0)).ravel())
            right, _ = normalize_density(transfer_right(right, A, w))
        return logz, np.concatenate(gradients[::-1])

    def conditional_objective(self, theta):
        joint, gjoint = self.log_partition(self.training_evidence, theta, True)
        context, gcontext = self.log_partition(self.context_evidence, theta, True)
        return float(np.mean(context-joint)), gcontext-gjoint

    def fit(self, context, future):
        n = len(context[0])
        self.context_length = len(context)
        self.context_evidence = context + [np.ones((n, d)) for d in self.physical_dims[len(context):]]
        self.training_evidence = context + future
        self.history = [self.conditional_objective(self.theta)[0]]
        def callback(t):
            self.history.append(float(np.mean(self.log_partition(self.context_evidence, t)
                                               - self.log_partition(self.training_evidence, t))))
        opt = minimize(self.conditional_objective, self.theta, method='L-BFGS-B', jac=True,
                       callback=callback, options={'maxiter': self.steps, 'ftol': 1e-9,
                                                  'gtol': 1e-6, 'maxls': 30, 'maxcor': 10})
        self.theta = opt.x
        # Local tensor normalization is an exact gauge rescaling of the Born distribution.
        self.theta = np.concatenate([(a / np.linalg.norm(a)).ravel() for a in self.unpack()])
        self.optimization = dict(success=bool(opt.success), message=str(opt.message),
                                 iterations=int(opt.nit), evaluations=int(opt.nfev),
                                 initial_nll=float(self.history[0]), final_nll=float(opt.fun),
                                 trainable_parameters=int(len(self.theta)))
        del self.training_evidence, self.context_evidence
        return self

    def conditional_log_prob(self, context, future):
        n = len(context[0])
        free = [np.ones((n, d)) for d in self.physical_dims[len(context):]]
        return self.log_partition(context + future) - self.log_partition(context + free)

    def _right_free(self):
        result = [None] * (self.length+1)
        result[-1] = np.ones((1, 1, 1))
        tensors = self.unpack()
        for j in range(self.length-1, -1, -1):
            result[j], _ = normalize_density(transfer_right(result[j+1], tensors[j],
                                                            np.ones((1, self.physical_dims[j]))))
        return result

    def conditional_state(self, context):
        L = np.ones((len(context[0]), 1, 1))
        for A, w in zip(self.unpack(), context):
            L, _ = normalize_density(transfer_left(L, A, w))
        return L

    def sample(self, context, n_draws, seed=0, return_trace=False):
        if n_draws < 1:
            raise ValueError('Positive sample count required')
        m = len(context[0]); start = len(context)
        tensors, right = self.unpack(), self._right_free()
        L = np.repeat(self.conditional_state(context), n_draws, axis=0)
        rng = np.random.default_rng(seed)
        codes = np.empty((m*n_draws, self.length-start), int)
        chosen_logp = np.zeros(m*n_draws)
        trace = []
        for j in range(start, self.length):
            A = tensors[j]
            weights = np.einsum('nij,isa,jsb,nab->ns', L, A, A,
                                np.broadcast_to(right[j+1], (len(L), *right[j+1].shape[1:])), optimize=True)
            if weights.min() < -1e-10 or not np.isfinite(weights).all():
                raise FloatingPointError('Invalid conditional sampling mass')
            weights = np.maximum(weights, 0.)
            prob = weights / weights.sum(axis=1, keepdims=True)
            u = rng.random(len(L))
            cdf = np.cumsum(prob, axis=1); cdf[:, -1] = 1.
            selected = (u[:, None] > cdf).sum(axis=1)
            codes[:, j-start] = selected
            chosen_logp += np.log(prob[np.arange(len(L)), selected])
            if return_trace:
                trace.append(dict(target_site=j-start, selected_code=int(selected[0]),
                                  uniform_draw=float(u[0]), selected_probability=float(prob[0, selected[0]]),
                                  probability_sum=float(prob[0].sum()), probabilities=prob[0].tolist()))
            chosen = A[:, selected, :].transpose(1, 0, 2)
            L, _ = normalize_density(np.einsum('nij,nia,njb->nab', L, chosen, chosen, optimize=True))
        return codes.reshape(m, n_draws, -1), chosen_logp.reshape(m, n_draws), trace

    def marginal_probabilities(self, context):
        """All future one-site marginals, conditional on baseline evidence only."""
        L = self.conditional_state(context)
        right, tensors = self._right_free(), self.unpack()
        result = []
        for j in range(len(context), self.length):
            A = tensors[j]
            w = np.einsum('nij,isa,jsb,nab->ns', L, A, A,
                           np.broadcast_to(right[j+1], (len(L), *right[j+1].shape[1:])), optimize=True)
            w = np.maximum(w, 0.); result.append(w / w.sum(axis=1, keepdims=True))
            L, _ = normalize_density(transfer_left(L, A, np.ones((len(L), A.shape[1]))))
        return result


class TNBMTrajectory:
    """Baseline-only predictor. Only MPSBorn.fit changes trainable parameters."""
    def __init__(self, config=Config()):
        self.config = config
        self.codec = FixedCodec(config)

    def fit(self, X, Y, groups=None, target_mask=None):
        X = X[INPUTS].reset_index(drop=True).copy()
        codes, audit = self.codec.encode(X, Y, target_mask)
        context = self.codec.evidence(X)
        dims = [e.shape[1] for e in context] + [self.codec.n_states]*15
        self.mps = MPSBorn(dims, self.config.bond, self.config.seed, self.config.mps_steps)
        self.mps.fit(context, self.codec.target_evidence(codes))
        self.audit = dict(**audit, n_records=len(X),
                          n_subjects=None if groups is None else int(len(np.unique(groups))),
                          trainable_component='TNBM tensors only',
                          trainable_parameters=len(self.mps.theta), learned_non_TNBM_parameters=0,
                          context_sites=len(context), outcome_sites=15,
                          outcome_states_per_site=self.codec.n_states)
        return self

    def sample_codes(self, X, n_draws=None, seed=123, return_trace=False):
        n_draws = self.config.n_draws if n_draws is None else n_draws
        codes, logp, trace = self.mps.sample(self.codec.evidence(X[INPUTS]), n_draws, seed, return_trace)
        return codes.reshape(len(X), n_draws, 5, 3), logp, trace

    def predict_draws(self, X, n_draws=None, seed=123, mode=None):
        codes, _, _ = self.sample_codes(X, n_draws, seed)
        return self.codec.decode(X[INPUTS], codes, mode=mode, seed=seed+1000)

    def impute(self, X, n_draws=None, seed=123):
        return self.predict_draws(X, n_draws, seed)

    def log_prob(self, X, Y, target_mask=None):
        codes, _ = self.codec.encode(X, Y, target_mask)
        return self.mps.conditional_log_prob(self.codec.evidence(X), self.codec.target_evidence(codes))

    def save(self, path):
        meta = dict(config=asdict(self.config), audit=self.audit,
                    optimization=self.mps.optimization, physical_dims=self.mps.physical_dims,
                    codec_constants=dict(offsets=OFFSETS.tolist(), numeric_evidence=NUMERIC_EVIDENCE,
                                         context_order=CONTEXT_ORDER), format_version=4)
        np.savez_compressed(path, metadata=np.array(json.dumps(meta)), mps_theta=self.mps.theta,
                            train_nll_history=np.asarray(self.mps.history))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f['metadata']))
            obj = cls(Config(**meta['config']))
            expected = json.loads(json.dumps(dict(offsets=OFFSETS.tolist(), numeric_evidence=NUMERIC_EVIDENCE,
                                                  context_order=CONTEXT_ORDER)))
            if meta['format_version'] != 4 or meta['codec_constants'] != expected:
                raise ValueError('Incompatible fixed codec constants')
            obj.mps = MPSBorn(meta['physical_dims'], obj.config.bond, obj.config.seed, obj.config.mps_steps)
            obj.mps.theta = f['mps_theta'].copy(); obj.mps.history = f['train_nll_history'].tolist()
            obj.mps.optimization = meta['optimization']; obj.audit = meta['audit']
        return obj
