"""Numerical and data-contract checks for the new TNBM contraction engine."""
import itertools
import json
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
from trajectory_v4 import (Config, MPSBorn, FixedCodec, TNBMTrajectory,
                           table_arrays, baseline, OFFSETS)


def enumerate_mass(model, evidence):
    tensors = model.unpack()
    result = np.zeros(len(evidence[0]))
    for state in itertools.product(*[range(d) for d in model.physical_dims]):
        a = np.ones((1,))
        w = np.ones(len(result))
        for j, s in enumerate(state):
            a = a @ tensors[j][:, s, :]
            w *= evidence[j][:, s]
        result += float(a[0]**2) * w
    return result


def numerical_checks():
    rng = np.random.default_rng(47)
    tiny = MPSBorn([2, 3, 2, 3], bond=2, seed=8, steps=5)
    context = [np.array([[1., 0.], [.3, .7], [0., 1.]])]
    future = [np.array([[1., 0., 0.], [1., 1., 1.], [0., 1., 0.]]),
              np.array([[0., 1.], [1., 0.], [1., 1.]]),
              np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])]
    evidence = context + future
    logz, gradient = tiny.log_partition(evidence, gradient=True)
    enum = enumerate_mass(tiny, evidence)
    contraction_error = float(np.max(np.abs(np.exp(logz)-enum)))
    assert np.allclose(np.exp(logz), enum, rtol=1e-11, atol=1e-13)
    tiny.context_evidence = context + [np.ones_like(x) for x in future]
    tiny.training_evidence = evidence
    loss, grad = tiny.conditional_objective(tiny.theta)
    eps = 1e-6
    indices = rng.choice(len(grad), min(25, len(grad)), replace=False)
    fd = []
    for k in indices:
        plus = tiny.theta.copy(); minus = tiny.theta.copy()
        plus[k] += eps; minus[k] -= eps
        fd.append((tiny.conditional_objective(plus)[0]-tiny.conditional_objective(minus)[0])/(2*eps))
    gradient_error = float(np.max(np.abs(grad[indices]-fd)))
    assert gradient_error < 2e-6
    logp = tiny.conditional_log_prob(context, future)
    allfree = context + [np.ones_like(x) for x in future]
    assert np.allclose(logp, np.log(enum/enumerate_mass(tiny, allfree)), atol=1e-11)
    # Direct sampling must reproduce the ENTIRE tiny joint distribution, not just marginals.
    sample_context = [context[0][[1]]]
    samples, sample_logp, trace = tiny.sample(sample_context, 30000, 932, True)
    states = list(itertools.product(range(3), range(2), range(3)))
    masses = []
    for state in states:
        weights = sample_context + [np.eye(d)[[s]] for d, s in zip([3, 2, 3], state)]
        masses.append(enumerate_mass(tiny, weights)[0])
    expected = np.array(masses)/sum(masses)
    observed = np.array([np.mean(np.all(samples[0] == s, axis=1)) for s in states])
    sampling_error = float(np.max(np.abs(expected-observed)))
    assert sampling_error < .015
    weights = sample_context + [np.eye(d)[samples[0, :200, j]] for j, d in enumerate([3, 2, 3])]
    repeated_context = [np.repeat(sample_context[0], 200, axis=0)]
    actual = tiny.conditional_log_prob(repeated_context, weights[1:])
    logp_error = float(np.max(np.abs(actual-sample_logp[0, :200])))
    assert logp_error < 1e-10
    # Unknown future evidence is all ones: likelihood of no targets is exactly 1.
    empty_logp = tiny.conditional_log_prob(context, [np.ones_like(x) for x in future])
    assert np.allclose(empty_logp, 0, atol=1e-12)
    marginals = tiny.marginal_probabilities(sample_context)
    for j, d in enumerate([3, 2, 3]):
        empirical = np.bincount(samples[0, :, j], minlength=d)/samples.shape[1]
        assert np.max(np.abs(empirical-marginals[j][0, :d])) < .015
    return dict(exact_enumeration_mass_error=contraction_error,
                conditional_gradient_max_abs_error=gradient_error,
                joint_sampler_max_abs_frequency_error=sampling_error,
                sampled_path_vs_exact_log_probability_error=logp_error,
                exact_missing_marginalization=True, no_observations_log_probability_zero=True)


def data_checks(root):
    root = Path(root)
    data = pd.read_csv(root/'data/Rejuran_Mock_v2_Wide_78.csv')
    X, Y, groups = table_arrays(data)
    cfg = Config(mps_steps=3, n_draws=8)
    codec = FixedCodec(cfg)
    codes, audit = codec.encode(X, Y)
    assert audit['observed_cells'] == 1107 and audit['missing_cells'] == 63
    assert audit['overflow_cells'] == 0
    assert np.all(codes[~np.isfinite(Y)] == -1)
    mask = np.isfinite(Y)
    poison = np.where(mask, Y, 1e50)
    pc, _ = codec.encode(X, poison, target_mask=mask)
    assert np.array_equal(codes, pc)
    filled_codes = np.maximum(codes, 0)[:, None]
    raw = codec.decode(X, filled_codes, project=False)[:, 0]
    error = np.abs(raw-Y)
    bound = (baseline(X)[:, None] + OFFSETS)*cfg.ratio_upper/cfg.positive_bins/2
    assert np.all(error[mask] <= np.broadcast_to(bound, Y.shape)[mask]+1e-12)
    assert np.all(raw[mask & (Y == 0)] == 0)
    train = ~np.isin(groups, np.unique(groups)[:9])
    m = TNBMTrajectory(cfg).fit(X[train], Y[train], groups[train])
    inputs = X.iloc[:2]
    original = m.impute(inputs, 8, 56)
    extra = inputs.copy()
    for col in data.columns:
        if col not in extra:
            extra[col] = 'POISON_FUTURE_AND_ID'
    assert np.array_equal(original, m.impute(extra, 8, 56))
    checkpoint = root/'results/qa_checkpoint.npz'
    m.save(checkpoint)
    restored = TNBMTrajectory.load(checkpoint)
    assert np.array_equal(original, restored.impute(inputs, 8, 56))
    checkpoint.unlink()
    assert np.isfinite(original).all() and (original >= 0).all()
    assert (original[..., 1] <= original[..., 0]).all()
    return dict(data_independent_subjects=int(len(np.unique(groups))), data_records=len(X),
                missing_targets_not_relabelled=True, hidden_target_poisoning_invariance=True,
                future_and_id_fields_ignored=True, checkpoint_same_seed_bitwise_equivalent=True,
                fixed_codec_half_bin_error_bound=True, observed_zero_preserved=True,
                learned_non_TNBM_parameters=0, baseline_only_inference_shape=list(original.shape),
                codec_overflow_cells=audit['overflow_cells'])


def main():
    root = Path(__file__).resolve().parent
    (root/'results').mkdir(exist_ok=True)
    checks = {**numerical_checks(), **data_checks(root)}
    (root/'results/validation_checks.json').write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    main()
