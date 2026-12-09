"""Reproduce v4 on CPU. Only TNBM tensor entries are trained."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse, json, time
from pathlib import Path
from dataclasses import asdict
import numpy as np
import pandas as pd
from trajectory_v4 import Config, TNBMTrajectory, table_arrays
from evaluation_v4 import run_cv
from validation_checks import numerical_checks, data_checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse-scores', action='store_true')
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--draws', type=int, default=256)
    parser.add_argument('--bond', type=int, default=2)
    parser.add_argument('--skip-report', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    cfg = Config(mps_steps=args.steps, n_draws=args.draws, bond=args.bond)
    start = time.time()
    checks = {**numerical_checks(), **data_checks(root)}
    if not args.reuse_scores:
        run_cv(root, cfg)
    else:
        cached = json.loads((root/'results/run_manifest.json').read_text())
        assert cached['config'] == asdict(cfg), 'Configuration differs from cached CV'
    X, Y, subjects = table_arrays(pd.read_csv(root/'data/Rejuran_Mock_v2_Wide_78.csv'))
    final = TNBMTrajectory(cfg).fit(X, Y, subjects)
    final.save(root/'results/final_TNBM.npz')
    loaded = TNBMTrajectory.load(root/'results/final_TNBM.npz')
    checks['final_checkpoint_bitwise_equivalence'] = bool(np.array_equal(final.impute(X.iloc[:2],20,83),loaded.impute(X.iloc[:2],20,83)))
    assert checks['final_checkpoint_bitwise_equivalence']
    (root/'results/validation_checks.json').write_text(json.dumps(checks,indent=2))
    (root/'results/final_fit_status.json').write_text(json.dumps(dict(audit=final.audit,TNBM=final.mps.optimization),indent=2))
    if not args.skip_report:
        from report_v4 import build_analysis
        build_analysis(root, final)
    print(f'Finished v4 in {time.time()-start:.1f}s',flush=True)


if __name__ == '__main__':
    main()
