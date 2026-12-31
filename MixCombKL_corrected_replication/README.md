# MixCombKL — covariance / decomposition correction and paired rerun

## Reproduction

Source: public repository commit `c40155b52b6c99347c740f6b139c35275823b5d4`, [Mixcombkl.py](https://github.com/morina2980/experiment-comb-bandit/blob/c40155b52b6c99347c740f6b139c35275823b5d4/Mixcombkl.py). Paper: [AISTATS 2026, Section 7, Algorithm 1 and Appendix C.1/F.1](https://proceedings.mlr.press/v300/hongrui26a.html).

- Original source is unmodified, included under its MIT license.
- Corrected program is an independent copy; public repository and publication are unchanged.
- 56 three-item subsets of eight items, 5,000 rounds, 20 paired trials per alpha in {0, .25, .5, 1}. Both versions use the original repository's seeds (3600–3619, same sampled means and reward streams), Bernoulli rewards, and common gamma=0.0566500293981, eta=0.00292025979666. This deliberately holds the repository's hyperparameters fixed to isolate the fixes. The standalone corrected script also corrects the default rho_min definition to the paper's m*rho0_min; the **paired benchmark explicitly overrides both hyperparameters**, so its numbers are not from that different default.
- Python, NumPy 2.3.5, SciPy 1.17.0, Matplotlib. Run:

```bash
python test_regressions.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg python rerun.py --workers 8 --output rerun_results
# Plot the packaged results, or change the plot script's output path to rerun_results:
python plot_results.py
```

`rerun.py` checkpoints all trials in its output directory; it resumes from that directory. `results/trials.csv` and `summary.csv` hold full-precision metrics. `regret_curves.npz` holds per-trial curves as float32 for compact delivery; terminal summary metrics are computed before this conversion. Plot error bars are standard errors across 20 runs. Eigenvalues at or below numerical zero are displayed at 1e-15.

## Corrections

1. Decompose the unmixed marginal q to a law psi, then set p=(1-gamma) psi+gamma u. This retains the target mixed marginals, and on the identifiable span Sigma_p >= gamma Sigma_u. The corrected code also verifies decomposition residuals.
2. Use Sigma_p for the exploitation/mirror-descent update and Sigma_u for uniform exploration. Multiply the exploration score by 1/Pr(U_t=1) in the gap accumulator, as Appendix C.1 intends. Do not clip the score to avoid introducing estimator bias.
3. Plot MSE from the actual paper gap accumulator R/T. Retain the current public code's marginal-IW statistic only as an explicitly labeled diagnostic; it is not the paper estimator. For uniform m-subsets, multiplying the aggregate reward by m and conditioning on inclusion produces a base-arm-gap scaling factor m(d-m)/(d-1), not generally one.

## Results (mean of 20 paired repetitions)

| alpha | Original regret | Corrected regret | Original actual super-gap MSE | Corrected super-gap MSE | Original plotted legacy IW MSE |
|---:|---:|---:|---:|---:|---:|
|0|2753.06|2513.66|2.73809e7|0.013569|0.400721|
|0.25|2104.71|1518.51|213377|0.112266|0.787183|
|0.5|2081.71|1378.46|86845.1|0.904087|0.766502|
|1|2007.21|1376.86|346662|18.0037|0.700962|

The corrected base-gap MSE is 0.007108, 0.058806, 0.473570, 9.43048, respectively. All 400,000 corrected exploitation-law covariance matrices had numerical rank 8; minimum eigenvalue over all runs was 0.0151741150 (consistent with gamma*lambda_min(Sigma_u)). Original runs include badly conditioned matrices and some rank deficiency. The `alpha=1` setting is outside the theorem's alpha<=0.5 range; only 4.5 uniform draws on average, so high estimation variance is expected. At alpha=.5 and 1 the corrected MSE is larger than the original legacy metric; those metrics correspond to different estimators and the legacy one is generally biased.

The reachable regression d=4,m=2,mu=(1,0,1,0), T=1000, seed=0 yields original regret 1006 and gap estimate 0; corrected regret 433 and gap estimate 2.244, true gap 2. Exact branch-expectation and covariance PSD checks passed. This confirms the proposed fixes on the stated benchmark and the small failure case. It does not prove every theorem, nor establish that arbitrary combinatorial action sets admit polynomial computing/sampling of the uniform law; that must be audited separately. Also, the current public code's MSE routine is not evidence by itself of which commit generated the published figure.

## Files
- Mixcombkl_original.py, Mixcombkl_corrected.py: original and corrected runnable sources
- rerun.py, plot_results.py, test_regressions.py: replication scripts
- results/summary.csv, trials.csv, regret_curves.npz: aggregate and trial-level results
- results/mixcombkl_comparison.png and .pdf, regression.log: figure and regression outputs
