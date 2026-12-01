# Validation and known limitations

This file lists what was checked, how, what is only approximated, and what has not been tested.
References: the paper is arXiv:1710.11379v3; "authors' code" is
[geometric_ml](https://github.com/georgiosarvanitidis/geometric_ml) (commit 609c910). For the
ensembles of decoders (M6): Syrota, Moreno-Muñoz & Hauberg, GRaM 2024 (arXiv:2408.07507v1) and their
code [ensertainty](https://github.com/mustass/ensertainty) (commit 5718e7c); the correspondence
table is in the README, section "Stability under retraining".

## 1. Correspondence with the paper and with the authors' code

| Item | Paper | Authors' code | This repository |
|---|---|---|---|
| Expected metric | Eq. 9 (Theorem 1): J_μᵀJ_μ + J_σᵀJ_σ | `MlpMeanInvRbfVar.metric_tensor`: `dmudz.T @ dmudz + dsigmadz.T @ dsigmadz`, with dσ = −½ dβ / β^{3/2} | pullback of φ = [μ; σ] by forward-mode autodiff: same tensor (unit tests 1–3) |
| RBF precision | Eq. 10: β = W v(z) + ζ, W > 0 | `Wrbf @ exp(-Grbf ‖c − z‖²) + zeta` | same; σ² = 1/β + 10⁻⁶ (numerical floor, negligible) |
| Bandwidths | Eq. 11, a = 2, K = 64 | smallest per-dimension spread × 1.25, K = 100 (synthetic example) | Eq. 11, a = 2, K = 64; `bandwidth_rule: code` for the code's rule |
| ζ | "ζ → 0 is a vector of positive constants" | 1 / (1000 × mean decoder std)² | 10⁻⁶; `zeta_rule: code`; swept in M5 |
| Fitting W | "fitting the RBF network", projected gradient for W ≥ 0 | MSE between log-variances (RBF vs a standard VAE), Adam + clamp W ≥ 10⁻⁵ | Gaussian NLL with W = exp(ω); `loss: mse_to_mlp_logvar`, `parametrization: projected` |
| Training | Algorithm 1: encoder and decoder mean first "keeping σ_ψ fixed", then σ_ψ | standard VAE with a learned decoder variance, then RBF | phase 1 with a fixed homoscedastic σ² = 0.01, phase 2 MLP and RBF |
| Architecture | App. D: encoder 64–32 (first layer shared by mean and variance), decoder 32–64, tanh, sigmoid output; L2 10⁻⁵; optimiser and learning rate not given | 2 hidden layers of 32 (example) | App. D; Adam, lr 3·10⁻⁴ chosen on the validation ELBO |
| Smoothness | Remark 1: C² activations (tanh, sigmoid, softplus) | tanh / softplus | tanh / sigmoid / softplus only |
| Geodesics | "our implementation uses bvp5c from Matlab" (Eq. 7) | BVP, fixed-point and graph solvers; the example uses the graph solver | graph shortest path + minimisation of the discrete energy |
| Clustering | "basic k-means under the two metrics", 3 groups of 3 digits, 1000 points per digit, 10 subsets, F-measure (definition not given) | — | k-means, Fréchet means on a 128×128 grid; class-based F, pairwise F, ARI, NMI, accuracy; test subsets by default, `clustering.eval_split=train` as in the paper |
| Fig. 6 | decision boundaries by 7-NN | — | 7-NN |
| Fig. 7 | autocorrelation of the images along the curves (computation not described) | — | Pearson correlation matrix of the decoded images |
| Table 1 (for comparison) | F: 77.6 → 94.3, 77.8 → 89.5, 64.9 → 81.1 % (Linear → Riemannian) | — | — |

## 2. Automated tests (`pytest -q`)

`tests/test_geometry.py`
- Jacobians against a linear map; metric tensor of a linear decoder = AᵀA.
- Metric = J_μᵀJ_μ + J_σᵀJ_σ (Eq. 9) against explicit Jacobians.
- Adding a constant to σ leaves the metric and the lengths unchanged.
- Discrete length → ∫√(γ̇ᵀMγ̇) as the curve is refined (< 0.1 %).
- Euclidean geodesics are straight; Adam and L-BFGS recover the straight geodesic of a linear
  decoder from a perturbed start (< 1 % and < 0.1 %); L-BFGS reports convergence.
- Curves stopped after 3 iterations are reported as not converged.
- A barrier metric: graph initialisation + optimisation go around the barrier (< ½ the straight length).
- Sub-points in the energy prevent "tunnelling" through a thin wall; long graph edges are
  subdivided so that a k-NN / MST edge cannot jump over a wall.
- 16-connected grid distances ≈ Euclidean distances (ratio > 0.99, median < 1.03). Measured
  metrication error of the grid alone: at most 2.75 % with 16-connectivity (8.24 % with 8).
- k-NN graph: connected, symmetric, never shorter than the Euclidean distance.
- Fréchet-mean refinement converges to the arithmetic mean for a constant metric.

`tests/test_models.py`
- RBF bandwidths follow Eq. 11; σ² → 1/ζ far from the data; projected weights stay ≥ 0.
- J_σ of the RBF network by autodiff equals the closed form used in the authors' code
  (dσ/dz = −½ dβ/dz / β^{3/2}).
- The encoder shares its first layer between mean and variance (App. D).
- VAE and variance training run end to end; convolutional VAE shapes.

`tests/test_ensemble_and_stability.py`
- Ensemble metric (pullback of [f_1; …; f_S]/√S) = mean of the members' metrics E_s[J_sᵀJ_s], and
  ⪰ the metric of the mean decoder; the ensemble forward is the mean of the members.
- Ensemble VAE: with `decoder_sampling: one` a single member receives gradients per mini-batch,
  with `split` every member does; training runs; the `ensemble` manifold has S·D outputs.
- Code length estimator: with identical members it equals the length of the curve (< 1 %); with
  different members it grows with the number of points (× > 8 from 64 to 1024 points).
- Fixed pairs of M6: deterministic, distinct, i < j, exactly half intra-class.
- M6 statistics: CV of synthetic distances with known noise; a global rescaling of one seed only
  changes the raw CV; seed bootstrap separates a stable from a noisy geometry; Holm correction;
  end-to-end aggregation of two configurations (planned comparisons, diagnostics, figures).

`tests/test_data_and_clustering.py`
- Splits are disjoint, balanced, free of exact duplicates; the official CIFAR-10 test pool is
  respected; stratified disjoint subsets.
- Scores on known partitions; Euclidean k-means, grid Riemannian k-means and k-medoids recover
  separated blobs; separation ratio and AUC.

End-to-end: `bash scripts/run_pipeline.sh configs/smoke.yaml 0` (synthetic data) runs every
step; two runs with the same seed give identical numbers.

## 3. Checks on real data (Medical-MNIST, configuration C, seed 0)

Current code, CPU, `configs/mednist/C.yaml`, seed 0 (`scripts/check_discretisation.py` for the
second table). These are checks of the implementation, not results of the study.

| Check | Value |
|---|---|
| VAE convergence | best validation ELBO at epoch 762 / 800; test MSE 0.0112 |
| Phase-1 σ² vs residual variance | 0.0100 fixed vs 0.0107 measured on the train set |
| Grid machinery alone (`euclidean_graph` − exact Euclidean k-means) | ΔARI = +0.002 (Wilcoxon p = 0.63, 10 subsets) |
| Graph length / optimised geodesic length (50 random pairs, median) | pullback 1.004, standard VAE 1.005, RBF 1.011 |
| Straight line / optimised geodesic (median) | pullback 1.021, standard VAE 1.014, RBF 1.044 |
| Geodesics converged within 300 Adam steps | pullback 74 %, standard VAE 78 %, RBF 82 % |

Refinement of the discretisation (subset 0, 300 points; relative change of the distances,
median / 90th percentile):

| Refinement | Pullback | RBF |
|---|---|---|
| Grid 128 → 256 nodes per axis | 0.33 % / 2.6 % | 0.39 % / 2.5 % |
| Edge sub-segments 2 → 8 | 0.05 % / 0.1 % | 0.12 % / 0.7 % |
| k-means partition after either refinement (ARI with the default) | 1.000 | 1.000 |
| Curves 20 points × 4 sub-points → 40 × 8 (20 pairs) | 0.10 % / 0.3 % | 0.07 % / 0.3 % |
| Graph distance vs finely optimised geodesic (20 pairs) | 1.7 % / 3.9 % | 1.6 % / 4.2 % |

The graph overestimates geodesic lengths by about 1.7 % (the metrication error of a 16-connected
grid alone is at most 2.75 %), and the clustering partitions do not change when the grid or the
edges are refined.

### Ensembles of decoders (configuration A, seed 0)

Training scheme for 10 decoders (validation MSE averaged over the decoders; same data, seed and
architecture; 2 CPU cores):

| VAE | val MSE at 200 / 400 / 800 epochs | time for 800 epochs |
|---|---|---|
| one decoder (A) | 0.0261 / 0.0244 / 0.0246 | 3.6 min |
| 10 decoders, `split` (public code) | 0.0291 / 0.0258 / 0.0248 | 10.3 min |
| 10 decoders, `one` (text of the paper) | 0.0391 at 200, 0.0279 at 1400, 0.0260 at 2200 (stopped) | — |

`split` reaches the reconstruction of a single decoder in the same number of epochs; `one` needs
several times more, hence the default of `A_ens.yaml`. The run A_ens / seed 0 (full M1, M2 with the
solver check on 20 pairs) gives:

| Check | Value |
|---|---|
| Test MSE: mean decoder / each decoder | 0.0246 / 0.0247-0.0248 |
| Disagreement of the decoders on test codes (variance per pixel) | 2.1·10⁻⁴, about 1 % of the residual variance (0.023) |
| Disagreement away from the data (`m1_ensemble_maps`) | up to about 10⁻², but log det G ≈ log det of the mean decoder everywhere |
| Length under G / under the mean decoder (500 pairs, p10 / median / p90) | 1.02 / 1.05 / 1.08 |
| RBF / mean decoder on the same model | 1.05 / 1.10 / 1.20 |
| Code estimator / length under G, 256 points | 7.5 / 14 / 46 |
| Code estimator / length under G, 4096 points | 119 / 227 / 724 |
| Growth of the code estimator from 256 to 4096 points | × 15.4 / 15.9 / 16.4 (× 1 for a length, × 16 if only the disagreement counted) |
| Spearman correlation with the length under G (500 pairs) | mean decoder 0.999, RBF 0.997, latent Euclidean 0.904, code estimator 0.56 (4096 points) |
| Inter- / intra-class median distance | G 2.8, code estimator (4096 points) 1.25 |
| k-means ARI (10 test subsets) | ensemble 0.846, mean decoder 0.847, RBF 0.859, MLP 0.850, latent Euclidean 0.755, pixels 0.797 |
| Graph / optimised geodesic length (20 pairs, median) | mean decoder 1.007, MLP 1.007, RBF 1.009, ensemble G 1.007 (converged 75 / 80 / 100 / 95 %) |
| Time (2 cores) | VAE 10.7 min, variances 1 min, M1 3.3 min, M2 25 min (with the solver check) |

On this model the metric G adds about 5 % to the distances of the mean decoder: the decoders
disagree in their outputs away from the data, not in their Jacobians. The estimator of the public
code is almost entirely made of the disagreement term and only weakly preserves the ordering of
the geodesic distances. These are properties of one model; the stability itself needs the seeds
of `jobs_stability.txt`.

## 4. Approximations and known limitations

1. **Distances used for clustering are graph distances**, not optimised geodesics (exact
   geodesics for every pair would cost about 45 000 curve optimisations per subset). Section 3
   quantifies the gap. Fréchet means are restricted to the nodes of the grid; for d > 2 there
   is no grid and every metric is clustered with k-medoids on a k-NN graph (an adaptation of
   the protocol, to be reported as such).
2. **Curves are discretised.** Lengths are chord sums of φ along piecewise-linear curves (a
   lower bound of the true length, converging with refinement); the energy uses 4 sub-points
   per segment. Not every geodesic converges within 300 iterations: the fraction is reported
   (`m2_geodesic_check.json`, `m4_info.json`).
3. **Statistics.** Paired Wilcoxon tests over the 10 subsets measure the variability for *one*
   trained VAE. Variability between VAEs comes from the seeds (`scripts/aggregate.py`); with 5
   seeds it is coarse.
4. **Choices not specified by the paper**: optimiser and learning rate, phase-1 decoder
   variance, ζ, definition of the F-measure, Riemannian k-means algorithm, number of decoded
   points and definition of the autocorrelation in M4. The learning rate was selected on the
   validation ELBO of C only.
5. **The pixel reference is a reference, not an upper bound**: a metric with variance barriers
   can in principle separate classes better than L2 distances between images.
6. **Pairs of M4** are labelled close / far with the latent Euclidean distance, which is itself
   one of the geometries being compared.
7. **Splits are made at image level**: MedNIST has no patient identifier. Exact duplicates
   (440 images in MedNIST) are never placed in two splits; near-duplicates are not detected.
8. **Not run end to end here**: CIFAR-10 (its download was blocked in the development
   environment; loaders are tested on arrays only) and the SLURM submission (checked with a
   mock `sbatch`; the local parallel runner and the resume logic were run).
9. **Numbers quoted during development** come from single seeds and, before the corrections
   below, from a previous version of the code. Only runs of the current version should be
   reported.
10. **M6 tests the metric G = E_s[J_sᵀJ_s] that Syrota et al. define (Sec. 4, Eq. 14), not the
    energy they minimise** (independent decoders at the two ends of each segment, cross-covariance
    dropped, Eq. 20), whose minimiser depends on the number of points of the curve. The length
    estimator of their public code is computed along the geodesics of G, not along curves
    optimised with their energy: it shows how that estimator behaves, not their exact pipeline.
11. **M6 distances are graph distances** (the solver check of M2 compares them with optimised
    geodesics of G on A_ens, seed 0). Architecture, likelihood and training follow App. D of
    Arvanitidis et al. for both A and A_ens, not the ReLU networks of the ensemble code; their RBF
    baseline (K = 10, σ² ≤ 10, see README) is not reproduced: the comparison is with the RBF of the
    Latent Space Oddity paper as specified there.
12. **Statistics of M6.** All per-pair CVs come from the same models; the t-tests over pairs (as in
    the paper) treat pairs as independent, the seed bootstrap does not, but with 30 seeds it is
    itself approximate. In the paper's table the t statistics are negative and the p-values ≈ 1
    for the alternative "greater"; the sign convention is not stated. M6 reports both one-sided
    p-values and the two-sided one.
13. **Mean NLL on A** (M1): on A / seed 0 the mean test NLL per pixel is much worse than on the
    validation set (MLP −0.41 vs −0.90) while the coverages are the same (90 % interval: 0.927 vs
    0.922): the mean is driven by a heavy tail of r²/σ² (mean standardised squared residual 2.3 vs
    1.4). Report coverage and calibration alongside the mean NLL.

## 5. Corrections made during the review

- The encoder now shares its first layer between mean and variance (App. D); it used two
  separate networks.
- Equation numbers in the documentation (Eq. 9 metric, Eq. 10 precision, Eq. 11 bandwidths).
- L-BFGS always reported "converged"; it now uses a relative gradient criterion.
- The Fréchet-mean refinement used a different objective for the centre than for the curves.
- Graph edges are cut into sub-segments of equal latent length (diagonal, knight and long k-NN /
  MST edges used to be cut like the shortest edges).
- Non-finite values (log det M = −∞) are ignored in the latent maps.
- The MSE-to-log-variance fit and the min-spread bandwidth rule were attributed to the MVA
  reproduction; they come from the authors' public code, which that reproduction copies.
- The M2 step of the cluster scripts was marked done by `m2_summary.csv`, written before the
  ablation, the solver check and the figures; it is now marked by `m2_done.json`, written last.
