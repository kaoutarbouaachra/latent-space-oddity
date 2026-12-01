# Latent Space Oddity, revisited on Medical-MNIST and CIFAR-10

PyTorch code for a reproduction and analysis of

> G. Arvanitidis, L. K. Hansen, S. Hauberg. *Latent Space Oddity: on the Curvature of Deep
> Generative Models.* ICLR 2018. [arXiv:1710.11379](https://arxiv.org/abs/1710.11379)

on two datasets the paper does not use: **Medical-MNIST** (MedNIST, 58 954 grey-level
64×64 images, 6 classes) and **CIFAR-10**. The goal is a reliable *baseline*: the original
metric and the original isotropic RBF variance network, no modification of the method.
On top of the reproduction, the code isolates the contribution of each part of the metric.

| | Experiment | Question | Paper reference |
|---|---|---|---|
| M1 | Variance estimation | Does the RBF network give a more meaningful decoder variance than a standard MLP? | Fig. 4, 5 |
| M2 | Clustering | Do Riemannian distances improve k-means? | Table 1, Fig. 6 |
| M3 | Metric ablation | Where does the gain come from: decoder nonlinearity or variance? | ours |
| M4 | Interpolation | Are geodesic interpolations smoother than straight lines? | Fig. 7 |
| M5 | Sensitivity | How robust is the method to K, a, ζ, the latent dimension and the seed? | ours |
| M6 | Stability | Are geodesic distances stable when the model is retrained? Ensemble of decoders vs RBF | Syrota et al. (2024) |

---

## Installation

```bash
git clone <this repo> && cd latent-space-oddity
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # or: pip install -r requirements.txt
pytest -q                        # unit tests, a few seconds on CPU
```

A GPU is used automatically when available (`device: auto`); everything also runs on CPU.

## Data

* **MedNIST** is downloaded automatically into `data/mednist/` from the MONAI release
  (`MedNIST.tar.gz`, md5 `0bc7306e7427e00ad1c5526a6677552d`). Images are checked to be
  64×64 and monochrome, scaled to [0, 1] and flattened (D = 4096). No resizing, no
  augmentation, labels are never used by the VAE loss. MedNIST has no patient identifiers,
  so splits are made at image level; exact duplicate images are never allowed in two splits.
* **CIFAR-10** is downloaded by torchvision into `data/cifar10/` (D = 3072). Train and
  validation images come from the official training set, test images from the official test set.

Per 3-class configuration: 1 000 train, 200 validation and 1 000 test images per class; the
test set is split into 10 disjoint subsets of 100 images per class for clustering. Splits are
written once to `runs/<dataset>/<config>/splits.json` and reused by every seed.

| Config | Medical-MNIST | CIFAR-10 |
|---|---|---|
| A | Hand, BreastMRI, HeadCT (different modalities) | airplane, frog, truck (different backgrounds) |
| B | AbdomenCT, ChestCT, CXR (close anatomy) | automobile, ship, truck (vehicles) |
| C | AbdomenCT, ChestCT, HeadCT (same modality: CT) | cat, deer, dog (similar animals) |
| D | the six classes (optional) | the ten classes (optional) |

The groups are fixed in `configs/` *before* looking at any result. `A_large` / `C_large` use the
same splits with a larger VAE (encoder 256-128, decoder 128-256) to check that the ranking of
the metrics does not depend on the VAE.

**Difficulty of a configuration.** `prepare_data.py` writes `pixel_diagnostic.json`: k-means on
raw pixels over disjoint *train* subsets (no VAE, no test image). On our splits:

| Config | A | B | C | D |
|---|---|---|---|---|
| pixel k-means ARI (train) | 0.78 | 0.43 | 0.46 | 0.69 |

AbdomenCT and ChestCT are merged by k-means even on raw pixels (B, C, D): no geometry built on
L2 distances between images can separate them, so B and C are negative cases. A is the
configuration where a metric has room to show an effect.

**Training-set size.** The default (1 000 train images per class, as the 1 000 digits per class
of the paper) uses 6 600 of the 58 954 MedNIST images per 3-class configuration. MedNIST has
58 514 unique images (346 exact duplicates in AbdomenCT, 93 in HeadCT, 1 in CXR), so at most
7 754 (BreastMRI) to 8 800 (ChestCT, Hand) train images per class remain once 200 validation
and 1 000 test images are set aside. `configs/mednist/C_full.yaml` trains on 8 400 per class
with the same validation / test sizes. Splits are stored per configuration *name*: changing
`data.n_*` requires a new `name` (the code refuses to reuse splits of another size).

## Quick start

```bash
# 1. Smoke test on synthetic 16x16 images (about one minute on CPU)
bash scripts/run_pipeline.sh configs/smoke.yaml 0

# 2. One configuration, one seed
bash scripts/run_pipeline.sh configs/mednist/C.yaml 0

# 3. Medical-MNIST in the recommended order: A and C x 5 seeds, larger VAE on A and C,
#    M5 on A, aggregated tables (OPTIONAL=1 adds B, D and C_full)
bash scripts/run_plan_mednist.sh

# 4. Every configuration of a dataset: A-D x seeds, M5 on A, aggregated tables
bash scripts/run_all.sh mednist "0 1 2 3 4"
bash scripts/run_all.sh cifar10 "0 1 2"

# 5. M6 - stability under retraining (A: one decoder, A_ens: 10 decoders), 30 seeds each
bash scripts/cluster/submit_slurm.sh scripts/cluster/jobs_stability.txt     # or run_local.sh
python scripts/m6_stability.py --configs configs/mednist/A.yaml configs/mednist/A_ens.yaml
```

### On a cluster

A run (one configuration, one seed) is light: 30-40 min on 2 CPU cores (VAE about 5 min,
variances 2-3 min, M1 2 min, M2 and M4 the rest) and about 2.1 GB of peak memory. The cost
comes from the number of runs (22 in the Medical-MNIST plan, 12-15 h one after the other), and the
runs are independent, so the natural parallelism is **one job per run**, a few threads each.

```bash
# job file: one run per line, "<config> <seed> [overrides] [+m5] [-m4] [-m1]"
cat scripts/cluster/jobs_mednist.txt

# SLURM: data + splits once (needs internet the first time), job array, then aggregation
source .venv/bin/activate
PARTITION=cpu CPUS=4 MEM=6G TIME=03:00:00 bash scripts/cluster/submit_slurm.sh

# one machine with many cores: P runs at a time
P=8 THREADS=4 bash scripts/cluster/run_local.sh
```

`run_job.sh` skips the steps that are already done (`RESUME=1`), so a job killed by a time limit
can simply be resubmitted. A job file may name the command run after all its runs
(`#! aggregate: ...`, used by `jobs_stability.txt` for M6; default `aggregate.py`). An A_ens run
(10 decoders) takes about 35 min on 2 cores (VAE 10 min; every decoding evaluates the 10 decoders,
so the graphs of M2 cost about 4 times more than for A). Shared files (splits, data cache,
checkpoints, results) are written atomically, so parallel runs of the same configuration are safe.

Each script takes `--config` plus any number of dot-list overrides, e.g.

```bash
python scripts/train_vae.py --config configs/mednist/A.yaml seed=3 vae.epochs=400
python scripts/m2_m3_clustering.py --config configs/mednist/A.yaml clustering.eval_split=train
python scripts/train_variance.py --config configs/mednist/C.yaml variance.loss=mse_to_mlp_logvar
```

## Pipeline

```
prepare_data ─► train_vae ─► train_variance ─► m1_variance
 (splits)        (phase 1)    (phase 2: MLP     m2_m3_clustering
                              and RBF σ)        m4_interpolation
                                                m5_sensitivity ─► aggregate
```

1. **`train_vae.py`** — phase 1 of the paper (Algorithm 1): encoder (m_φ, s_φ) and decoder
   mean μ_θ with a fixed homoscedastic decoder variance. MLP of Appendix D (encoder 64-32 with
   the first layer shared by the mean and the variance, decoder 32-64, tanh, sigmoid output), prior N(0, I₂), Adam, lr 3·10⁻⁴, batch 128, ≤ 800
   epochs with early stopping on the validation ELBO, L2 10⁻⁵. Checks: loss curves,
   reconstructions, latent scatter, decoder manifold on a 2-D grid, test MSE.
2. **`train_variance.py`** — phase 2, encoder and decoder mean frozen. Fits
   *the same Gaussian NLL* for both variance networks so that the comparison only reflects
   their architecture:
   * standard VAE variance: MLP with softplus output;
   * RBF variance (Sec. 4.1): β(z) = W v(z) + ζ, v_k(z) = exp(−λ_k‖z − c_k‖²), K = 64
     k-means centres, λ_k = ½ (a/|C_k| Σ‖z_j − c_k‖)⁻², a = 2, W ≥ 0.
3. **`m1_variance.py`** — maps on a latent grid of the mean variance (1/D)Σσ², ‖J_σ‖²_F,
   ‖J_μ‖²_F and log √det M; NLL per pixel and calibration (E[r²/σ²], interval coverage,
   reliability curve, Spearman) on held-out images; behaviour on the classes absent from the
   configuration (out-of-distribution images): fraction of OOD images whose variance exceeds
   10× the in-distribution median, and distance to the nearest RBF centre in kernel widths.
4. **`m2_m3_clustering.py`** — Euclidean vs Riemannian k-means on the 10 test subsets for
   four metrics sharing the same encoder and decoder mean:

   | metric | tensor M(z) |
   |---|---|
   | `euclidean` | I |
   | `pullback` | J_μᵀ J_μ |
   | `vae_mlp` | J_μᵀ J_μ + J_σᵀ J_σ (MLP σ) |
   | `rbf` | J_μᵀ J_μ + J_σᵀ J_σ (RBF σ) — the paper |

   References that do not use the VAE: the same k-means on raw pixels (`ref_pixels`) and on
   PCA-50 / PCA-2 fitted on the train set. The effect of a metric is also reported as the
   fraction of the gap between the latent Euclidean geometry and the pixel reference that it
   closes (`m3_gap_closed.csv`; undefined when the pixels do not beat the latent Euclidean).
   Contingency tables of every subset are saved in `m2_contingency.json`.
   Scores: F-measure, pairwise F, ARI, NMI, accuracy after Hungarian matching, time;
   intra/inter-class distance ratio R(M) and distance distributions; paired differences
   between metrics over the same subsets (Δ_geometry = pullback − euclidean,
   Δ_RBF = rbf − pullback, ...) with Wilcoxon tests; a Table-1-like LaTeX row; Fig. 6-like
   partitions with 7-NN decision regions; and a solver check (graph vs optimised geodesic
   lengths, convergence).
5. **`m4_interpolation.py`** — 25 pairs in each of 4 cases (intra/inter-class × close/far),
   straight lines vs geodesics of each metric, decoded with the decoder mean at 20 points.
   Scores: CV of the image steps in the curve's own parametrisation *and* after uniform
   latent re-parametrisation, length of the decoded path (parametrisation-invariant), RBF
   length, consecutive-image correlation, autocorrelation matrices.
6. **`m5_sensitivity.py`** — K ∈ {16, 32, 64, 128}, a ∈ {0.5, 1, 2, 4, 8}, ζ ∈ {10⁻⁶, 10⁻⁴,
   10⁻²} one at a time on a fixed VAE; selection on validation only (label-free NLL). Run on A,
   where the metric has room to matter (the protocol planned C).
   `scripts/run_m5_latent_dims.sh` retrains with d ∈ {5, 10}; seeds via `seed=…`.
7. **`m6_stability.py`** — stability under retraining (protocol of Syrota et al., 2024; see
   below). M2 saves, for every seed, the graph geodesic distance between 500 fixed pairs of test
   images (half intra-, half inter-class) under every metric and the partitions of every
   subset (`m2_pair_distances.npz`); M6 reads all seeds of one or several configurations that
   share their splits and reports the per-pair coefficient of variation across seeds, the
   correlation of the distances and the agreement of the partitions between seeds, and paired
   comparisons between geometries.
8. **`aggregate.py`** — mean over seeds of the subset means, std across seeds (independent
   VAE trainings) and across subsets; LaTeX table.

Outputs of a run live in `runs/<dataset>/<config>/d<dim>_seed<seed>/`:
`checkpoints/`, `logs/` (training histories, logs), `results/` (CSV / JSON / LaTeX) and
`figures/` (PDF + PNG).

## Implementation notes

**One embedding for every metric.** The expected metric of a stochastic generator
f(z) = μ(z) + σ(z) ⊙ ε (Eq. 9, Theorem 1) is the pullback metric of the deterministic map
φ(z) = [μ(z); σ(z)] (plus √ε·z for the optional εI regularisation). Metric tensors
(forward-mode Jacobians), discrete curve energies E = (T/2) Σ‖φ(z_{t+1}) − φ(z_t)‖²,
lengths and graph edge weights are all computed from φ, so the four metrics of the
ablation share a single implementation (`lso/geometry/manifold.py`).

**Geodesics.** The paper solves the geodesic ODE (Eq. 7) with Matlab's `bvp5c`. We follow later
practice instead: a graph shortest path as initialisation (as in Arvanitidis et al.,
AISTATS 2019), then direct minimisation of the discrete curve energy (as in Shao et al., 2018
and the StochMan library). Concretely: Dijkstra on a 128×128 latent
grid with 16-connectivity whose edges are weighted by their Riemannian length, then Adam on
the interior points of a 20-point discrete curve with fixed end points
(`lso/geometry/{graph,geodesics}.py`). Minimising the energy yields constant-speed curves
(L² ≤ 2E with equality at constant speed). `results/m2_geodesic_check.json` reports how far
graph lengths are from optimised ones and the fraction of converged curves.

**Riemannian k-means.** Assignments use geodesic distances; centres are Fréchet means,
searched exactly over the nodes of the latent grid (resolution-limited) using the
point-to-node Dijkstra distances. `lso.geometry.refine_frechet_mean` refines a centre
continuously (envelope theorem on the optimal energy). For d > 2 there is no grid: a k-NN
graph is used and the clustering falls back to k-medoids for **all** metrics, to be reported
as an adaptation of the protocol. The control `euclidean_graph` clusters with the Euclidean
metric but through the same graph machinery (grid Fréchet means in d = 2, k-medoids on the
k-NN graph otherwise). In d = 2 it measures the effect of the discretisation alone; on a k-NN
graph it is an Isomap-like control (paths restricted to the data), which separates "using a
graph" from "using the decoder geometry".

**Smooth networks only.** The metric requires decoder Jacobians: tanh / sigmoid / softplus
everywhere (Remark 1 of the paper), also in the convolutional architecture.

## Stability under retraining: ensembles of decoders (M6)

Syrota, Moreno-Muñoz & Hauberg (2024) replace the RBF variance by an ensemble of S decoders
sharing one encoder (each trained on part of every mini-batch) and define the latent
metric as the expected pullback G(z) = E_s[J_s(z)ᵀJ_s(z)]. Their evidence is a stability test:
the models are retrained with 30 seeds, the geodesic distances between 100 fixed pairs of test
images are recomputed, and the coefficient of variation CV = std/mean of each pair across the
seeds is compared with a one-sided paired t-test (MNIST, FMNIST; d = 2, and d = 50 on MNIST).

`configs/mednist/A_ens.yaml` is A with `model.n_decoders: 10`: same splits, architecture, ELBO,
epochs and variance fits, so the ensemble can be compared both with the RBF of A (their claim) and with
the RBF fitted on the same ensemble models (metric only). The metric `ensemble` is the pullback of
[f_1; …; f_S]/√S, i.e. exactly G; by construction G = J̄ᵀJ̄ + Cov_s(J_s) ⪰ the metric of the
mean decoder (`pullback` of an ensemble model). `scripts/cluster/jobs_stability.txt` runs A and
A_ens with 30 seeds (interleaved; the first 20 lines give 10 seeds each), and M6 reports:

| Output | Content |
|---|---|
| `m6_summary.csv` | per geometry: CV mean / median (intra- and inter-class pairs), CV after dividing each seed's distances by their median, Spearman correlation of the distances between seeds, ARI between the partitions of different seeds |
| `m6_planned.csv` | RBF (A) vs ensemble (A_ens) — the claim; RBF vs ensemble on the same models; mean decoder vs ensemble (what the disagreement term adds); RBF vs pullback; Euclidean vs pullback — paired t-tests in both directions, Wilcoxon, Holm correction, and a **seed bootstrap** of the difference of mean CVs |
| `m6_tests.csv` | the same for every pair of geometries |
| `m6_per_seed.csv` | per seed: median distance, correlation with the other seeds, mean CV without this seed |
| `m6_ensemble_diagnostics.csv` | length under G / length under the mean decoder; the length estimator of the public code (below) / length under G, and its growth with the number of points |

The per-pair CVs are all computed from the same models, so a t-test over pairs treats 100-500
pairs as independent while the randomness that matters comes from the seeds (one atypical seed
moves every CV); the seed bootstrap resamples the seeds instead. The pairs depend only on the
labels of the test split and on `stability.pair_seed`; M6 checks that pairs, images and subsets
are identical in every run it combines.

Differences with the paper, and what we read in its public code
([ensertainty](https://github.com/mustass/ensertainty), commit 5718e7c, Dec. 2024, which may differ
from the version used for the paper):

| Item | Paper (text) | Public code | Here |
|---|---|---|---|
| Ensemble training | one decoder per mini-batch | each mini-batch shared out between the S = 10 decoders (`EnsembleTrainer`, `reshape(latents, (-1, num_decoders, d))`) | as the code (`vae.decoder_sampling: split`), 800 epochs as A; `one` (the text) converged far more slowly (VALIDATION.md) |
| VAE | dense layers, Gaussian likelihood | 512-256-128-64 ReLU MLPs, MSE + 0.05 KL (≈ fixed σ² = 0.025), Adam 5·10⁻⁵, ≤ 500 epochs | App. D of Arvanitidis et al. (64-32 tanh), fixed σ² = 0.01 |
| Energy minimised | E_{θ,θ'}‖f_θ(γ_{t+1}) − f_θ'(γ_t)‖² with independent decoders (cross-covariance dropped, Eq. 20) | the same, one Monte-Carlo draw per point, 256 points, cubic splines | the energy of G (same decoder at both ends of a segment, exact average over the S decoders) |
| Reported distance | "geodesic distance" | `calculate_length`: an independent decoder at each of 4096 points, L = Σ‖f_{s_{t+1}}(γ_{t+1}) − f_{s_t}(γ_t)‖ | length under G; the code estimator is also computed (`stability.mc_points: [256, 4096]`) along the same geodesics |
| RBF baseline | Arvanitidis et al., "mixture of 10 Gaussians" | K = 10, λ_k = ½(α·mean‖z − c_k‖²)⁻² with α = 1, β = W v + 0.1 (σ² ≤ 10), 5 epochs; the geodesic code uses √(W v + c) — the square root of the precision — where σ is expected (`GeodesicsRBF`) | our RBF (K = 64, Eq. 11, ζ = 10⁻⁶, σ = β^{-1/2}), fitted on the same VAEs |
| Pairs, seeds | 100 test pairs, 30 seeds | `pick_pairs`: random test pairs plus pairs of different classes | 500 pairs (half intra-, half inter-class), 30 seeds |

The code estimator matters: two consecutive points use different decoders with probability
1 − 1/S, and each such segment adds the disagreement of two decoders at almost the same point,
which does not shrink with the step. The estimate therefore grows with the number of points and,
at 4096 points, mostly measures the average disagreement of the decoders along the curve — an
average over thousands of random draws, which can be stable across retrainings independently of
the geometry. `m6_ensemble_diagnostics.csv` measures this growth and M6 compares the CVs of both
estimators, so that a stability gain of the ensemble can be attributed to the metric or to the
estimator.

## Choices that differ from, or are not specified by, the paper

| Item | Here | Paper |
|---|---|---|
| Geodesic solver | graph + discrete energy minimisation | BVP solver (`bvp5c`) |
| Fréchet means | exact on a 128×128 grid (d = 2), k-medoids for d > 2 | not specified |
| Evaluation images | held-out test subsets (`clustering.eval_split=train` reproduces the paper's setting) | subsets of the training data |
| F-measure | class-based F (Larsen & Aone), pairwise F also reported | not defined |
| ζ | 10⁻⁶ fixed (`zeta_rule: code` gives the authors' code rule), swept in M5 | "ζ → 0 is a vector of positive constants", value not given |
| W ≥ 0 | W = exp(ω) (scale-free); `parametrization: projected` gives the paper's projected gradient | projected gradient |
| Variance loss | Gaussian NLL for both MLP and RBF (= the ELBO in W with the other networks fixed); `mse_to_mlp_logvar` reproduces the authors' public code | "fitting the RBF network" (Algorithm 1, Sec. 4.1) |
| Phase-1 decoder variance | fixed σ² = 0.01 (`vae.decoder_variance`) | fixed, value not given |
| VAE learning rate | 3·10⁻⁴, chosen on the validation ELBO of C among {8·10⁻⁵, 3·10⁻⁴, 10⁻³} (8·10⁻⁵, from the MVA report, had not converged after 800 epochs) | not given |
| Convolutional VAE (CIFAR-10) | encoder as in Sec. 5.4 / App. D; simpler decoder; RBF variance directly on the pixels | Sec. 5.4: RBF features of size D/2 followed by (de)convolutions; CIFAR-10 not used |

## Relation to the authors' public code

The first author's repository [geometric_ml](https://github.com/georgiosarvanitidis/geometric_ml)
contains Python code for the paper (`python/core/manifolds.py`, class `MlpMeanInvRbfVar`; solvers in
`python/core/geodesics.py`; example `python/example2.py`, synthetic data). Its metric is the same
as ours: M = J_μᵀJ_μ + J_σᵀJ_σ with σ = β^{-1/2} and β = W v(z) + ζ. Its example differs from the
paper's text on several points; the defaults here follow the paper, and
`configs/mednist/C_code.yaml` switches to the code's choices:

| Item | Paper (text) | geometric_ml example | Here (default / option) |
|---|---|---|---|
| Bandwidths | Eq. 11 (mean distance to the centre), a = 2 | smallest per-dimension spread, × 1.25 | `bandwidth_rule: paper` / `code` |
| Number of centres | 64 | 100 (synthetic example) | 64 |
| ζ | "ζ → 0", no value | 1 / (1000 × mean decoder std)² | 10⁻⁶ / `zeta_rule: code` |
| Fitting W | "fitting the RBF network", projected gradient | MSE between log-variances of the RBF and of a standard VAE, Adam + clamp W ≥ 10⁻⁵ | Gaussian NLL / `loss: mse_to_mlp_logvar`, `parametrization: projected` |
| Phase 1 | "keeping σ_ψ fixed" | standard VAE with learned decoder variance | fixed homoscedastic σ² |
| Geodesics | Matlab `bvp5c` | BVP, fixed-point and graph solvers (example: graph) | graph + energy minimisation |

The MVA reproduction (github.com/Clement-W/latent_space_oddity_MVA) copies these files.

See `VALIDATION.md` for what was checked, how, and the known limitations;
`scripts/check_discretisation.py` measures how the distances move when the grid, the edge
sub-segments and the curve discretisation are refined.

## Repository layout

```
configs/                 base.yaml, smoke.yaml, smoke_ens.yaml,
                         mednist/{A,B,C,D,*_large,C_full,C_code,A_ens,C_ens}.yaml, cifar10/{A,B,C,D}.yaml
lso/
  data/                  raw datasets (MedNIST, CIFAR-10, synthetic), splits, tensors
  models/                VAE (MLP / conv), MLP and RBF variance networks
  training/              phase 1 and phase 2 training loops
  geometry/              LatentManifold (metric, energies), geodesic solver, graphs
  clustering/            Euclidean / Riemannian k-means, k-medoids
  evaluation/            clustering, variance, separation, interpolation metrics, statistics
  viz/                   figures
  experiments/           drivers of M1-M6 (called by scripts/)
scripts/                 entry points and shell pipelines
scripts/cluster/         job files (jobs_mednist.txt, jobs_stability.txt), SLURM array submission,
                         local parallel runner
tests/                   unit tests (geometry, models, data, clustering, ensembles and M6)
```

## Citation

```bibtex
@inproceedings{arvanitidis2018latent,
  title     = {Latent Space Oddity: on the Curvature of Deep Generative Models},
  author    = {Arvanitidis, Georgios and Hansen, Lars Kai and Hauberg, S{\o}ren},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2018}
}

@inproceedings{syrota2024decoder,
  title     = {Decoder ensembling for learned latent geometries},
  author    = {Syrota, Stas and Moreno-Mu{\~n}oz, Pablo and Hauberg, S{\o}ren},
  booktitle = {Proceedings of the Geometry-grounded Representation Learning and Generative Modeling Workshop (GRaM)},
  series    = {PMLR},
  volume    = {251},
  pages     = {277--285},
  year      = {2024}
}
```
