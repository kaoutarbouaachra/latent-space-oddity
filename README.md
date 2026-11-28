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

The groups are fixed in `configs/` *before* looking at any result.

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

# 3. Everything for a dataset: A-D x 5 seeds, M5 on C, aggregated tables
bash scripts/run_all.sh mednist "0 1 2 3 4"
bash scripts/run_all.sh cifar10 "0 1 2"
```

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
   mean μ_θ with a fixed homoscedastic decoder variance. MLP of Appendix D (encoder 64-32,
   decoder 32-64, tanh, sigmoid output), prior N(0, I₂), Adam, lr 8·10⁻⁵, batch 128, ≤ 800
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
   configuration (out-of-distribution images).
4. **`m2_m3_clustering.py`** — Euclidean vs Riemannian k-means on the 10 test subsets for
   four metrics sharing the same encoder and decoder mean:

   | metric | tensor M(z) |
   |---|---|
   | `euclidean` | I |
   | `pullback` | J_μᵀ J_μ |
   | `vae_mlp` | J_μᵀ J_μ + J_σᵀ J_σ (MLP σ) |
   | `rbf` | J_μᵀ J_μ + J_σᵀ J_σ (RBF σ) — the paper |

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
   10⁻²} one at a time on a fixed VAE; selection on validation only (label-free NLL).
   `scripts/run_m5_latent_dims.sh` retrains with d ∈ {5, 10}; seeds via `seed=…`.
7. **`aggregate.py`** — mean over seeds of the subset means, std across seeds (independent
   VAE trainings) and across subsets; LaTeX table.

Outputs of a run live in `runs/<dataset>/<config>/d<dim>_seed<seed>/`:
`checkpoints/`, `logs/` (training histories, logs), `results/` (CSV / JSON / LaTeX) and
`figures/` (PDF + PNG).

## Implementation notes

**One embedding for every metric.** The expected metric of a stochastic generator
f(z) = μ(z) + σ(z) ⊙ ε (Eq. 10) is the pullback metric of the deterministic map
φ(z) = [μ(z); σ(z)] (plus √ε·z for the optional εI regularisation). Metric tensors
(forward-mode Jacobians), discrete curve energies E = (T/2) Σ‖φ(z_{t+1}) − φ(z_t)‖²,
lengths and graph edge weights are all computed from φ, so the four metrics of the
ablation share a single implementation (`lso/geometry/manifold.py`).

**Geodesics.** The paper solves the geodesic ODE with Matlab's `bvp5c`. We follow the later
practice of the same group (graph initialisation + curve-energy minimisation, as in
Arvanitidis et al., AISTATS 2019 and the StochMan library): Dijkstra on a 128×128 latent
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

## Choices that differ from, or are not specified by, the paper

| Item | Here | Paper |
|---|---|---|
| Geodesic solver | graph + discrete energy minimisation | BVP solver (`bvp5c`) |
| Fréchet means | exact on a 128×128 grid (d = 2), k-medoids for d > 2 | not specified |
| Evaluation images | held-out test subsets (`clustering.eval_split=train` reproduces the paper's setting) | subsets of the training data |
| F-measure | class-based F (Larsen & Aone), pairwise F also reported | not defined |
| ζ | 10⁻⁶ (as in the MVA reproduction), swept in M5 | "positive constants", value not given |
| W ≥ 0 | W = exp(ω) (scale-free); `parametrization: projected` gives the paper's projected gradient | projected gradient |
| Variance loss | Gaussian NLL for both MLP and RBF; `mse_to_mlp_logvar` reproduces the MVA protocol | maximum likelihood |
| Phase-1 decoder variance | fixed σ² = 0.01 (`vae.decoder_variance`) | fixed, value not given |
| CIFAR-10 architecture | small convolutional VAE (smooth activations) | not used in the paper |

## Repository layout

```
configs/                 base.yaml, smoke.yaml, mednist/{A,B,C,D}.yaml, cifar10/{A,B,C,D}.yaml
lso/
  data/                  raw datasets (MedNIST, CIFAR-10, synthetic), splits, tensors
  models/                VAE (MLP / conv), MLP and RBF variance networks
  training/              phase 1 and phase 2 training loops
  geometry/              LatentManifold (metric, energies), geodesic solver, graphs
  clustering/            Euclidean / Riemannian k-means, k-medoids
  evaluation/            clustering, variance, separation, interpolation metrics, statistics
  viz/                   figures
  experiments/           drivers of M1-M5 (called by scripts/)
scripts/                 entry points and shell pipelines
tests/                   unit tests (geometry, models, data, clustering)
```

## Citation

```bibtex
@inproceedings{arvanitidis2018latent,
  title     = {Latent Space Oddity: on the Curvature of Deep Generative Models},
  author    = {Arvanitidis, Georgios and Hansen, Lars Kai and Hauberg, S{\o}ren},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2018}
}
```
