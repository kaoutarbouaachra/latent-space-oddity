# Latent Space Oddity — Revisited on Medical-MNIST

This repository contains the PyTorch implementation and experimental analysis of:

> G. Arvanitidis, L. K. Hansen and S. Hauberg.
> *Latent Space Oddity: On the Curvature of Deep Generative Models.*
> ICLR 2018. [Paper](https://arxiv.org/abs/1710.11379)

The objective is to reproduce and extend the experimental investigation of the original paper on MedNIST. We retain the proposed Riemannian metric and isotropic RBF variance network, and compare them with alternative latent geometries to isolate the respective contributions of decoder nonlinearity and uncertainty.

## Experiments

| ID | Experiment | Objective 
| --- | --- | ---
| M1 | Variance estimation | Compare MLP and RBF variance networks. 
| M2 | Clustering | Assess the effect of Riemannian distances on clustering. 
| M3 | Metric ablation | Separate the contributions of the decoder mean and uncertainty. 
| M4 | Interpolation | Compare linear and geodesic interpolations. 
| M5 | Sensitivity analysis | Study the influence of RBF hyperparameters and latent dimension.

## Dataset and configurations

MedNIST contains 58,954 grayscale medical images of size 64 × 64, distributed across six classes. The dataset is downloaded automatically from the MONAI release. Images are scaled to [0, 1] and flattened, without resizing or data augmentation.

| Configuration | Classes |
| --- | --- |
| A | Hand, BreastMRI, HeadCT |
| B | AbdomenCT, ChestCT, CXR |
| C | AbdomenCT, ChestCT, HeadCT |
| D | All six classes |

The configurations allow us to compare the method across different combinations of medical image classes. Additional configurations are used to study the effect of network capacity (`A_large`, `C_large`) and training set size (`C_full`). Configuration A is also considered with latent dimensions 2, 5 and 10.

The default split uses 1,000 training, 200 validation and 1,000 test images per class. Splits are fixed across seeds, and exact duplicates are kept out of different splits. Since patient identifiers are unavailable, splits are made at the image level. Labels are not used in VAE training.

## Latent geometries

All four geometries are evaluated using the same encoder and decoder mean within each run. Let $\mu(z)$ and $\sigma(z)$ denote the decoder mean and standard deviation.

| Geometry | Metric tensor |
| --- | --- |
| Euclidean | $I_d$ |
| Deterministic pullback | $J_\mu(z)^\top J_\mu(z)$ |
| MLP | $J_\mu(z)^\top J_\mu(z) + J_{\sigma_{\mathrm{MLP}}}(z)^\top J_{\sigma_{\mathrm{MLP}}}(z)$ |
| RBF | $J_\mu(z)^\top J_\mu(z) + J_{\sigma_{\mathrm{RBF}}}(z)^\top J_{\sigma_{\mathrm{RBF}}}(z)$ |

The RBF geometry corresponds to the construction proposed in the original paper. The deterministic pullback provides a reference without an explicit uncertainty term. Comparing these geometries on a shared latent representation allows us to assess the additional contribution of uncertainty.


## Experimental pipeline

1. **Data preparation (`prepare_data.py`).** Download the dataset and create fixed training, validation and test splits.

2. **VAE training (`train_vae.py`).** Train the encoder and decoder mean with a fixed decoder variance.

3. **Variance estimation (`train_variance.py`).** Freeze the encoder and decoder mean, then fit the MLP and RBF variance networks using the same Gaussian negative log-likelihood.

4. **Evaluation.** Run the variance, clustering, metric ablation, interpolation and sensitivity experiments.

5. **Aggregation (`aggregate.py`).** Summarize the results across independent training seeds.



## Citation

```bibtex
@inproceedings{arvanitidis2018latent,
  title     = {Latent Space Oddity: On the Curvature of Deep Generative Models},
  author    = {Arvanitidis, Georgios and Hansen, Lars Kai and Hauberg, S{\o}ren},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2018}
}
```