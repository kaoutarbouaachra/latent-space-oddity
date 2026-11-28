"""Latent Space Oddity revisited.

Riemannian geometry of VAE latent spaces (Arvanitidis, Hansen & Hauberg, ICLR 2018)
applied to Medical-MNIST (MedNIST) and CIFAR-10.

Sub-packages
------------
data        datasets, splits and loaders
models      VAE (MLP / conv) and decoder-variance networks (MLP, RBF)
training    phase 1 (encoder + decoder mean) and phase 2 (decoder variance)
geometry    latent manifolds, metric tensors, geodesic solvers, graphs
clustering  Euclidean / Riemannian k-means, k-medoids
evaluation  clustering, variance, separation and interpolation metrics
viz         figures
experiments M1-M5 experiment drivers used by ``scripts/``
"""

__version__ = "0.1.0"
