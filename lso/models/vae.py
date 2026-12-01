"""Gaussian VAE (Appendix D of Arvanitidis et al., 2018).

Phase 1 trains the encoder (mean m_phi and std s_phi) and the decoder mean mu_theta while the
decoder variance is a fixed constant (homoscedastic). The heteroscedastic decoder variance
(MLP or RBF) is fitted afterwards, with encoder and decoder mean frozen (``variance.py``).

Only smooth (C^2) activations are used (tanh / sigmoid / softplus): the Riemannian metric
needs well-defined decoder Jacobians (Remark 1 of the paper). Do not swap in ReLUs.
"""
from __future__ import annotations

import math
from typing import Dict, Sequence

import torch
import torch.nn as nn

ACTIVATIONS = {"tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "softplus": nn.Softplus,
               "elu": nn.ELU, "identity": nn.Identity}


def make_mlp(in_dim: int, hidden: Sequence[int], out_dim: int, act: str = "tanh",
             out_act: str = "identity") -> nn.Sequential:
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), ACTIVATIONS[act]()]
        d = h
    layers += [nn.Linear(d, out_dim), ACTIVATIONS[out_act]()]
    return nn.Sequential(*layers)


# --------------------------------------------------------------------------------------
# MLP encoder / decoder (App. D, Sec. 5.1-5.3: encoder 64-32, decoder 32-64, tanh;
# "the mean and the variance functions share the weights of the Layer 1")
# --------------------------------------------------------------------------------------


class MLPEncoder(nn.Module):
    """Gaussian encoder of App. D: the mean m_phi and the standard deviation s_phi share the first
    layer, then have their own remaining layers (s_phi ends with a softplus)."""

    def __init__(self, in_dim: int, latent_dim: int, hidden: Sequence[int] = (64, 32),
                 act: str = "tanh", min_std: float = 1e-4):
        super().__init__()
        hidden = list(hidden)
        self.shared = nn.Sequential(nn.Linear(in_dim, hidden[0]), ACTIVATIONS[act]())
        self.mean_net = make_mlp(hidden[0], hidden[1:], latent_dim, act, "identity")
        self.std_net = make_mlp(hidden[0], hidden[1:], latent_dim, act, "softplus")
        self.min_std = min_std

    def forward(self, x):
        h = self.shared(x)
        return self.mean_net(h), self.std_net(h) + self.min_std


class MLPDecoderMean(nn.Module):
    def __init__(self, latent_dim: int, out_dim: int, hidden: Sequence[int] = (32, 64), act: str = "tanh"):
        super().__init__()
        self.net = make_mlp(latent_dim, hidden, out_dim, act, "sigmoid")

    def forward(self, z):
        return self.net(z)


# --------------------------------------------------------------------------------------
# Convolutional encoder / decoder (inspired by the paper, Sec. 5.4; used for CIFAR-10)
# --------------------------------------------------------------------------------------


class ConvEncoder(nn.Module):
    def __init__(self, image_shape, latent_dim: int, channels: Sequence[int] = (32, 32),
                 hidden: int = 1024, act: str = "tanh", min_std: float = 1e-4):
        super().__init__()
        C, H, W = image_shape
        assert H % 4 == 0 and W % 4 == 0, "conv architecture expects H, W divisible by 4"
        self.image_shape = tuple(image_shape)
        A = ACTIVATIONS[act]
        self.features = nn.Sequential(
            nn.Conv2d(C, channels[0], 3, stride=2, padding=1), A(),
            nn.Conv2d(channels[0], channels[1], 3, stride=2, padding=1), A(),
            nn.Flatten(),
        )
        flat = channels[1] * (H // 4) * (W // 4)
        self.mean_head = nn.Sequential(nn.Linear(flat, hidden), A(), nn.Linear(hidden, latent_dim))
        self.std_head = nn.Sequential(nn.Linear(flat, hidden), A(), nn.Linear(hidden, latent_dim), nn.Softplus())
        self.min_std = min_std

    def forward(self, x):
        h = self.features(x.view(-1, *self.image_shape))
        return self.mean_head(h), self.std_head(h) + self.min_std


class ConvDecoderMean(nn.Module):
    def __init__(self, image_shape, latent_dim: int, channels: Sequence[int] = (32, 32),
                 hidden: int = 1024, act: str = "tanh"):
        super().__init__()
        C, H, W = image_shape
        A = ACTIVATIONS[act]
        self.base = (channels[0], H // 4, W // 4)
        self.fc = nn.Sequential(nn.Linear(latent_dim, hidden), A(),
                                nn.Linear(hidden, channels[0] * (H // 4) * (W // 4)), A())
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(channels[0], channels[1], 4, stride=2, padding=1), A(),
            nn.ConvTranspose2d(channels[1], channels[1], 4, stride=2, padding=1), A(),
            nn.Conv2d(channels[1], C, 3, padding=1), nn.Sigmoid(),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, *self.base)
        return self.deconv(h).flatten(1)


# --------------------------------------------------------------------------------------
# Ensemble of decoders (Syrota, Moreno-Munoz & Hauberg, 2024)
# --------------------------------------------------------------------------------------


class EnsembleDecoder(nn.Module):
    """S randomly initialised decoders sharing one encoder / latent space.

    ``forward`` returns the ensemble mean (used wherever a single image is decoded); ``stacked``
    returns [f_1(z); ...; f_S(z)] / sqrt(S), whose pullback metric is the expected metric
    G(z) = E_s[J_s(z)^T J_s(z)] of the ensemble."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    @property
    def size(self) -> int:
        return len(self.members)

    def forward(self, z):
        return torch.stack([m(z) for m in self.members]).mean(0)

    def stacked(self, z):
        return torch.cat([m(z) for m in self.members], dim=-1) / math.sqrt(len(self.members))

    def disagreement(self, z):
        """Variance of the decoders' outputs around their mean, averaged over the D outputs: (B,)."""
        out = torch.stack([m(z) for m in self.members])
        return out.var(0, unbiased=False).mean(-1)


# --------------------------------------------------------------------------------------
# VAE
# --------------------------------------------------------------------------------------

LOG2PI = math.log(2 * math.pi)


def gaussian_nll(x, mean, var):
    """Per-element Gaussian negative log-likelihood 0.5 [log 2 pi var + (x - mean)^2 / var]."""
    return 0.5 * (LOG2PI + torch.log(var) + (x - mean) ** 2 / var)


class VAE(nn.Module):
    def __init__(self, encoder: nn.Module, decoder_mean: nn.Module, latent_dim: int,
                 decoder_variance: float = 0.01, learn_decoder_variance: bool = False,
                 decoder_sampling: str = "one"):
        super().__init__()
        self.encoder = encoder
        self.decoder_mean = decoder_mean
        self.latent_dim = latent_dim
        self.decoder_sampling = decoder_sampling   # ensembles: "one" | "split" | "all" (see loss)
        self.log_var = nn.Parameter(torch.tensor(math.log(decoder_variance)),
                                    requires_grad=learn_decoder_variance)

    @property
    def decoder_var(self) -> torch.Tensor:
        return self.log_var.exp()

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder_mean(z)

    def forward(self, x):
        m, s = self.encode(x)
        z = m + s * torch.randn_like(s)
        return self.decode(z), m, s

    def loss(self, x, beta_kl: float = 1.0, recon_reduction: str = "sum", n_samples: int = 1) -> Dict[str, torch.Tensor]:
        """Negative ELBO. ``recon_reduction='sum'`` is the exact Gaussian log-likelihood over the
        D pixels; ``'mean'`` divides it by D (changes the reconstruction / KL balance)."""
        m, s = self.encode(x)
        split = False
        if isinstance(self.decoder_mean, EnsembleDecoder):
            # Syrota et al. (2024). Training: "one" (text of the paper) - one decoder, drawn at random,
            # takes the step on each mini-batch; "split" (their public code) - the mini-batch is shared
            # out evenly between the decoders; "all" - every decoder on every image. Evaluation: the
            # reconstruction term is averaged over the decoders.
            if self.decoder_sampling not in ("one", "split", "all"):
                raise ValueError(f"unknown decoder_sampling {self.decoder_sampling}")
            if self.training and self.decoder_sampling == "one":
                decoders = [self.decoder_mean.members[int(torch.randint(self.decoder_mean.size, (1,)))]]
            else:
                decoders = list(self.decoder_mean.members)
                split = self.training and self.decoder_sampling == "split"
        else:
            decoders = [self.decoder_mean]
        recon = 0.0
        mse = 0.0
        for _ in range(n_samples):
            z = m + s * torch.randn_like(s)
            if split:
                owner = torch.randperm(len(x), device=x.device) % len(decoders)
                mu = torch.empty_like(x)
                for k, dec in enumerate(decoders):
                    sel = owner == k
                    if bool(sel.any()):
                        mu[sel] = dec(z[sel])
                mus = [mu]
            else:
                mus = [dec(z) for dec in decoders]
            for mu in mus:
                nll = gaussian_nll(x, mu, self.decoder_var.expand_as(mu)).sum(1)
                recon = recon + nll / (n_samples * len(mus))
                mse = mse + ((x - mu) ** 2).mean(1) / (n_samples * len(mus))
        if recon_reduction == "mean":
            recon = recon / x.shape[1]
        kl = 0.5 * (m ** 2 + s ** 2 - 1.0 - 2.0 * torch.log(s)).sum(1)
        loss = recon + beta_kl * kl
        return {"loss": loss.mean(), "recon": recon.mean(), "kl": kl.mean(), "mse": mse.mean()}


def build_vae(model_cfg, vae_cfg, image_shape) -> VAE:
    D = int(math.prod(image_shape))
    d = int(model_cfg.latent_dim)
    n_dec = int(model_cfg.get("n_decoders", 1))
    if model_cfg.arch == "mlp":
        enc = MLPEncoder(D, d, model_cfg.encoder_hidden, model_cfg.activation, model_cfg.min_encoder_std)
        make_dec = lambda: MLPDecoderMean(d, D, model_cfg.decoder_hidden, model_cfg.activation)  # noqa: E731
    elif model_cfg.arch == "conv":
        enc = ConvEncoder(image_shape, d, model_cfg.conv.channels, model_cfg.conv.hidden,
                          model_cfg.activation, model_cfg.min_encoder_std)
        make_dec = lambda: ConvDecoderMean(image_shape, d, model_cfg.conv.channels,  # noqa: E731
                                           model_cfg.conv.hidden, model_cfg.activation)
    else:
        raise ValueError(f"Unknown architecture {model_cfg.arch}")
    dec = make_dec() if n_dec == 1 else EnsembleDecoder([make_dec() for _ in range(n_dec)])
    return VAE(enc, dec, d, vae_cfg.decoder_variance, vae_cfg.learn_decoder_variance,
               vae_cfg.get("decoder_sampling", "one"))
