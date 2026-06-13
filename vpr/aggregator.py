import inspect
import os

import numpy as np
from torch import nn
import torch
import torch.nn.functional as F


_AGGREGATOR_REGISTRY = {}


def register_aggregator(name: str):
    def wrapper(cls):
        _AGGREGATOR_REGISTRY[name] = cls
        return cls

    return wrapper


class GeM(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return F.avg_pool2d(
            x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))
        ).pow(1.0 / self.p)


@register_aggregator("gem")
class GeMPool(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        x = F.avg_pool2d(
            x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))
        ).pow(1.0 / self.p)
        x = x.flatten(1)
        return F.normalize(x, p=2, dim=1)


@register_aggregator("cosplace")
class CosPlace(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.gem = GeM()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        x = F.normalize(x, p=2, dim=1)
        x = self.gem(x)
        x = x.flatten(1)
        x = self.fc(x)
        x = F.normalize(x, p=2, dim=1)
        return x


@register_aggregator("convap")
class ConvAP(nn.Module):
    def __init__(self, in_channels, out_channels=512, s1=2, s2=2):
        super(ConvAP, self).__init__()
        self.channel_pool = nn.Conv2d(
            in_channels=in_channels, out_channels=out_channels, kernel_size=1, bias=True
        )
        self.AAP = nn.AdaptiveAvgPool2d((s1, s2))

    def forward(self, x):
        x = self.channel_pool(x)
        x = self.AAP(x)
        x = F.normalize(x.flatten(1), p=2, dim=1)
        return x


class FeatureMixerLayer(nn.Module):
    def __init__(self, in_dim, mlp_ratio=1):
        super().__init__()
        self.mix = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, int(in_dim * mlp_ratio)),
            nn.ReLU(),
            nn.Linear(int(in_dim * mlp_ratio), in_dim),
        )

        for m in self.modules():
            if isinstance(m, (nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return x + self.mix(x)


@register_aggregator("mixvpr")
class MixVPR(nn.Module):
    def __init__(
        self,
        in_channels=1024,
        in_h=20,
        in_w=20,
        out_channels=512,
        mix_depth=1,
        mlp_ratio=1,
        out_rows=4,
    ) -> None:
        super().__init__()

        self.in_h = in_h  # height of input feature maps
        self.in_w = in_w  # width of input feature maps
        self.in_channels = in_channels  # depth of input feature maps

        self.out_channels = out_channels  # depth wise projection dimension
        self.out_rows = out_rows  # row wise projection dimesion

        self.mix_depth = mix_depth  # L the number of stacked FeatureMixers
        self.mlp_ratio = (
            mlp_ratio  # ratio of the mid projection layer in the mixer block
        )

        hw = in_h * in_w
        self.mix = nn.Sequential(
            *[
                FeatureMixerLayer(in_dim=hw, mlp_ratio=mlp_ratio)
                for _ in range(self.mix_depth)
            ]
        )
        self.channel_proj = nn.Linear(in_channels, out_channels)
        self.row_proj = nn.Linear(hw, out_rows)

    def forward(self, x):
        x = x.flatten(2)
        x = self.mix(x)
        x = x.permute(0, 2, 1)
        x = self.channel_proj(x)
        x = x.permute(0, 2, 1)
        x = self.row_proj(x)
        x = F.normalize(x.flatten(1), p=2, dim=-1)
        return x


def log_sinkhorn_iterations(
    Z: torch.Tensor, log_mu: torch.Tensor, log_nu: torch.Tensor, iters: int
) -> torch.Tensor:
    u, v = torch.zeros_like(log_mu), torch.zeros_like(log_nu)
    for _ in range(iters):
        u = log_mu - torch.logsumexp(Z + v.unsqueeze(1), dim=2)
        v = log_nu - torch.logsumexp(Z + u.unsqueeze(2), dim=1)
    return Z + u.unsqueeze(2) + v.unsqueeze(1)


def log_optimal_transport(
    scores: torch.Tensor, alpha: torch.Tensor, iters: int
) -> torch.Tensor:
    b, m, n = scores.shape
    one = scores.new_tensor(1)
    ms, ns, bs = (m * one).to(scores), (n * one).to(scores), ((n - m) * one).to(scores)

    bins = alpha.expand(b, 1, n)
    alpha = alpha.expand(b, 1, 1)

    couplings = torch.cat([scores, bins], 1)

    norm = -(ms + ns).log()
    log_mu = torch.cat([norm.expand(m), bs.log()[None] + norm])
    log_nu = norm.expand(n)
    log_mu, log_nu = log_mu[None].expand(b, -1), log_nu[None].expand(b, -1)

    Z = log_sinkhorn_iterations(couplings, log_mu, log_nu, iters)
    Z = Z - norm
    return Z


@register_aggregator("salad")
class SALAD(nn.Module):
    def __init__(
        self,
        num_channels=1536,
        num_clusters=64,
        cluster_dim=128,
        token_dim=256,
        dropout=0.3,
        expName="exp",
        reduce_feature_dims=True,
        reduce_token_dims=True,
        args=None,
    ) -> None:
        super().__init__()

        self.expName = expName

        self.num_channels = num_channels
        self.num_clusters = num_clusters
        self.cluster_dim = cluster_dim
        self.token_dim = token_dim
        self.reduce_feature_dims = reduce_feature_dims
        self.reduce_token_dims = reduce_token_dims
        self.args = args

        if dropout > 0:
            dropout = nn.Dropout(dropout)
        else:
            dropout = nn.Identity()

        if self.reduce_token_dims:
            self.token_features = nn.Sequential(
                nn.Linear(self.num_channels, 512),
                nn.ReLU(),
                nn.Linear(512, self.token_dim),
            )
        if self.reduce_feature_dims:
            self.cluster_features = nn.Sequential(
                nn.Conv2d(self.num_channels, 512, 1),
                dropout,
                nn.ReLU(),
                nn.Conv2d(512, self.cluster_dim, 1),
            )
        self.score = nn.Sequential(
            nn.Conv2d(self.num_channels, 512, 1),
            dropout,
            nn.ReLU(),
            nn.Conv2d(512, self.num_clusters, 1),
        )

        self.dust_bin = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, labels=None, dirPath=None):
        x, t = x
        if self.reduce_feature_dims:
            f = self.cluster_features(x).flatten(2)
        else:
            f = x.flatten(2)
        N, D, H, W = x.shape[:]
        p = self.score(x).flatten(2)
        if self.reduce_token_dims:
            t = self.token_features(t)

        p = log_optimal_transport(p, self.dust_bin, 3)
        p = torch.exp(p)
        p = p[:, :-1, :]
        if self.args.storeSOTL:
            p_otl = p.clone()

        p = p.unsqueeze(1).repeat(1, self.cluster_dim, 1, 1)
        f = f.unsqueeze(2).repeat(1, 1, self.num_clusters, 1)

        if self.reduce_token_dims:
            v = torch.cat(
                [
                    nn.functional.normalize(t, p=2, dim=-1),
                    nn.functional.normalize((f * p).sum(dim=-1), p=2, dim=1).flatten(1),
                ],
                dim=-1,
            )
            v = nn.functional.normalize(v, p=2, dim=-1)
        else:
            v = nn.functional.normalize((f * p).sum(dim=-1), p=2, dim=1).flatten(1)
        if self.args.storeSOTL:
            os.makedirs(dirPath, exist_ok=True)
            results = {}
            for i in range(N):
                image_id = labels[i].item()
                file_path = os.path.join(dirPath, f"{image_id}.npz")
                if not os.path.exists(file_path):
                    results = {
                        "soft_assign_adj": p_otl[i].cpu().numpy(),
                        "vlad": v[i].cpu().numpy(),
                    }
                    np.savez(file_path, **results)
        return v


def get_aggregator(name: str, **kwargs):
    agg = None
    if name == "netvlad":
        from vpr.netvlad import NetVLAD

        agg = NetVLAD
    elif name not in _AGGREGATOR_REGISTRY:
        raise ValueError(f"Aggregator {name} is not registered")
    else:
        agg = _AGGREGATOR_REGISTRY[name]

    signature = inspect.signature(agg.__init__)
    required_params = [
        p.name
        for p in signature.parameters.values()
        if p.name != "self" and p.default is inspect.Parameter.empty
    ]
    missing = [p for p in required_params if p not in kwargs]

    if missing:
        raise TypeError(f"Missing arguments for {name}: {', '.join(missing)}")

    return agg(**kwargs)


if __name__ == "__main__":
    print(get_aggregator("gem"))
