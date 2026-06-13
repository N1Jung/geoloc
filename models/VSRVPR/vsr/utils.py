import torch
from typing import TYPE_CHECKING, Tuple
from functools import lru_cache

if TYPE_CHECKING:
    from fhrr import FHRR, Vocabulary


def wrap_to_pi(x: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    y = torch.remainder(x + torch.pi, 2 * torch.pi) - torch.pi
    mask = (y <= -torch.pi + eps) & (x > 0)
    y = torch.where(mask, torch.pi, y)
    return y


def get_semantic_gradient_histogram(
    segmentation_map: torch.Tensor,
    pixel_list: torch.Tensor,
    params,
    device: str = "cuda",
) -> torch.Tensor:
    num_classes = params["num_classes"]
    height, width = segmentation_map.shape

    x = pixel_list[:, 0]
    y = pixel_list[:, 1]
    valid_mask = (x > 0) & (x < width - 1) & (y > 0) & (y < height - 1)
    x = x[valid_mask]
    y = y[valid_mask]

    grad_stat = torch.zeros(8, num_classes).to(device=device)

    neighbors = [
        (y, x + 1),
        (y + 1, x + 1),
        (y + 1, x),
        (y + 1, x - 1),
        (y, x - 1),
        (y - 1, x - 1),
        (y - 1, x),
        (y - 1, x + 1),
    ]

    background_idx = 255

    for i, (ny, nx) in enumerate(neighbors):
        labels = segmentation_map[ny, nx].flatten().int()  # 0-based
        labels = labels[labels != background_idx]
        hist = torch.bincount(labels, minlength=num_classes).float()
        grad_stat[i] = hist

    return grad_stat


@lru_cache(maxsize=1)
def get_projection_matrix(desc_dim, n_dims, device):
    g = torch.Generator(device=device)
    g.manual_seed(102)

    proj = torch.randn(
        desc_dim,
        n_dims,
        dtype=torch.float32,
        device=device,
        generator=g,
    )

    return torch.linalg.qr(proj.T).Q.T


def preprocess_appearance_features(features, params, device="cuda"):
    desc_dim = features["descriptors"].shape[1]
    PROJECTION_MATRIX = get_projection_matrix(desc_dim, params["nDims"], device)

    descriptor = features["descriptors"].to(device) @ PROJECTION_MATRIX
    descriptor -= descriptor.mean(dim=0, keepdim=True)
    descriptor_fft = torch.fft.fft(descriptor.T)
    return torch.angle(descriptor_fft).T


def encode_local_features(
    vsa: "FHRR",
    keypoints: torch.Tensor,
    appearance_features: torch.Tensor,
    pixel_list: torch.Tensor,
    vocab: "Vocabulary",
    nx_fb: int,
    ny_fb: int,
    height: int,
    width: int,
    device: str = "cuda",
) -> Tuple[torch.Tensor, int]:
    keypoints = keypoints.to(device=device)
    appearance_features = appearance_features.to(device=device)
    pixel_list = pixel_list.to(device=device)

    x_pix = pixel_list[:, 0]
    y_pix = pixel_list[:, 1]
    mask = torch.zeros((height, width), dtype=torch.uint8, device=device)
    mask[y_pix, x_pix] = 1

    y_kp = keypoints[:, 0].long()
    x_kp = keypoints[:, 1].long()
    valid = (y_kp >= 0) & (y_kp < height) & (x_kp >= 0) & (x_kp < width)

    mask_values = torch.zeros_like(valid, dtype=torch.bool)
    mask_values[valid] = mask[y_kp[valid], x_kp[valid]] > 0
    entity_keypoints_indices = torch.nonzero(mask_values, as_tuple=False).squeeze(dim=1)

    x = keypoints[entity_keypoints_indices, 1]
    y = keypoints[entity_keypoints_indices, 0]
    x_scale = 1.0 / (width / nx_fb)
    y_scale = 1.0 / (height / ny_fb)
    x_pos = vsa.encode(vocab.base_x, x.unsqueeze(dim=1), x_scale)
    y_pos = vsa.encode(vocab.base_y, y.unsqueeze(dim=1), y_scale)
    lkp = vsa.bind(
        x_pos, y_pos, appearance_features[entity_keypoints_indices], interleave=True
    )

    return vsa.bundle(lkp)[0], entity_keypoints_indices.shape[0]


def shape_from_simple_grid_encoding(
    vsa: "FHRR",
    pixel_list: torch.Tensor,
    vocab: "Vocabulary",
    nx: int,
    ny: int,
    h: int,
    w: int,
) -> torch.Tensor:
    x_step = w / nx
    y_step = h / ny

    x_idx = torch.floor(pixel_list[:, 0] / x_step).long().clamp(0, nx - 1)
    y_idx = torch.floor(pixel_list[:, 1] / y_step).long().clamp(0, ny - 1)
    linear_idx = y_idx * nx + x_idx

    gcc_flat = (
        torch.bincount(linear_idx, minlength=nx * ny)
        .view((ny, nx))
        .t()
        .flatten()
        .float()
    )
    gcc_flat = gcc_flat / (x_step * y_step)

    return vsa.bundle_complex(vocab.grid_sin, vocab.grid_cos, gcc_flat)
