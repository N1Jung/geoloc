from typing import NamedTuple, Optional
import torch
from models.VSRVPR.vsr.utils import wrap_to_pi


class FHRR:
    def __init__(self, d: int, device: str = "cuda"):
        self.d: int = d
        self.device: str = device

    def get_random_vecs(self, n: int, seed: Optional[int] = None):
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(seed)
        return (
            (0.5 - torch.rand((n, self.d), device=self.device, generator=generator))
            * 2
            * torch.pi
        )

    def bind(self, *vecs: torch.Tensor, interleave=False) -> torch.Tensor:
        v = torch.stack(vecs) if interleave else torch.vstack(vecs)
        return wrap_to_pi(v.sum(dim=0))

    def bundle(self, *vecs: torch.Tensor) -> torch.Tensor:
        x: torch.Tensor = torch.vstack(vecs)
        sin = torch.sin(x)
        cos = torch.cos(x)

        if x.ndim > 1:
            sin = sin.sum(dim=0)
            cos = cos.sum(dim=0)

        angle = torch.atan2(sin, cos)
        return angle, sin, cos

    def bundle_complex(
        self, sin: torch.Tensor, cos: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        weights = weights.view(-1, 1)

        sin_sum = (sin * weights).sum(dim=0)
        cos_sum = (cos * weights).sum(dim=0)

        return torch.atan2(sin_sum, cos_sum)

    def encode(
        self, base: torch.Tensor, value: torch.Tensor, scale: float
    ) -> torch.Tensor:
        return wrap_to_pi(base * (value * scale))

    def compute_sim(self, v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
        v1_c = torch.exp(1j * v1)
        v2_c = torch.exp(-1j * v2)
        dot_product = torch.conj(v1_c) @ v2_c.adjoint()
        return dot_product.real / v1.size(dim=1)


class Vocabulary(NamedTuple):
    """Container für die VSA-Basisvektoren und vorberechneten Encodings."""

    grad_dir: torch.Tensor  # (8, d) - Richtungsvektoren
    class_labels: torch.Tensor  # (nc, d) - Klassen-IDs
    grid: torch.Tensor  # (nx*ny, d) - Räumliches Gitter
    grid_sin: torch.Tensor  # (nx*ny, d) - Sinus-Komponente des Gitters
    grid_cos: torch.Tensor  # (nx*ny, d) - Cosinus-Komponente des Gitters

    # Vorgefertigte Kombinationen (Klasse x Richtung)
    hist_cell_enc: torch.Tensor  # (nc*8, d)
    sin_hist_cell_enc: torch.Tensor  # (nc*8, d)
    cos_hist_cell_enc: torch.Tensor  # (nc*8, d)

    # Basis für Koordinaten-Encoding
    base_x: torch.Tensor  # (1, d)
    base_y: torch.Tensor  # (1, d)


def create_vocabulary(vsa: FHRR, params: dict, nx: int, ny: int) -> Vocabulary:
    num_classes = params["num_classes"]

    grad_dir = vsa.get_random_vecs(8, seed=0)
    class_labels = vsa.get_random_vecs(num_classes, seed=1)
    grid = vsa.get_random_vecs(nx * ny, seed=2)

    hist_cell_enc = vsa.bind(
        class_labels.repeat(8, 1), grad_dir.repeat_interleave(num_classes, dim=0)
    )

    base_x = vsa.get_random_vecs(1, seed=100)
    base_y = vsa.get_random_vecs(1, seed=101)

    return Vocabulary(
        grad_dir=grad_dir,
        class_labels=class_labels,
        grid=grid,
        grid_sin=torch.sin(grid),
        grid_cos=torch.cos(grid),
        hist_cell_enc=hist_cell_enc,
        sin_hist_cell_enc=torch.sin(hist_cell_enc),
        cos_hist_cell_enc=torch.cos(hist_cell_enc),
        base_x=base_x,
        base_y=base_y,
    )
