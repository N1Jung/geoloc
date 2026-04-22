from typing import NamedTuple
import torch
from models.VSRVPR.vsr.utils import wrap_to_pi


class FHRR:
    def __init__(self, d: int, device: str = "cuda"):
        self.d: int = d
        self.device: str = device

    def get_random_vecs(self, n: int):
        return (0.5 - torch.rand((n, self.d), device=self.device)) * 2 * torch.pi

    def bind(self, *vecs: torch.Tensor, interleave=False) -> torch.Tensor:
        return wrap_to_pi(
            torch.stack(vecs, dim=int(interleave)).sum(dim=int(interleave))
        )

    def bundle(self, *vecs: torch.Tensor) -> torch.Tensor:
        x: torch.Tensor = torch.stack(vecs) if len(vecs) > 1 else vecs[0]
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

    # Reproduzierbare Random-Vektoren (MATLAB rng(0,1,2))
    torch.manual_seed(0)
    grad_dir = vsa.get_random_vecs(8)
    torch.manual_seed(1)
    class_labels = vsa.get_random_vecs(num_classes)
    torch.manual_seed(2)
    grid = vsa.get_random_vecs(nx * ny)

    # Vektorisierte Generierung von hist_cell_enc (ersetzt die Doppel-Schleife)
    # repeat_interleave für die äußere Schleife (ori), repeat für die innere (b)
    # Das bindet jede Klasse mit jeder Richtung in einem Rutsch
    hist_cell_enc = vsa.bind(
        class_labels.repeat(8, 1), grad_dir.repeat_interleave(num_classes, dim=0)
    )

    torch.manual_seed(100)
    base_x = vsa.get_random_vecs(1)
    torch.manual_seed(101)
    base_y = vsa.get_random_vecs(1)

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
