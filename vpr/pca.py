from time import time
import faiss
import torch
import faiss.contrib.torch_utils
from pathlib import Path
from typing import Optional
from utils.logging import LOGGER
from datasets import Dataset


class PCA:
    def __init__(
        self,
        target_dim: int,
        use_whitening: bool = False,
        use_random_rotation: bool = False,
        model_path: Optional[str] = None,
        overwrite: bool = False,
    ):
        self.target_dim: int = target_dim
        self.use_whitening: bool = use_whitening
        self.use_random_rotation: bool = use_random_rotation
        self.pca: Optional[faiss.PCAMatrix] = None
        self.model_path: Optional[str] = model_path
        self.overwrite: bool = overwrite

    def fit(self, x: torch.Tensor):
        if self.pca and not self.overwrite:
            return
        x = x.cpu()
        num_samples, d_in = x.shape
        self.pca = faiss.PCAMatrix(
            d_in, self.target_dim, self.use_whitening * -0.5, self.use_random_rotation
        )
        LOGGER.info(
            f"Fitting PCA model with dataset of {num_samples} samples with an input dimensionality of {d_in}, "
            f"using a target dimension of {self.target_dim} and whitening parameter set to {self.white}"
        )
        start = time()
        self.pca.train(x)
        end = time()
        LOGGER.info(
            f"PCA fitting completed. PCA training finished in {end - start:.2f} seconds"
        )
        if self.model_path:
            path = Path(self.model_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_VectorTransform(self.pca, str(path))
            LOGGER.info(f"PCA model saved under: {path}")

    def generate(self, x: torch.Tensor, device="cuda") -> torch.Tensor:
        if self.pca is None:
            raise RuntimeError("PCA has to be trained using fit() first.")

        return torch.from_numpy(self.pca.apply_py(x)).to(device=device)

    def load(self, load_path: str):
        self.pca = faiss.read_VectorTransform(load_path)
        LOGGER.info(f"PCA model loaded from: {load_path}")


def get_trained_pca_model(
    dataset: Dataset,
    column: str = "descriptors",
    pca_dim: int = 1024,
    use_whitening: bool = True,
    **kwargs,
) -> PCA:
    dataset.set_format(type="torch", columns=[column])
    pca_model = PCA(target_dim=pca_dim, use_whitening=use_whitening, **kwargs)
    pca_model.fit(dataset[column][:])
    return pca_dim


def compute_reduced_dim_descriptor(
    dataset: Dataset, column: str = "descriptors", **kwargs
) -> Dataset:
    dataset.set_format(type="torch", columns=[column])
    pca_model = get_trained_pca_model(dataset, column, **kwargs)
    return dataset.map(
        lambda example: {"pca": pca_model.generate(example[column])},
        remove_columns=[column],
    )
