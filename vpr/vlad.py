from pathlib import Path
from time import time
from typing import Literal, Optional, Tuple, Union
import numpy as np
import torch
from torch.nn import functional as F
from utils.logging import LOGGER
import faiss
import faiss.contrib.torch_utils
from datasets import Dataset, DatasetDict


class VLAD:
    def __init__(
        self,
        num_clusters: int,
        desc_dim: Union[int, None] = None,
        intra_norm: bool = True,
        norm_descs: bool = True,
        vlad_mode: Literal["soft", "hard"] = "hard",
        soft_temp: float = 1.0,
        cache_dir: Optional[str] = None,
        overwrite: bool = False,
        **kwargs,
    ) -> None:
        self.cache_dir = cache_dir
        self.num_clusters = num_clusters
        self.desc_dim = desc_dim
        self.intra_norm = intra_norm
        self.norm_descs = norm_descs
        self.vlad_mode = str(vlad_mode).lower()
        assert self.vlad_mode in ["soft", "hard"], (
            "Cluster assignments needs to be either hard or soft"
        )
        self.soft_temp = soft_temp
        self.is_cached = False
        self.overwrite = overwrite
        self.niter = kwargs.get("niter", 20)
        self.nredo = kwargs.get("nredo", 5)
        self._kmeans = None
        self.c_centers: Optional[torch.Tensor] = self._load()

    @property
    def kmeans(self):
        if self._kmeans is None:
            self._kmeans = faiss.Kmeans(
                d=self.desc_dim,
                k=self.num_clusters,
                niter=self.niter,
                verbose=False,
                nredo=self.nredo,
            )
        return self._kmeans

    def fit(self, descriptor: np.ndarray | torch.Tensor) -> None:
        if self.is_cached and not self.overwrite:
            LOGGER.info(
                f"Loading cached cluster centers from the file at {(Path(self.cache_dir) / 'c_centers.pt').as_uri()}"
            )
            return

        if isinstance(descriptor, np.ndarray):
            descriptor = torch.from_numpy(descriptor).to(torch.float32)

        n_samples = descriptor.shape[0]
        dim = descriptor.shape[1]
        self.desc_dim = self.desc_dim or dim
        if len(descriptor.shape) == 4:
            descriptor = descriptor.permute(0, 2, 3, 1)
            descriptor = descriptor.reshape(-1, dim)
            n_samples = descriptor.shape[0]

        LOGGER.info(
            f"Starting VLAD clustering: Clustering {n_samples:,} descriptors in {dim}D to 32 clusters"
        )

        if self.norm_descs:
            LOGGER.debug("Normalizing training descriptors")
            descriptor = F.normalize(descriptor)

        try:
            start = time()
            self.kmeans.train(descriptor)
            end = time()
            self.c_centers = torch.from_numpy(self.kmeans.centroids)
            LOGGER.info(
                f"Successfully computed VLAD cluster centers. K-Means training finished in {end - start:.2f} seconds"
            )
        except Exception as e:
            LOGGER.error(f"K-Means fitting failed: {e}")
            raise

        if self.cache_dir:
            cache_path = Path(self.cache_dir) / "c_centers.pt"
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.c_centers.detach().cpu(), cache_path)
            LOGGER.info(f"Cluster centers cached at: {cache_path}")

    def generate(
        self,
        descriptor: np.ndarray | torch.Tensor,
        return_residuals=False,
        device: str = "cuda",
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        assert self.kmeans, "Model must be fitted before generating VLAD."
        # assert self.c_centers, "Cluster centers are missing."

        if isinstance(descriptor, np.ndarray):
            descriptor = torch.from_numpy(descriptor).to(torch.float32)

        descriptor = descriptor.to(device=device)
        self.c_centers = self.c_centers.to(device=device)
        n_samples, dim = descriptor.shape
        LOGGER.debug(
            f"Generating {dim}D VLAD descriptors for {n_samples} using {self.vlad_mode} cluster assignments"
        )

        if self.norm_descs:
            descriptor = F.normalize(descriptor)

        residuals = descriptor.unsqueeze(1) - self.c_centers.unsqueeze(0)

        if return_residuals:
            _, labels = self.kmeans.assign(descriptor)
            return residuals.detach().cpu(), torch.from_numpy(labels)

        vlad = (
            self.hard_assign(descriptor, residuals)
            if self.vlad_mode == "hard"
            else self.soft_assign(descriptor, residuals)
        )

        if self.intra_norm:
            vlad = F.normalize(vlad, dim=1)

        vlad = F.normalize(vlad, dim=0)

        LOGGER.debug(f"VLAD generation complete. Final vector shape: {vlad.shape}")

        return vlad.detach().cpu()

    def hard_assign(
        self, descriptor: torch.Tensor, residuals: torch.Tensor
    ) -> torch.Tensor:
        _, labels = self.kmeans.assign(descriptor.cpu())
        one_hot_labels = F.one_hot(
            torch.from_numpy(labels).to("cuda"), num_classes=self.num_clusters
        ).to(residuals.dtype)
        return torch.einsum("qc,qcd->cd", one_hot_labels, residuals)

    def soft_assign(
        self, descriptor: torch.Tensor, residuals: torch.Tensor
    ) -> torch.Tensor:
        cos_sims = F.cosine_similarity(
            descriptor.unsqueeze(1), self.c_centers.unsqueeze(0), dim=2
        )
        soft_assign = F.softmax(self.soft_temp * cos_sims, dim=1)
        return torch.einsum("qc,qcd->cd", soft_assign, residuals)

    def _load(self) -> Optional[torch.Tensor]:
        cache_path = Path(self.cache_dir) / "c_centers.pt"
        if cache_path.exists():
            self.is_cached = True
            clusters = torch.load(cache_path)
            self.kmeans.centroids = clusters
            return clusters
        return None


def compute_cluster_centers(
    dataset: Dataset, num_clusters: int = 32, column: str = "descriptors", **kwargs
) -> VLAD:
    def normalize_batch(batch):
        batch[column] = F.normalize(batch[column])
        return batch

    apply_norm = kwargs.get("apply_norm", False)
    dataset.set_format(type="torch", columns=[column])
    if apply_norm:
        dataset = dataset.map(
            normalize_batch,
            batched=True,
            batch_size=1000,
            desc="Normalizing descriptors",
        )

    model = VLAD(num_clusters=num_clusters, **kwargs)
    LOGGER.info(
        "Sampling descriptors from the database and loading them into memory for processing. This may take a few seconds..."
    )
    inputs = dataset.shuffle()[:100][column]
    inputs = inputs.squeeze(1)
    model.fit(inputs)

    return model


def compute_residuals(
    dataset: Dataset | DatasetDict,
    column: str,
    centroids_path: str,
    **kwargs,
) -> Dataset | DatasetDict:
    dataset.set_format(type="torch", columns=[column])
    model = compute_cluster_centers(
        dataset, column=column, cache_dir=centroids_path, **kwargs
    )

    def calc(example):
        res, labels = model.generate(example[column], return_residuals=True)
        return {"residuals": res.numpy(), "labels": labels.numpy()}

    return dataset.map(calc, remove_columns=[column], desc="Computing residuals")


def compute_vlad_descriptor(
    dataset: Dataset | DatasetDict,
    column: str,
    centroids_path: str,
    **kwargs,
) -> Dataset | DatasetDict:
    dataset.set_format(type="torch", columns=[column])
    model = compute_cluster_centers(
        dataset if isinstance(dataset, Dataset) else dataset["database"],
        column=column,
        cache_dir=centroids_path,
        **kwargs,
    )

    def compute(example):
        return {"vlad": model.generate(example[column]).numpy().flatten()}

    return dataset.map(compute, remove_columns=[column], desc="Computing vlad")


if __name__ == "__main__":
    labels = torch.randint(0, 5, (30,), device="cuda")
    desc = torch.rand((30, 5, 10), device="cuda")
    print(F.one_hot(labels, num_classes=5).shape)
    print(desc.shape)
    vlad_vec = torch.einsum(
        "qc,qcd->cd", F.one_hot(labels, num_classes=5).to(desc.dtype), desc
    )
    vlad_vec = F.normalize(vlad_vec, dim=1).flatten()
    un_vlad = torch.zeros(50)

    used_clusters = set(labels.cpu().numpy())
    for k in used_clusters:
        cd_sum = desc[labels == k, k].sum(dim=0)
        cd_sum = F.normalize(cd_sum, dim=0)
        un_vlad[k * 10 : (k + 1) * 10] = cd_sum
    print(un_vlad)
    print(vlad_vec)
    print((un_vlad.round(decimals=3) == vlad_vec.cpu().round(decimals=3)).all())
