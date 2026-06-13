from argparse import ArgumentParser
import os
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from cv.segmentation import load_SAM
from models.SegVLAD.segvlad.utils import (
    combine_mask_with_descriptor,
    compute_ind_matrix,
    generate_adjacency_matrix,
    preprocess_descriptors,
    loadDINONV,
    rerank,
    resize_masks,
)
from models.base import VPRModel, register_model, script
import torchvision.transforms as T
from utils.compute import process_and_save, process_and_save_variable_shape
from vpr.eval import run_vpr_eval
from vpr.vlad import VLAD, compute_cluster_centers


def load_by_id(path, id):
    with h5py.File(path, "r") as f:
        data = np.asarray(f[str(id)]["masks"])
    return data


@register_model("SegVLAD")
class SegVLAD(VPRModel):
    def __init__(self):
        super().__init__()
        self._dino = None

    @property
    def dino(self):
        if not self._dino:
            self._dino = loadDINONV(self.config.get("ckpt_path"), feat_type="backbone")
            self.desc_dim = 768
        return self._dino

    def init_argparse(self, parser: ArgumentParser): ...

    @script("dino")
    def extract_dino(self) -> bool:
        h, w = self.config["height"], self.config["width"]
        h_crop, w_crop = (h // 14) * 14, (w // 14) * 14

        transform_pipeline = T.Compose(
            [
                T.ToTensor(),
                T.Resize((h, w)),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                T.CenterCrop((h_crop, w_crop)),
                T.Lambda(lambda x: x.unsqueeze(0)),
            ]
        )

        ds = self.data.get_dataset()

        def apply_preprocessing_pipeline(batch):
            batch["image"] = [transform_pipeline(img) for img in batch["image"]]
            return batch

        ds.set_transform(apply_preprocessing_pipeline, columns=["image"])

        def compute_descriptor(example):
            x = example["image"]
            x = x.to("cuda")
            return {
                "descriptor": self.dino(x).detach().cpu().numpy(),
            }

        img_shape = (1, 768, h_crop // 14, w_crop // 14)
        for split in ds:
            process_and_save(
                ds[split],
                compute_descriptor,
                f"{os.path.join(self.config['dino_path'], self.data.dataset_name, split)}.h5",
                {"descriptor": {"shape": img_shape, "dtype": np.float32}},
                description="Computung descriptors...",
                chunk_size=1,
            )
        return True

    @script("sam")
    def extract_masks(self) -> bool:
        h, w = self.config["height"], self.config["width"]
        ds = self.data.get_dataset()
        sam = load_SAM("weights/segment-anything/sam_vit_h_4b8939.pth")
        img_shape = (h, w) if not self.config["half_resolution"] else (h // 2, w // 2)
        ds.set_format("numpy", columns=["image"])

        def generate_masks(example):
            inputs = example["image"]
            if self.config["half_resolution"]:
                inputs = cv2.resize(inputs, img_shape[::-1])
            results = sam.generate(inputs)
            masks = np.stack([r["segmentation"] for r in results], axis=0)
            return {"masks": masks}

        for split in ds:
            process_and_save_variable_shape(
                ds[split],
                generate_masks,
                f"{os.path.join(self.config['sam_path'], self.data.dataset_name, split)}.h5",
                description="Computung SAM masks...",
            )
        return True

    @script("segvlad")
    def segvlad_pipeline(self) -> bool:
        ds = self.data.get_dataset()
        cache_dir = (
            Path(self.config["cache_dir"])
            / self.data.dataset_name
            / self.data.database_split_name
        )
        vlad = VLAD(
            self.config["num_clusters"],
            desc_dim=self.config["desc_dim"],
            cache_dir=cache_dir,
        )
        mask_dir = Path(self.config["mask_dir"]) / self.data.dataset_name
        ind_matrix = compute_ind_matrix(self.config)

        def combine(example, idx, split):
            masks = load_by_id(mask_dir / f"{split}.h5", idx)
            split_masks = list(masks)
            adj = torch.from_numpy(generate_adjacency_matrix(split_masks)).to("cuda")
            desc = example["descriptor"]
            desc = desc.reshape(
                1,
                desc.shape[1],
                desc.shape[2] * desc.shape[3],
            )
            desc = torch.nn.functional.normalize(desc, dim=1)
            desc = desc.permute(0, 2, 1)
            res, labels = vlad.generate(desc, return_residuals=True)
            segment_descs = combine_mask_with_descriptor(
                self.config["num_clusters"],
                resize_masks(
                    masks, (self.config["height"], self.config["width"]), ind_matrix
                ),
                res.cuda(),
                labels.cuda(),
                adj,
            )
            descs = []
            segment_ids = []

            for desc in list(segment_descs):
                descs.append(desc.cpu().numpy())
                segment_ids.append(idx)

            return {
                "sequence_id": segment_ids,
                "desc": descs,
            }

        for split in ds:
            map_fn = lambda ex, idx: combine(ex, idx, split)
            ds[split] = ds[split].map(
                map_fn, remove_columns=["descriptor"], with_indices=True
            )

        run_vpr_eval(
            ds,
            self.config.get("k", 10),
            self.config,
            self.data.dataset_name,
            descriptor_dim=self.config["num_clusters"] * self.config["desc_dim"],
            descriptor_name="vlad",
            database_name=self.database_split_name,
            query_name=self.query_split_name,
            save_experiment=True,
            rerank_hook_fn=rerank,
        )

        return True

    @script("kmeans")
    def fit_clusters(self) -> bool:
        ds = self.data.get_dataset()
        cache_dir = (
            Path(self.config["cache_dir"])
            / self.data.dataset_name
            / self.data.database_split_name
        )
        compute_cluster_centers(
            ds[self.data.database_split_name],
            num_clusters=self.config.get("num_clusters", 32),
            cache_dir=cache_dir,
            column="descriptor",
        )
        return True

    @script("eval")
    def run_eval(self) -> bool:
        run_vpr_eval(
            self.data.get_dataset(),
            self.config.get("k", 10),
            self.config,
            self.desc_dim,
            save_experiment=True,
        )
        return True


@register_model("AnyLoc")
class AnyLoc(VPRModel):
    def __init__(self):
        super().__init__()

    def init_argparse(self, parser: ArgumentParser): ...

    @script("anyloc")
    def anyloc_pipeline(self) -> bool:
        pass

    @script("eval")
    def run_eval(self) -> bool:
        cache_dir = (
            Path(self.config["cache_dir"])
            / self.data.dataset_name
            / self.data.database_split_name
        )
        vlad = VLAD(
            self.config["num_clusters"],
            desc_dim=self.config["desc_dim"],
            cache_dir=cache_dir,
        )

        def preprocess(batch):
            desc = batch["descriptor"]
            desc = desc.reshape(
                1,
                desc.shape[1],
                desc.shape[2] * desc.shape[3],
            )
            desc = torch.nn.functional.normalize(desc, dim=1)
            desc = desc.permute(0, 2, 1)
            desc = vlad.generate(desc.cpu().squeeze())
            desc = desc.reshape(1, -1)
            desc = torch.nn.functional.normalize(desc, dim=1)
            return {"vlad": desc.squeeze(0)}

        ds = self.data.get_dataset()
        ds.set_format("torch", columns="descriptor")
        ds = ds.map(preprocess, remove_columns=["descriptor"])

        run_vpr_eval(
            ds,
            self.config.get("k", 10),
            self.config,
            self.data.dataset_name,
            descriptor_dim=self.config["num_clusters"] * self.config["desc_dim"],
            descriptor_name="vlad",
            database_name=self.database_split_name,
            query_name=self.query_split_name,
            save_experiment=True,
        )
        return True
