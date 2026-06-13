from argparse import ArgumentParser
import os
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from models.VSRVPR.vsr.entities import encode, get
from models.base import VPRModel, script, register_model
from utils.compute import process_and_save
from utils.logging import LOGGER
from vpr.eval import run_vpr_eval
from .vsr.delf import DELFWrapper
from .vsr.agg import delf_agg
from cv.segmentation import get_segformer_fn, run_prompt_semantic_segmentation
from vpr.vlad import compute_vlad_descriptor


@register_model("VSR")
class VectorSemanticRepresentationsVPR(VPRModel):
    def __init__(
        self, endpoint: Literal["custom_pca", "no_pca", "default"] = "default"
    ):
        super().__init__()
        self._endpoint = endpoint
        self.backbone: Literal["delf", "delf_gld"] = "delf"
        self._delf = None

    @property
    def delf(self) -> DELFWrapper:
        if self._delf is None:
            delf_path = os.path.join("weights", self.backbone)
            self._delf = DELFWrapper(
                delf_path, max_feature_num=self.config["max_features"]
            )
        return self._delf

    def init_argparse(self, parser: ArgumentParser): ...

    @script("extract")
    def extract_features(self) -> bool:
        ds = self.get_dataset()
        self.backbone = self.config["backbone"]

        LOGGER.info("Setting dataset format to TensorFlow tensors...")
        ds.set_format(type="tensorflow", columns=["image"])

        LOGGER.info("Extracting DELF features for dataset...")
        ds = ds.map(self.delf)
        self.update_dataset(ds)

        LOGGER.info("DELF feature extraction completed.")
        self.save_dataset(self.config["delf_path"], ["descriptors", "locations"])

        return True

    @script("segment")
    def extract_masks(self) -> bool:
        ds = self.get_dataset()
        fn = run_prompt_semantic_segmentation(
            "sam3",
            ds,
            self.config["classes"],
        )

        process_and_save(
            ds["database"],
            fn,
            f"{os.path.join(self.config['masks_path'], self.dataset_name, self.database_split_name)}.h5",
            {"mask": {"shape": (480, 640), "dtype": np.uint8}},
            description="Computung segmentation masks...",
        )
        process_and_save(
            ds["queries"],
            fn,
            f"{os.path.join(self.config['masks_path'], self.dataset_name, self.query_split_name)}.h5",
            {"mask": {"shape": (480, 640), "dtype": np.uint8}},
            description="Computung segmentation masks...",
        )

        return True

    @script("encode")
    def compute_vsr_descriptor(self):
        ds = self.get_dataset()
        ds = ds.with_format("torch", columns=["descriptors", "locations", "mask"])
        classes = list(range(self.config["num_classes"]))

        def encode_image(example):
            with torch.no_grad():
                entities = get(example["mask"], classes, self.config, device="cpu")
                res = encode(
                    entities,
                    {
                        "descriptors": example["descriptors"],
                        "keypoints": example["locations"],
                    },
                    self.config,
                    vsa_dim=self.config["nDims"],
                    device="cpu",
                )
                return {"vsr": res.cpu().numpy()}

        ds = ds.map(encode_image)
        self.update_dataset(ds)
        self.save_dataset(self.config["save_path"], ["vsr"])

    @script("eval_delf")
    def run_eval_delf(self):
        ds = self.get_dataset()
        ds = ds.with_format("torch", columns=["descriptors", "locations"])
        if self.config["agg"] == "vlad":
            ds = compute_vlad_descriptor(
                ds,
                "descriptors",
                Path("results")
                / "VSR"
                / "VLAD"
                / self.dataset_name
                / self.database_split_name,
                norm_descs=True,
                desc_dim=self.config["nDims"],
            )
        else:
            ds = ds.map(
                delf_agg[self.config["agg"]],
                batched=True,
                batch_size=32,
            )

        run_vpr_eval(
            ds,
            self.config.get("k", 10),
            self.config,
            self.dataset_name,
            "vlad",
            self.config["nDims"] * 32,
            save_experiment=True,
            database_name=self.database_split_name,
            query_name=self.query_split_name,
        )
        return True

    @script("eval")
    def run_eval(self) -> bool:
        ds = self.get_dataset()

        def preprocess_for_eval(batch):
            v = batch["vsr"]

            cos_v = torch.cos(v)
            sin_v = torch.sin(v)

            transformed = torch.cat([cos_v, sin_v], dim=1)
            transformed = torch.nn.functional.normalize(transformed, p=2, dim=1)

            batch["embedding"] = transformed
            return batch

        num_proc = os.cpu_count()
        ds = ds.map(preprocess_for_eval, batched=True, batch_size=10, num_proc=num_proc)

        run_vpr_eval(
            ds,
            self.config.get("k", 10),
            self.config,
            self.dataset_name,
            "embedding",
            self.config["nDims"] * 2,
            save_experiment=True,
            database_name=self.database_split_name,
            query_name=self.query_split_name,
        )
        return True


@register_model("SAM")
class VSRForExperiments(VPRModel):
    def __init__(
        self, endpoint: Literal["custom_pca", "no_pca", "default"] = "default"
    ):
        super().__init__()
        self._endpoint = endpoint
        self.backbone: Literal["delf", "delf_gld"] = "delf"
        self._delf = None

    @property
    def delf(self) -> DELFWrapper:
        if self._delf is None:
            delf_path = os.path.join("weights", self.backbone)
            self._delf = DELFWrapper(
                delf_path, max_feature_num=self.config["max_features"]
            )
        return self._delf

    def init_argparse(self, parser: ArgumentParser): ...

    @script("extract")
    def extract_features(self) -> bool:
        ds = self.get_dataset()
        self.backbone = self.config["backbone"]

        LOGGER.info("Setting dataset format to TensorFlow tensors...")
        ds.set_format(type="tensorflow", columns=["image"])

        LOGGER.info("Extracting DELF features for dataset...")
        ds = ds.map(self.delf)
        self.update_dataset(ds)

        LOGGER.info("DELF feature extraction completed.")
        self.save_dataset(self.config["delf_path"], ["descriptors", "locations"])

        return True

    @script("sam3")
    def extract_masks_sam(self) -> bool:
        ds = self.get_dataset()
        fn = run_prompt_semantic_segmentation(
            "sam3",
            ds,
            self.config["classes"],
        )

        img_shape = (self.config["height"], self.config["width"])
        process_and_save(
            ds["database"],
            fn,
            f"{os.path.join(self.config['masks_path'], self.dataset_name, self.database_split_name)}.h5",
            {"mask": {"shape": img_shape, "dtype": np.uint8}},
            description="Computung segmentation masks...",
        )
        # process_and_save(
        #     ds["queries"],
        #     fn,
        #     f"{os.path.join(self.config['masks_path'], self.dataset_name, self.query_split_name)}.h5",
        #     {"mask": {"shape": img_shape, "dtype": np.uint8}},
        #     description="Computung segmentation masks...",
        # )

        return True

    @script("segformer")
    def extract_masks_segformer(self) -> bool:
        ds = self.data.get_dataset()
        fn = get_segformer_fn()

        img_shape = (self.config["height"], self.config["width"])
        process_and_save(
            ds["database"],
            fn,
            f"{os.path.join(self.config['masks_path'], self.dataset_name, self.database_split_name)}.h5",
            {"mask": {"shape": img_shape, "dtype": np.uint8}},
            description="Computung segmentation masks...",
        )
        process_and_save(
            ds["queries"],
            fn,
            f"{os.path.join(self.config['masks_path'], self.dataset_name, self.query_split_name)}.h5",
            {"mask": {"shape": img_shape, "dtype": np.uint8}},
            description="Computung segmentation masks...",
        )

        return True

    @script("encode")
    def compute_vsr_descriptor(self):
        ds = self.get_dataset()
        ds = ds.with_format("torch", columns=["descriptors", "locations", "mask"])
        classes = list(range(self.config["num_classes"]))

        def encode_image(example):
            with torch.no_grad():
                entities = get(example["mask"], classes, self.config, device="cpu")
                res = encode(
                    entities,
                    {
                        "descriptors": example["descriptors"],
                        "keypoints": example["locations"],
                    },
                    self.config,
                    vsa_dim=self.config["nDims"],
                    device="cpu",
                )
                return {"vsr": res.cpu().numpy()}

        ds = ds.map(encode_image)
        self.update_dataset(ds)
        self.save_dataset(self.config["save_path"], ["vsr"])

    @script("eval")
    def run_eval(self) -> bool:
        ds = self.get_dataset()

        def preprocess_for_eval(batch):
            v = batch["vsr"]

            cos_v = torch.cos(v)
            sin_v = torch.sin(v)

            transformed = torch.cat([cos_v, sin_v], dim=1)
            transformed = torch.nn.functional.normalize(transformed, p=2, dim=1)

            batch["embedding"] = transformed
            return batch

        num_proc = os.cpu_count()
        ds = ds.map(preprocess_for_eval, batched=True, batch_size=10, num_proc=num_proc)

        run_vpr_eval(
            ds,
            self.config.get("k", 10),
            self.config,
            self.dataset_name,
            "embedding",
            self.config["nDims"] * 2,
            save_experiment=True,
            database_name=self.database_split_name,
            query_name=self.query_split_name,
        )
        return True
