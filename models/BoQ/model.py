from argparse import ArgumentParser
from typing import Literal
import torch
import torchvision.transforms as T
from models.base import VPRModel, register_model, script
from utils.logging import LOGGER
from vpr.eval import run_vpr_eval


@register_model("BoQ")
class BagOfQueries(VPRModel):
    def __init__(self, backbone: Literal["resnet50", "dinov2"] = "dinov2"):
        super().__init__()
        self.backbone = backbone
        self.img_size = (322, 322) if self.backbone == "dinov2" else (384, 384)
        self.desc_dim = 12288 if self.backbone == "dinov2" else 16384
        self._vpr_model = None

    def init_argparse(self, parser: ArgumentParser): ...

    @property
    def vpr_model(self):
        if not self._vpr_model:
            self._vpr_model = torch.hub.load(
                "amaralibey/bag-of-queries",
                "get_trained_boq",
                backbone_name=self.backbone,
                output_dim=self.desc_dim,
            )
            self._vpr_model = self._vpr_model.to("cuda")
        return self._vpr_model

    @script("extract")
    def extract_descriptor(self) -> bool:
        transform_pipeline = T.Compose(
            [
                T.ToTensor(),
                T.Resize(
                    self.img_size,
                    interpolation=T.InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

        ds = self.get_dataset()

        def apply_preprocessing_pipeline(batch):
            batch["image"] = [transform_pipeline(img) for img in batch["image"]]
            return batch

        ds.set_transform(apply_preprocessing_pipeline, columns=["image"])

        def compute_descriptor(batch):
            images = batch["image"]
            x = torch.stack(images).to("cuda")

            with torch.no_grad():
                descriptors, _ = self.vpr_model(x)

            return {"descriptor": descriptors.cpu().numpy()}

        LOGGER.info("BoQ feature extraction starts")
        print(ds)
        ds = ds.map(
            compute_descriptor, batched=True, batch_size=self.config["batch_size"]
        )

        ds = ds.with_transform(None)
        self.update_dataset(ds)

        LOGGER.info("BoQ feature extraction completed. Saving results...")

        self.save_dataset(self.config["boq_path"], ["descriptor"])

        return True

    @script("eval")
    def run_eval(self) -> bool:
        run_vpr_eval(
            self.data.get_dataset(),
            self.config.get("k", 10),
            self.config,
            self.dataset_name,
            "descriptor",
            self.desc_dim,
            save_experiment=True,
            database_name=self.database_split_name,
            query_name=self.query_split_name,
        )
        return True
