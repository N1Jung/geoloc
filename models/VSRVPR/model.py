from argparse import ArgumentParser
import os
from typing import Literal
from models.base import VPRModel, script, register_model
from utils.logging import LOGGER
from .vsr.delf import DELFWrapper


@register_model("vsr")
class VectorSemanticRepresentationsVPR(VPRModel):
    def __init__(
        self, endpoint: Literal["custom_pca", "no_pca", "default"] = "default"
    ):
        super().__init__()
        self._endpoint = endpoint
        self._delf = None

    @property
    def delf(self) -> DELFWrapper:
        if self._delf is None:
            delf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "delf")
            self._delf = DELFWrapper(delf_path)
        return self._delf

    def init_argparse(self, parser: ArgumentParser): ...

    @script("extract")
    def extract_features(self):
        ds = self.data.get_dataset()
        LOGGER.info("Setting dataset format to TensorFlow tensors...")
        ds.set_format(type="tensorflow", columns=["image"])

        LOGGER.info("Extracting DELF features for dataset...")
        ds = ds.map(self.delf)
        LOGGER.info("DELF feature extraction completed.")
        print(ds)
        return ds
