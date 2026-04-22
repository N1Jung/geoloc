import os
from utils.config import DATASET_ROOT
from vpr_datasets.base import register_dataset, BaseDatasetProvider
from argparse import ArgumentParser


@register_dataset("SFUMountain")
class SFUMountainDatasetProvider(BaseDatasetProvider):
    def __init__(self, dataset_root=None):
        super().__init__("", "", None)
        self.dataset_root = dataset_root or DATASET_ROOT

    def init_argparse(self, parser: ArgumentParser):
        parser.add_argument("--db", help="Defines the dataset split used as database")
        parser.add_argument("--q", help="Defines the dataset split used as query")
        args, _ = parser.parse_known_args()
        self.database_path = os.path.join(
            self.dataset_root, "SFUMountain", "data", args.db
        )
        self.query_path = os.path.join(self.dataset_root, "SFUMountain", "data", args.q)
