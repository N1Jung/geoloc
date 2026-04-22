# import torch
# from models.SegVLAD.segvlad.utils import (
#     combine_mask_with_descriptor,
#     generate_adjacency_matrix,
#     preprocess_descriptors,
#     loadDINONV,
# )
# from models.base import VPRModel, script
# # from vpr.eval import run_vpr_eval
# import torchvision.transforms as T
# from vpr.vlad import compute_residuals


# class SegVLAD(VPRModel):
#     def __init__(self):
#         super().__init__()
#         self._dino = None

#     @property
#     def dino(self):
#         if not self._vpr_model:
#             self._dino = loadDINONV(self.config.get("ckpt_path"), feat_type="backbone")
#             self.desc_dim = 768
#         return self._dino

#     @script("dino")
#     def extract_dino(self) -> bool:
#         h, w = self.config["height"], self.config["width"]
#         h_crop, w_crop = (h // 14) * 14, (w // 14) * 14

#         transform_pipeline = T.Compose(
#             [
#                 T.ToTensor(),
#                 T.Resize((h, w)),
#                 T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#                 T.CenterCrop((h_crop, w_crop)),
#                 T.Lambda(lambda x: x.unsqueeze(0)),
#             ]
#         )

#         ds = self.data.get_dataset()

#         def apply_preprocessing_pipeline(batch):
#             batch["image"] = [transform_pipeline(img) for img in batch["image"]]
#             return batch

#         ds.set_transform(apply_preprocessing_pipeline, columns=["image"])

#         def compute_descriptor(example):
#             x = example["image"]
#             x = x.to("cuda")
#             return {"descriptor": self.vpr_model(x)}

#         self.data.update_dataset(ds.map(compute_descriptor))
#         self.data.save_dataset(self.config["dino_path"], columns=["descriptor"])
#         return True

#     @script("segvlad")
#     def segvlad_pipeline(self) -> bool:
#         ds = self.data.get_dataset()
#         ds = ds.map(
#             generate_adjacency_matrix,
#             batched=True,
#             batch_size=10,
#             desc="Generating adjecency matrix",
#         )
#         ds.set_transform(preprocess_descriptors, columns=["descriptor"])
#         ds = compute_residuals(
#             ds, "descriptor", self.config["c_centers"], **self.config
#         )
#         ds.set_transform()

#         def combine(example):
#             masks = torch.from_numpy(example["masks"]).to("cuda")
#             res = torch.from_numpy(example["residuals"]).to("cuda")
#             adj = torch.from_numpy(example["adjacency"]).to("cuda")
#             labels = torch.from_numpy(example["labels"]).to("cuda")
#             return {
#                 "desc": combine_mask_with_descriptor(
#                     self.config["num_clusters"], masks, res, labels, adj
#                 )
#             }

#         ds = ds.map(combine, "Calculating SegVLAD descriptor")
#         self.data.update_dataset(ds)
#         self.data.save_dataset(self.config["desc_path"], columns=["desc"])
#         return True

# @script("eval")
# def run_eval(self) -> bool:
#     run_vpr_eval(
#         self.data.get_dataset(),
#         self.config.get("k", 10),
#         self.config,
#         self.desc_dim,
#         save_experiment=True,
#     )
#     return True
