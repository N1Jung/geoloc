from argparse import Namespace
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from vpr.lightning import VPRLightningModel
from scipy.spatial import Delaunay


def preprocess_descriptors(example):
    x = example["descriptor"]
    x = torch.from_numpy(x)

    if x.dim() == 3:
        x = x.unsqueeze(0)

    x = x.flatten(2)  # (B, D, H*W)
    x = F.normalize(x, dim=1)  # normalize descriptors
    x = x.permute(0, 2, 1)  # (B, N, D)

    return {"descriptor": x.numpy()}


def preprocess_masks(example):
    x = example["descriptor"]
    x = torch.from_numpy(x)

    if x.dim() == 3:
        x = x.unsqueeze(0)

    x = x.flatten(2)  # (B, D, H*W)
    x = F.normalize(x, dim=1)  # normalize descriptors
    x = x.permute(0, 2, 1)  # (B, N, D)

    return {"descriptor": x.numpy()}


def normalizeFeat(rfts):
    rfts = np.array(rfts).reshape([len(rfts), -1])
    rfts /= np.linalg.norm(rfts, axis=1)[:, None]
    return rfts


def loadDINONV(ckpt_path, device="cuda:0", feat_type="agg"):
    with open("configs/models/dinonv.yaml", "r") as file:
        agg_config = yaml.safe_load(file)

    args = Namespace(**agg_config)
    model = VPRLightningModel(
        backbone_arch="dinov2",
        backbone_config={
            "num_trainable_blocks": 4,
            "return_token": False,
            "norm_layer": True,
            "model_name": "dinov2_vitb14",
        },
        agg_arch="netvlad",
        agg_config=args,
        args=args,
    )

    checkpoint = torch.load(ckpt_path)
    model.load_state_dict(checkpoint["state_dict"])

    model = model.eval()
    model = model.to("cuda:0")
    if feat_type == "backbone":
        return model.backbone
    if feat_type == "agg":
        return model.aggregator
    else:
        return model


def generate_adjacency_matrix(batch, column="masks"):
    adj_out = []

    for masks in batch[column]:
        centers = np.array(
            [np.array(np.nonzero(m)).mean(axis=1)[::-1] for m in masks["masks"]]
        )
        num_centers = len(centers)
        adj = torch.zeros((num_centers, num_centers)).to("cuda")

        if num_centers > 3:
            tri = Delaunay(centers)

            for v in range(num_centers):
                neighbors = np.unique(tri.simplices[np.any(tri.simplices == v, axis=1)])
                adj[v, neighbors] = 1
                adj[v, v] = 1
        else:
            nbr_list = [0, 1] if num_centers > 1 else [0]
            for v in range(num_centers):
                adj[v][nbr_list] = 1

        adj_out.append(
            adj.bool().cpu().numpy()
            if len(centers) <= 3
            else torch.linalg.matrix_power(adj, 3).bool().cpu().numpy()
        )

    return {"adjacency": adj_out}


def combine_mask_with_descriptor(
    num_cluster, masks, residuals, cluster_labels, adjMat, device="cuda"
):
    vlads = []

    for li in range(num_cluster):
        inds_li = torch.where(cluster_labels == li)[0].to(device)
        masks_nbrAgg = adjMat @ masks[:, inds_li]
        vlad = masks_nbrAgg.bool().to(masks.dtype) @ residuals[inds_li, :]
        vlad = F.normalize(vlad, dim=1)
        vlads.append(vlad)
    vlads = torch.stack(vlads).permute(1, 0, 2).reshape(len(masks), -1)
    vlads = F.normalize(vlads, dim=1)

    return vlads
