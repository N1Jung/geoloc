from argparse import Namespace
from itertools import groupby
import numpy as np
import torch
import torch.nn.functional as F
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
    agg_config = {
        "expName": "dnv2_NV",
        "useFC": False,
        "fc_output_dim": 0,
        "nv_pca": None,
        "nv_pca_alt": False,
        "antiburst": False,
        "nv_pca_randinit": False,
        "dim": 768,
        "clusters_num": 64,
        "ab_w": 8,
        "ab_b": 7,
        "ab_p": 1.0,
        "ab_testOnly": False,
        "ab_soft": False,
        "ab_relu": False,
        "ab_inv": False,
        "ab_gen": 0,
        "ab_t": None,
        "ab_kp": None,
        "ab_wOnly": False,
        "ab_fixed": False,
        "ab_allFreezeButAb": False,
        "num_workers": 10,
        "infer_batch_size": 16,
        "device": device,
        "initialize_clusters": False,
        "l2": "none",
        "wpca": False,
    }
    args = Namespace(**agg_config)
    # import ipdb;ipdb.set_trace()
    model = VPRLightningModel(
        backbone_arch="dinov2",
        backbone_config={
            "num_trainable_blocks": 4,
            "return_token": False,
            "norm_layer": True,
        },
        agg_arch="netvlad",
        agg_config=args,
        args=args,
    )

    checkpoint = torch.load(ckpt_path)
    model.load_state_dict(checkpoint["state_dict"])

    model = model.eval()
    model = model.to("cuda:0")
    # import pdb;pdb.set_trace()
    # print(f"Loaded model from {args.resume_train} Successfully!")
    if feat_type == "backbone":
        return model.backbone
    if feat_type == "agg":
        return model.aggregator
    else:
        return model


def generate_adjacency_matrix(masks):
    centers = np.array([np.array(np.nonzero(m)).mean(axis=1)[::-1] for m in masks])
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

    return (
        adj.bool().cpu().numpy()
        if len(centers) <= 3
        else torch.linalg.matrix_power(adj, 3).bool().cpu().numpy()
    )


def generate_adjacency_matrix_batch(batch, column="masks"):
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


def compute_ind_matrix(cfg):
    dh = cfg["height"] // 14
    dw = cfg["width"] // 14
    idx_matrix = np.empty((cfg["height"], cfg["width"], 2)).astype(
        "int32"
    )
    for i in range(cfg["height"]):
        for j in range(cfg["width"]):
            idx_matrix[i, j] = np.array(
                [np.clip(i // 14, 0, dh - 1), np.clip(j // 14, 0, dw - 1)]
            )
    ind_matrix = np.ravel_multi_index(idx_matrix.reshape(-1, 2).T, (dh, dw))
    ind_matrix = torch.tensor(ind_matrix, device="cuda")
    return ind_matrix


def resize_masks(masks, new_shape, ind_matrix):
    mask = torch.from_numpy(masks).to("cuda")
    mask = (
        torch.nn.functional.interpolate(
            mask.float().unsqueeze(0),
            new_shape,
            mode="nearest",
        )
        .squeeze()
        .bool()
        .reshape(len(masks), -1)
    )
    mask_idx = torch.zeros((len(masks), (new_shape[0] // 14) * (new_shape[1] // 14)), device="cuda").bool()
    mask_ind_flat = torch.argwhere(mask)
    mask_idx[mask_ind_flat[:, 0], ind_matrix[mask_ind_flat[:, 1]]] = True
    return mask_idx


def weighted_borda_count(*ranked_lists_with_scores):
    scores = {}
    for ranked_list in ranked_lists_with_scores:
        for index, score in ranked_list:
            if index in scores:
                scores[index] += score
            else:
                scores[index] = score
    sorted_indices = sorted(
        scores.keys(), key=lambda index: scores[index], reverse=True
    )
    return sorted_indices


def rerank(matches, sims, db, query, n=10):
    image_idx_db = np.asarray(db["sequence_id"])
    image_idx_query = np.asarray(query["sequence_id"])
    segment_to_image_map_query = np.split(
        np.arange(len(image_idx_query)),
        np.where(np.diff(image_idx_query) != 0)[0] + 1
    )
    preds = []
    for segment in segment_to_image_map_query:
        match_patch = matches[segment].T.tolist()
        sims_patch = sims[segment].T
        sims_max = np.max(sims)
        sims_min = np.min(sims)
        sims_patch = (sims_patch - sims_min) / (sims_max - sims_min)
        sims_patch = sims_patch.tolist()
        pair_patch = [
            list(zip(image_idx_db[match_patch[k]], sims_patch[k]))
            for k in range(len(sims_patch))
        ]
        match_patch = weighted_borda_count(*pair_patch)
        preds.append(match_patch[:n])
    return preds
