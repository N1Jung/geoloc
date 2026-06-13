import numpy as np
import pickle
from sklearn.neighbors import NearestNeighbors


def get_gt(
    dataset,
    cfg,
    workdir_data,
    ims1_r=None,
    ims2_q=None,
    func_vpr_module=None,
    db=None,
    query=None,
):
    """
    Retrieves the ground truth (gt) based on the specified dataset.

    Parameters:
        dataset (str): The name of the dataset.
        cfg (dict): Configuration settings.
        workdir_data (str): Path to the working directory data.
        ims1_r (list, optional): List of reference image paths (required for some datasets).
        ims2_q (list, optional): List of query image paths (required for some datasets).
        func_vpr_module (module, optional): Module containing VPR-related functions.

    Returns:
        gt: Ground truth data structure appropriate for the dataset.
    """
    if dataset == "Nordland":
        gt = [[i] for i in range(1000)]
        return gt, []
    elif dataset == "WildCrossVerman":
        gt_path = (
            f"workdir_data/WildCrossVerman/gt_wildcross_venman/gt_db_{db}_q_{query}.npy"
        )
        gt = list(np.load(gt_path, allow_pickle=True))
        uq_path = f"workdir_data/WildCrossVerman/gt_wildcross_venman/unmatched_queries_{db}_q_{query}.npy"
        unmatched_queries = list(np.load(uq_path))
        return gt, unmatched_queries
    elif dataset == "SFUMountain":
        gt = [[i] for i in range(385)]
        unmatched_queries = []
        return gt, unmatched_queries
    elif dataset == "CMU":
        gt_path = f"workdir_data/CMU/gt/gt_db_{db}_q_{query}.npy"
        gt = list(np.load(gt_path, allow_pickle=True))
        unmatched_queries = []
        return gt, unmatched_queries
    else:
        print("Dataset not found but saving descriptors, calculate recall later")
        gt = None  # Ensures descriptors are saved; recall can be calculated later.

    return gt
