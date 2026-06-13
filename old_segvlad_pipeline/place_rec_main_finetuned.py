import func_vpr
import numpy as np
import h5py
from tqdm import tqdm

import datetime
# import utils
# import nbr_agg


import argparse
from place_rec_global_config import datasets, experiments, workdir_data
from gt import get_gt


import os
from natsort import natsorted
from typing import Literal
import torch
from tkinter import *
import matplotlib
from utilities import VLAD
import pickle
import faiss
import faiss.contrib.torch_utils

# matplotlib.use('TkAgg')
matplotlib.use("Agg")  # Headless

current_time = datetime.datetime.now().strftime("%d%m%Y_%H%M%S")

# from sklearn.neighbors import NearestNeighbors
# from sklearn.neighbors import KDTree


def faiss_batched_search_gpu(
    index, segFtVLAD1, segFtVLAD2, k=200, batch_size=1000, device="cuda", verbose=True
):
    with torch.no_grad():
        print(segFtVLAD1.shape)
        print(segFtVLAD1.dtype)
        xb = segFtVLAD1.to(device=device, dtype=torch.float16, non_blocking=True)
        xq = segFtVLAD2.to(device=device, dtype=torch.float16, non_blocking=True)
        del segFtVLAD1, segFtVLAD2
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()

        print(f"Free:  {free / 1024**3:.2f} GB")
        print(f"Total: {total / 1024**3:.2f} GB")
        print(f"Used:  {(total - free) / 1024**3:.2f} GB")

        if verbose:
            print(f"Adding {xb.shape[0]} vectors (GPU batches: {batch_size})")

        for i in range(0, xb.shape[0], batch_size):
            print(i)
            index.add(xb[i : i + batch_size].to(torch.float32))

        if verbose:
            print(f"Searching {xq.shape[0]} queries (GPU batches: {batch_size})")

        sims_list = []
        matches_list = []
        del xb
        torch.cuda.empty_cache()

        for i in tqdm(range(0, xq.shape[0], batch_size), desc="Processing batches"):
            sims, matches = index.search(xq[i : i + batch_size].to(torch.float32), k)
            sims_list.append(sims)
            matches_list.append(matches)

        sims = torch.cat(sims_list, dim=0)
        matches = torch.cat(matches_list, dim=0)

    return sims.cpu().numpy(), matches.cpu().numpy()


def recall_segloc(
    workdir,
    dataset_name,
    experiment_config,
    experiment_name,
    segFtVLAD1,
    segFtVLAD2,
    gt,
    segRange2,
    imInds1,
    map_calculate,
    domain,
    save_results=True,
    recall_top_k=5,
    search_k=200,
    segment_k=50,
    vlad_dim=49152,
):
    # RECALL CALCULATION
    # if pca then d = 512 else d = 49152
    if experiment_config["pca"]:
        d = 1024  # 512 #PCA Dimension
        print(
            "POTENTIAL CAUSE for error: Using d in pca before index faiss as",
            d,
            "\n 1024 or 512, check properly",
        )
    else:
        # d = 49152  # VLAD Dimension
        d = vlad_dim
    index = faiss.IndexFlatL2(d)  # if d == 1024 else faiss.IndexIVFFlat
    res = faiss.StandardGpuResources()
    index = faiss.index_cpu_to_gpu(res, 0, index)
    print(f"Faiss index is on the gpu: {isinstance(index, faiss.GpuIndex)}")
    if experiment_config["pca"]:
        index.add(func_vpr.normalizeFeat(segFtVLAD1.numpy()))
        sims, matches = index.search(func_vpr.normalizeFeat(segFtVLAD2.numpy()), 200)
    else:
        sims, matches = faiss_batched_search_gpu(
            index, segFtVLAD1, segFtVLAD2, search_k
        )
    # matches = matches.T[0]

    if save_results:
        out_folder = f"{workdir}/results/global/"
        if not os.path.exists(out_folder):
            os.makedirs(out_folder)

        if not os.path.exists(f"{out_folder}/{experiment_name}"):
            os.makedirs(f"{out_folder}/{experiment_name}")

        pkl_file_results = f"{out_folder}/{experiment_name}/{dataset_name}_matches_sims_domain_{domain}__{experiment_config['results_pkl_suffix']}"
        data_to_save = {"sims": sims, "matches": matches}
        # Saving the data to a pickle file
        with open(pkl_file_results, "wb") as file:
            pickle.dump(data_to_save, file)
        print(f"Results saved to {pkl_file_results}")

    # For  now just take 50 of those 100 matches
    assert segment_k <= search_k
    sims_50 = sims[:, :segment_k]
    matches_50 = matches[:, :segment_k]

    sims_50 = 2 - sims_50  # .T[0]
    # matches_justfirstone = matches.T[0]
    # sims =2-sims.T[0]
    max_seg_preds = func_vpr.get_matches(
        matches_50,
        gt,
        sims_50,
        segRange2,
        imInds1,
        n=recall_top_k,
        method="max_seg_topk_wt_borda_Im",
    )
    max_seg_recalls, rpq = func_vpr.calc_recall(max_seg_preds, gt, recall_top_k)
    # print(rpq)

    print(f"\n{'-' * 10}\nResults:")
    if map_calculate:
        # mAP calculation
        queries_results = func_vpr.convert_to_queries_results_for_map(max_seg_preds, gt)
        map_value = func_vpr.calculate_map(queries_results)
        print(f"Mean Average Precision (mAP): {map_value}")

    return max_seg_recalls


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Global Place Recognition on Any Dataset. See place_rec_global_config.py to see how to give arguments."
    )
    parser.add_argument("--dataset", required=True, help="Dataset name")
    parser.add_argument("--experiment", required=True, help="Experiment name")
    parser.add_argument(
        "--vocab-vlad",
        required=True,
        choices=["domain", "map"],
        help="Vocabulary choice for VLAD. Options: map, domain.",
    )
    parser.add_argument(
        "--save-results", action="store_true", help="Save results to file"
    )
    parser.add_argument(
        "--map", action="store_true", help="Calculate mean average precision"
    )
    parser.add_argument(
        "--recall", help="Calculate recall for all values k up to the specified number"
    )
    parser.add_argument("--search", help="Number of items searched using faiss")
    parser.add_argument("--segment", help="Number of segments used for evaluation")
    parser.add_argument(
        "--preT", action="store_true", help="Use normal dino deskriptor"
    )

    parser.add_argument(
        "--db",
        required=False,
        help="Split of Dataset to be used for calculating the pca model",
    )
    parser.add_argument(
        "--query", required=False, help="Split used to query the dataset"
    )
    args = parser.parse_args()
    if (args.db is None) != (args.query is None):
        parser.error("--db and --query must be specified together or not at all.")

    topk_value = (
        5 if not args.recall else int(args.recall)
    )  # This gives all results from recall@1 to 5
    map_calculate = (
        True if args.map else False
    )  # Mean average precision: False always except to replicate certain results in supplementary.
    save_results = args.save_results
    search_k = 200 if not args.search else int(args.search)
    segment_k = 50 if not args.segment else int(args.segment)
    print("Save results: ", save_results)

    print(f"Vocabulary choice for VLAD (domain/map) is {args.vocab_vlad}")

    experiment_name = f"segVLAD_finetuned_{args.experiment}_{args.dataset}_{current_time}"  # "experiment_D_baidu_FastSAM_320"
    # Load dataset and experiment configurations
    dataset_config = datasets.get(args.dataset, {})
    if not dataset_config:
        raise ValueError(f"Dataset '{args.dataset}' not found in configuration.")

    experiment_config = experiments.get(args.experiment, {})
    if not experiment_config:
        raise ValueError(f"Experiment '{args.experiment}' not found in configuration.")

    print("The selected dataset config is: \n", dataset_config)
    print("The selected experiment config is: \n", experiment_config)

    cfg = dataset_config["cfg"]

    workdir = f"{workdir_data}/{args.dataset}/out"
    os.makedirs(workdir, exist_ok=True)

    save_path_results = f"{workdir}/results/"

    cache_dir = "./cache"

    device = torch.device("cuda")
    # Dino_v2 properties (parameters)
    desc_layer: int = 31
    desc_facet: Literal["query", "key", "value", "token"] = "value"
    num_c: int = 32
    # Domain for use case (deployment environment)
    # domain: Literal["aerial", "indoor", "urban"] =  dataset_config['domain_vlad_cluster']
    # domain = dataset_config['domain_vlad_cluster']
    # domain = "urban"
    domain_prefix = (
        dataset_config["domain_vlad_cluster"]
        if args.vocab_vlad == "domain"
        else dataset_config["map_vlad_cluster"]
    )
    # domain = "VPAirNVFinetuned"
    domain = domain_prefix
    if not args.preT:
        domain += "NVFinetuned"
    if args.db:
        domain += args.db
    ext_specifier = f"dinov2_vitg14/l{desc_layer}_{desc_facet}_c{num_c}"
    # c_centers_file = os.path.join(cache_dir, "vocabulary", ext_specifier,
    #                             domain, "c_centers.pt")
    c_centers_file = os.path.join(
        cache_dir, "vocabulary", ext_specifier, domain, "c_centers.pt"
    )
    # domain, "pitts_nv_c_centers.pt")
    print(f" domain is {domain} and cluster center file is {c_centers_file}")
    assert os.path.isfile(c_centers_file), "Cluster centers not cached!"
    c_centers = torch.load(c_centers_file)
    assert c_centers.shape[0] == num_c, "Wrong number of clusters!"

    vlad = VLAD(num_c, desc_dim=None, cache_dir=os.path.dirname(c_centers_file))
    # Fit (load) the cluster centers (this'll also load the desc_dim)
    vlad.fit(None)

    # Load Descriptors
    if args.db:
        dataPath1_r = f"{workdir_data}/{args.dataset}/{dataset_config[f'data_subpath_{args.db}']}/"
        dataPath2_q = f"{workdir_data}/{args.dataset}/{dataset_config[f'data_subpath_{args.query}']}/"
        if not args.preT:
            dino_r_path = f"{workdir}/{dataset_config[f'dinoNV_h5_filename_{args.db}']}"
            dino_q_path = (
                f"{workdir}/{dataset_config[f'dinoNV_h5_filename_{args.query}']}"
            )
        else:
            dino_r_path = f"{workdir}/{dataset_config[f'dino_h5_filename_{args.db}']}"
            dino_q_path = (
                f"{workdir}/{dataset_config[f'dino_h5_filename_{args.query}']}"
            )
    else:
        dataPath1_r = (
            f"{workdir_data}/{args.dataset}/{dataset_config['data_subpath1_r']}/"
        )
        dataPath2_q = (
            f"{workdir_data}/{args.dataset}/{dataset_config['data_subpath2_q']}/"
        )
        dino_r_path = f"{workdir}/{dataset_config['dinoNV_h5_filename_r']}"
        dino_q_path = f"{workdir}/{dataset_config['dinoNV_h5_filename_q']}"

    dino1_h5_r = h5py.File(dino_r_path, "r")
    dino2_h5_q = h5py.File(dino_q_path, "r")

    ims_sidx, ims_eidx, ims_step = 0, None, 1
    ims1_r = natsorted(os.listdir(f"{dataPath1_r}"))
    ims1_r = ims1_r[ims_sidx:ims_eidx][::ims_step]
    ims2_q = natsorted(os.listdir(f"{dataPath2_q}"))
    ims2_q = ims2_q[ims_sidx:ims_eidx][::ims_step]

    # dataset specific ground truth
    if not args.db:
        gt = get_gt(
            dataset=args.dataset,
            cfg=cfg,
            workdir_data=workdir_data,
            ims1_r=ims1_r,
            ims2_q=ims2_q,
            func_vpr_module=func_vpr,
        )
        uq = []
    else:
        gt, uq = get_gt(
            dataset=args.dataset,
            cfg=cfg,
            workdir_data=workdir_data,
            ims1_r=ims1_r,
            ims2_q=ims2_q,
            func_vpr_module=func_vpr,
            query=args.query,
            db=args.db,
        )

    if experiment_config["global_method_name"] == "SegLoc":
        dh = cfg["desired_height"] // 14
        dw = cfg["desired_width"] // 14
        idx_matrix = np.empty((cfg["desired_height"], cfg["desired_width"], 2)).astype(
            "int32"
        )
        for i in range(cfg["desired_height"]):
            for j in range(cfg["desired_width"]):
                idx_matrix[i, j] = np.array(
                    [np.clip(i // 14, 0, dh - 1), np.clip(j // 14, 0, dw - 1)]
                )
        ind_matrix = np.ravel_multi_index(idx_matrix.reshape(-1, 2).T, (dh, dw))
        ind_matrix = torch.tensor(ind_matrix, device="cuda")

        if args.db:
            masks_r_path = f"{workdir}/{dataset_config[f'masks_h5_filename_{args.db}']}"
            masks_q_path = (
                f"{workdir}/{dataset_config[f'masks_h5_filename_{args.query}']}"
            )
        else:
            masks_r_path = f"{workdir}/{dataset_config['masks_h5_filename_r']}"
            masks_q_path = f"{workdir}/{dataset_config['masks_h5_filename_q']}"

        masks1_h5_r = h5py.File(masks_r_path, "r")
        masks2_h5_q = h5py.File(masks_q_path, "r")

        order = experiment_config["order"]
        print("nbr agg order number: ", order)

        segRange1 = []
        segRange2 = []
        desc_dim = 768 if not args.preT else 1536
        print("NOTE: desc_dim here in FineT is 768, different from 1536 of PreT")
        vlad_dim = 32 * desc_dim
        # segFtVLAD1 = torch.empty((0, vlad_dim))
        # segFtVLAD2 = torch.empty((0, vlad_dim))

        # For PCA
        total_segments = 0  # Counter for sampled segments
        max_segments = 50000  # Max segments to sample in total

        batch_size = 100  # Number of images to process before applying PCA

        if experiment_config["pca"]:
            if args.vocab_vlad == "domain":
                pca_model_path = (
                    f"{workdir}/{args.dataset}_pca_model.pkl"
                    if not args.db
                    else f"{workdir}/{args.dataset}_{args.db}_pca_model.pkl"
                )
            elif args.vocab_vlad == "map":
                pca_model_path = (
                    f"{workdir}/{args.dataset}_pca_model.pkl"
                    if not args.db
                    else f"{workdir}/{args.dataset}_{args.db}_pca_model.pkl"
                )
            else:
                raise ValueError(f"Unknown vocab-vlad value: {args.vocab_vlad}")
        else:
            pca_model_path = None

        segFtVLAD1_list = []
        segFtVLAD1Pca_list = []
        batch_descriptors_r = []
        db_sample = len(ims1_r) + 1
        q_sample = 400
        if not experiment_config["pca"]:
            print("Counting number of masks in both database and query: ")
            numSegments_r = func_vpr.countNumMasksInDataset(
                ims1_r, masks1_h5_r, db_sample
            )
            numSegments_q = func_vpr.countNumMasksInDataset(
                ims2_q, masks2_h5_q, q_sample
            )
            print("numSegments1_r: ", numSegments_r, "numSegments2_q: ", numSegments_q)
            segFtVLAD1 = torch.empty(
                numSegments_r, vlad_dim, dtype=torch.float16, device=device
            )
            segFtVLAD2 = torch.empty(
                numSegments_q, vlad_dim, dtype=torch.float16, device=device
            )

        segFtVLAD2_list = []
        segFtVLAD2Pca_list = []
        batch_descriptors_q = []

        imInds1 = np.array([], dtype=int)
        imInds2 = np.array([], dtype=int)

        execution_times_total = []
        current_mask_num = 0

        print("Computing SegLoc for all images in the dataset...")
        for r_id, r_img in tqdm(
            enumerate(ims1_r[:db_sample]),
            total=db_sample,
            desc="Processing for reference images...",
        ):
            # print(r_id, r_img)
            # Preload all masks for the image
            masks_seg = func_vpr.preload_masks(masks1_h5_r, r_img)

            imInds1_ind, regInds1_ind, segMask1_ind = func_vpr.getIdxSingleFast(
                r_id, masks_seg, minArea=experiment_config["minArea"]
            )

            imInds1 = np.concatenate((imInds1, imInds1_ind))

            if order:
                adjMat1_ind = func_vpr.nbrMasksAGGFastSingle(masks_seg, order)
            else:
                adjMat1_ind = None

            gd = func_vpr.seg_vlad_gpu_single(
                ind_matrix,
                idx_matrix,
                dino1_h5_r,
                r_img,
                segMask1_ind,
                c_centers,
                cfg,
                desc_dim,
                adj_mat=adjMat1_ind,
            )
            # gd, execution_time  = func_vpr.seg_vlad_gpu_single(ind_matrix, idx_matrix, dino1_h5_r, r_img, segMask1_ind, c_centers, cfg, desc_dim=768, adj_mat=adjMat1_ind)
            # execution_times_total.append(execution_time)

            if experiment_config["pca"]:
                batch_descriptors_r.append(gd)
                if (
                    (r_id + 1) % batch_size == 0 or (r_id + 1) == len(ims1_r)
                ):  ## Once we have accumulated descriptors for 100 images or are at the last image, process the batch
                    segFtVLAD1_batch = torch.cat(batch_descriptors_r, dim=0)
                    # Reset batch descriptors for the next batch
                    batch_descriptors_r = []

                    print("Applying PCA to batch descriptors... at image ", r_id)
                    segFtVLAD1Pca_batch = func_vpr.apply_pca_transform_from_pkl(
                        segFtVLAD1_batch, pca_model_path
                    )
                    del segFtVLAD1_batch

                    segFtVLAD1Pca_list.append(segFtVLAD1Pca_batch)

            else:
                # segFtVLAD1 = torch.cat((segFtVLAD1, imfts_batch), dim=0) # instead of this, we will append to a list and then cat at the end
                segFtVLAD1[current_mask_num : current_mask_num + gd.shape[0]] = gd
                current_mask_num += gd.shape[0]
                # segFtVLAD1_list.append(
                #     gd
                # )  # imfts_batch same as gd here, in the full image function, it is for 100 images at a time
                # segFtVLAD1_list.append(gd)

        # average_time = sum(execution_times_total) / len(execution_times_total)
        # print(f"Average execution time for vlad_matmuls_per_cluster: {average_time} seconds")

        # segFtVLAD1 = torch.cat(segFtVLAD1_list, dim=0)
        if experiment_config["pca"]:
            segFtVLAD1 = torch.cat(segFtVLAD1Pca_list, dim=0)
            print("Shape of segment descriptors with PCA:", segFtVLAD1.shape)
            del segFtVLAD1Pca_list
        # else:
        # segFtVLAD1 = torch.cat(segFtVLAD1_list, dim=0)
        # print("Shape of segment descriptors without PCA:", segFtVLAD1.shape)
        # del segFtVLAD1_list

        for i in range(imInds1[-1] + 1):
            segRange1.append(np.where(imInds1 == i)[0])

        current_mask_num = 0

        # QUERIES
        for q_id, q_img in tqdm(
            enumerate(ims2_q[:q_sample]),
            total=q_sample,
            desc="Processing for query images...",
        ):
            if q_id in uq:
                continue
            # print("query: ", q_id, q_img)
            # Preload all masks for the image
            masks_seg = func_vpr.preload_masks(masks2_h5_q, q_img)

            imInds2_ind, regInds2_ind, segMask2_ind = func_vpr.getIdxSingleFast(
                q_id, masks_seg, minArea=experiment_config["minArea"]
            )

            imInds2 = np.concatenate((imInds2, imInds2_ind))

            if order:
                adjMat2_ind = func_vpr.nbrMasksAGGFastSingle(masks_seg, order)
            else:
                adjMat2_ind = None

            gd = func_vpr.seg_vlad_gpu_single(
                ind_matrix,
                idx_matrix,
                dino2_h5_q,
                q_img,
                segMask2_ind,
                c_centers,
                cfg,
                desc_dim,
                adj_mat=adjMat2_ind,
            )

            if experiment_config["pca"]:
                batch_descriptors_q.append(gd)
                if (
                    (q_id + 1) % batch_size == 0 or (q_id + 1) == len(ims2_q)
                ):  ## Once we have accumulated descriptors for 100 images or are at the last image, process the batch
                    segFtVLAD2_batch = torch.cat(batch_descriptors_q, dim=0)
                    # Reset batch descriptors for the next batch
                    batch_descriptors_q = []

                    print("query: Applying PCA to batch descriptors... at image ", q_id)
                    segFtVLAD2Pca_batch = func_vpr.apply_pca_transform_from_pkl(
                        segFtVLAD2_batch, pca_model_path
                    )
                    del segFtVLAD2_batch

                    segFtVLAD2Pca_list.append(segFtVLAD2Pca_batch)

            else:
                # segFtVLAD1 = torch.cat((segFtVLAD1, imfts_batch), dim=0) # instead of this, we will append to a list and then cat at the end
                segFtVLAD2[current_mask_num : current_mask_num + gd.shape[0]] = (
                    gd.half()
                )
                current_mask_num += gd.shape[0]
                # segFtVLAD2_list.append(
                #     gd
                # )  # imfts_batch same as gd here, in the full image function, it is for 100 images at a time
                # segFtVLAD1_list.append(gd)

        if experiment_config["pca"]:
            segFtVLAD2 = torch.cat(segFtVLAD2Pca_list, dim=0)
            print("Shape of q segment descriptors with PCA:", segFtVLAD2.shape)
            del segFtVLAD2Pca_list
        # else:
        #     segFtVLAD2 = torch.cat(segFtVLAD2_list, dim=0)
        #     print("Shape of q segment descriptors without PCA:", segFtVLAD2.shape)
        #     del segFtVLAD2_list

        for i in range(imInds2[-1] + 1):
            segRange2.append(np.where(imInds2 == i)[0])

        if save_results:
            out_folder = f"{workdir}/results/global/"
            if not os.path.exists(out_folder):
                os.makedirs(out_folder)

            if not os.path.exists(f"{out_folder}/{experiment_name}"):
                os.makedirs(f"{out_folder}/{experiment_name}")

            pkl_file_results1 = f"{out_folder}/{experiment_name}/{args.dataset}_segFtVLAD1_domain_{domain}__{experiment_config['results_pkl_suffix']}"
            pkl_file_results2 = f"{out_folder}/{experiment_name}/{args.dataset}_segFtVLAD2_domain_{domain}__{experiment_config['results_pkl_suffix']}"

            # Saving segFtVLAD1
            with open(pkl_file_results1, "wb") as file:
                pickle.dump(segFtVLAD1, file)
            print(f"segFtVLAD1 tensor saved to {pkl_file_results1}")

            # Saving segFtVLAD2
            with open(pkl_file_results2, "wb") as file:
                pickle.dump(segFtVLAD2, file)
            print(f"segFtVLAD2 tensor saved to {pkl_file_results2}")

        # RECALL CALCULATION
        recall_segrec = recall_segloc(
            workdir,
            args.dataset,
            experiment_config,
            experiment_name,
            segFtVLAD1,
            segFtVLAD2,
            gt[:q_sample],
            segRange2,
            imInds1,
            map_calculate,
            domain,
            save_results,
            topk_value,
            search_k=search_k,
            segment_k=segment_k,
            vlad_dim=vlad_dim,
        )
        # print(
        #     "VLAD + PCA RESULTS for segloc for dataset config: ",
        #     dataset_config,
        #     " ::: experiment config ::: ",
        #     experiment_config,
        #     " using pca file : ",
        #     pca_model_path,
        #     "experiment_name: ",
        #     experiment_name,
        # )
        out = {
            f"R@{i + 1}": round(recall_segrec[i], 3) for i in range(len(recall_segrec))
        }
        print(f"Recall@1 to Recall@{topk_value}: {out}")
        print("-" * 20)
    elif experiment_config["global_method_name"] == "AnyLoc":
        print("Running AnyLoc for global place recognition...")
        desc_dim = 768 if not args.preT else 1536
        # VLAD
        imFts1_vlad = func_vpr.aggFt(
            dino_r_path, None, None, cfg, "vlad", vlad, upsample=True, desk_dim=desc_dim
        )
        imFts2_vlad = func_vpr.aggFt(
            dino_q_path,
            None,
            None,
            cfg,
            "vlad",
            vlad,
            upsample=True,
            desk_dim=desc_dim,
            unmatched_queries=uq,
            sample=400,
        )

        topk_value = topk_value  # 10 #5

        print(
            "We use implementation of AnyLoc that does NOT use PCA... i.e. AnyLoc-VLAD-DINOv2 in their paper"
        )
        recall_VLAD_pca, ana, match_info = func_vpr.get_recall(
            func_vpr.normalizeFeat(imFts1_vlad),
            func_vpr.normalizeFeat(imFts2_vlad),
            gt,
            k=topk_value,
        )
        print("RESULTS for anyloc: VLAD PCA:  ")
        print(np.round(recall_VLAD_pca / 100, 3))
        # print(ana)
    else:
        raise ValueError(
            f"Global Method '{experiment_config['global_method_name']}' not found in configuration."
        )

    print("\nScript fully Executed! Check your results!")
