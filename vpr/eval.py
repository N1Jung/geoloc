import os
from typing import Sequence, Tuple, Dict, Any, Union
import numpy as np
import torch
from rich.progress import (
    Progress,
    BarColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TextColumn,
)
from utils.experiment import generate_experiment_id
from ..utils.logging import LOGGER, CONSOLE, log_experiment_rich, save_table_png
import faiss
import faiss.contrib.torch_utils
from datasets import DatasetDict


def faiss_batched_search(
    index: faiss.Index,
    database: torch.Tensor,
    query: torch.Tensor,
    search_depth: int = 200,
    batch_size: int = 10000,
    device: str = "cuda",
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    xb = database.to(device=device, dtype=torch.float32, non_blocking=True)
    xq = query.to(device=device, dtype=torch.float32, non_blocking=True)

    n_db = xb.shape[0]
    n_q = xq.shape[0]

    if verbose:
        LOGGER.info(
            f"Initializing batched search using faiss\n"
            f"  • Database vectors: {n_db:,}\n"
            f"  • Query vectors:    {n_q:,}\n"
            f"  • Batch size:       {batch_size:,}\n"
            f"  • Search depth:            {search_depth}"
        )

    sims_list = []
    matches_list = []

    if verbose:
        progress = Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed:,}/{task.total:,}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=CONSOLE,
        )
        progress.start()

        add_task = progress.add_task("[green]Adding vectors", total=n_db)
        search_task = progress.add_task("[magenta]Searching queries", total=n_q)

    for i in range(0, n_db, batch_size):
        end = min(i + batch_size, n_db)
        index.add(xb[i:end])

        if verbose:
            progress.update(add_task, advance=(end - i))

    for i in range(0, n_q, batch_size):
        end = min(i + batch_size, n_q)
        sims, matches = index.search(xq[i:end], search_depth)
        sims_list.append(sims)
        matches_list.append(matches)

        if verbose:
            progress.update(search_task, advance=(end - i))

    if verbose:
        progress.stop()
        LOGGER.info("Search completed successfully")

    sims = torch.cat(sims_list, dim=0)
    matches = torch.cat(matches_list, dim=0)

    return sims.detach().cpu().numpy(), matches.detach().cpu().numpy()


def _expand_k_metrics(values: np.ndarray, name: str) -> Dict[str, float]:
    return {f"{name}@{i + 1}": float(v) for i, v in enumerate(values)}


def evaluate_retrieval(
    pred: Sequence[Sequence[int]],
    gt: Sequence[Sequence[int]],
    k: int,
    analysis: bool = False,
) -> Union[Dict[str, Any], Tuple[Dict[str, Any], Dict[str, Any]]]:
    num_queries = len(gt)
    gt_sets = [set(g) for g in gt]

    LOGGER.info(
        f"Starting retrieval evaluation for {num_queries} queries with top-{k}."
    )

    recall_counts = np.zeros(k, dtype=np.float32)
    precision_counts = np.zeros(k, dtype=np.float32)

    recall_per_query = np.zeros(num_queries, dtype=np.int32)
    first_hit_rank = np.full(num_queries, -1, dtype=np.int32)
    AP_per_query = np.zeros(num_queries, dtype=np.float32)
    RR_per_query = np.zeros(num_queries, dtype=np.float32)
    NDCG_per_query = np.zeros(num_queries, dtype=np.float32)

    num_eval = 0

    for i, (pred_i, gt_i) in enumerate(zip(pred, gt_sets)):
        if not gt_i:
            continue

        num_eval += 1

        hits = 0
        precision_accum = 0.0
        dcg = 0.0

        for j, p in enumerate(pred_i[:k]):
            if p in gt_i:
                hits += 1

                if first_hit_rank[i] == -1:
                    first_hit_rank[i] = j
                    recall_per_query[i] = 1
                    RR_per_query[i] = 1.0 / (j + 1)

                if hits == 1:
                    recall_counts[j] += 1

                precision_counts[j] += hits / (j + 1)
                precision_accum += hits / (j + 1)
                dcg += 1.0 / np.log2(j + 2)

        if hits > 0:
            AP_per_query[i] = precision_accum / min(len(gt_i), k)

        ideal_hits = min(len(gt_i), k)
        if ideal_hits > 0:
            idcg = sum(1.0 / np.log2(j + 2) for j in range(ideal_hits))
            NDCG_per_query[i] = dcg / idcg

    recalls = np.cumsum(recall_counts) / num_eval
    precisions = precision_counts / num_eval
    mAP = AP_per_query.sum() / num_eval
    MRR = RR_per_query.sum() / num_eval
    NDCG = NDCG_per_query.sum() / num_eval
    recall_dict = _expand_k_metrics(recalls, "recall")
    precision_dict = _expand_k_metrics(precisions, "precision")

    metrics = {
        **recall_dict,
        **precision_dict,
        "precision@k": precisions.tolist(),
        "mAP": float(mAP),
        "MRR": float(MRR),
        "NDCG@k": float(NDCG),
    }

    if analysis:
        analysis_dict = {
            "recall_per_query": recall_per_query.tolist(),
            "first_hit_rank": first_hit_rank.tolist(),
            "AP_per_query": AP_per_query.tolist(),
            "RR_per_query": RR_per_query.tolist(),
            "NDCG_per_query": NDCG_per_query.tolist(),
        }
        return metrics, analysis_dict

    return metrics


def run_vpr_eval(
    dataset: DatasetDict,
    retrieval_k: int,
    model_config: Dict,
    descriptor_name="desc",
    descriptor_dim: int = 1024,
    search_depth: int = 200,
    batch_size: int = 200,
    rerank_hook_fn=None,
    save_experiment: bool = False,
):
    index = faiss.IndexFlatL2(descriptor_dim)
    res = faiss.StandardGpuResources()
    index = faiss.index_cpu_to_gpu(res, 0, index)
    LOGGER.info("Successfully created faiss index and moved it to GPU.")
    database = dataset["database"].formatted_as("torch", columns=[descriptor_name])
    query = dataset["queries"].formatted_as("torch", columns=[descriptor_name])
    sims, matches = faiss_batched_search(
        index,
        database[descriptor_name],
        query[descriptor_name],
        search_depth=search_depth,
        batch_size=batch_size,
    )
    if rerank_hook_fn:
        predictions = rerank_hook_fn(sims, matches, database["index"], query["index"])
    else:
        predictions = matches
    result_dict = evaluate_retrieval(predictions, query["gt_indices"], retrieval_k)
    LOGGER.info(
        "Evaluation completed. Generating experiment ID from model config and displaying results"
    )
    id = generate_experiment_id(model_config)
    table = log_experiment_rich(id, model_config, result_dict)
    if save_experiment:
        file_path = os.path.join(
            "results", model_config["name"], model_config["version"], id
        )
        LOGGER.info(f"Saving results table as PNG to {file_path}")
        save_table_png(table, file_path)
    LOGGER.info("Evaluation ended sucesfully")
