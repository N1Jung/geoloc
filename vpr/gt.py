from pathlib import Path
from typing import Optional, TypeAlias
import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree


GtOutput: TypeAlias = list[list[int]] | tuple[list[list[int]], list[int]]


def compute_vpr_groundtruth(
    db_metadata_path: str,
    query_metadata_path: str,
    dist_thresh: float = 10.0,
    keep_unmatched: bool = False,
    out_dir: Optional[str] = None,
) -> GtOutput:
    db = (
        pd.read_csv(db_metadata_path, index_col=0, dtype={"%time": str})
        .iloc[:, :2]
        .values
    )
    query = (
        pd.read_csv(query_metadata_path, index_col=0, dtype={"%time": str})
        .iloc[:, :2]
        .values
    )

    tree = KDTree(db)
    candidates = tree.query_ball_point(query, r=dist_thresh)

    if keep_unmatched:
        gt = candidates
        unmatched_queries = []
    else:
        gt = [c for c in candidates if c]
        unmatched_queries = [i for i, c in enumerate(candidates) if not c]

    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(Path(out_dir) / "ground_truth.npy", np.array(gt, dtype=object))
        if unmatched_queries:
            np.save(
                Path(out_dir) / "unmatched_queries.npy", np.array(unmatched_queries)
            )

    return gt, unmatched_queries


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--q", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    compute_vpr_groundtruth(args.db, args.q, args.out)
