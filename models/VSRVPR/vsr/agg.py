import numpy as np
import torch


def aggregate_delf_batch(batch, key="descriptors", out_key="embedding"):
    outputs = []

    for desc in batch[key]:
        if desc is None or len(desc) == 0:
            outputs.append([0.0] * 128)
            continue

        x = torch.tensor(desc, dtype=torch.float32)
        x = torch.nn.functional.normalize(x, p=2, dim=1)
        vec = x.mean(dim=0)
        vec = torch.nn.functional.normalize(vec, p=2, dim=0)

        outputs.append(vec.cpu().numpy().astype(np.float32).tolist())

    return {out_key: outputs}


delf_agg = {"mean": aggregate_delf_batch, "vlad": None}
