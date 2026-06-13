import os
from typing import List
import numpy as np
import torch
from transformers import pipeline
from ultralytics.models.sam import SAM3SemanticPredictor, SAM
from ultralytics.engine.results import Results
from datasets import DatasetDict
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry


def merge_masks_to_labeled_array(results: Results):
    img_h, img_w = results.orig_shape
    merged_mask = np.full((img_h, img_w), -1, dtype=np.int32)

    if results.masks is not None:
        masks = results.masks.data.cpu().numpy()  # Shape: [Anzahl_Instanzen, H, W]
        class_ids = results.boxes.cls.cpu().numpy().astype(int)

        for i, mask in enumerate(masks):
            label_id = class_ids[i]
            merged_mask[mask > 0.5] = label_id

    return merged_mask


def merge_masks_to_labeled_tensor(results: Results):
    if results.masks is None:
        return torch.full(
            results.orig_shape, -1, dtype=torch.uint8, device=results.masks.data.device
        )

    masks = results.masks.data
    class_ids = results.boxes.cls.to(torch.uint8).view(-1, 1, 1)
    id_weighted_masks = masks * class_ids
    merged_mask, _ = torch.max(id_weighted_masks, dim=0)
    any_mask = torch.any(masks > 0.5, dim=0)
    merged_mask[~any_mask] = 255

    return merged_mask


def merge_segmentation_masks(
    segmentation_output,
    class_id_map,
    background_id=255,
):
    first_mask = segmentation_output[0]["mask"]
    width, height = first_mask.size

    semantic_mask = np.full((height, width), background_id, dtype=np.uint8)

    for segment in segmentation_output:
        label = segment["label"]

        if label not in class_id_map:
            continue

        class_id = class_id_map[label]

        mask = np.array(segment["mask"], dtype=np.uint8)

        semantic_mask[mask > 0] = class_id

    return semantic_mask


def run_prompt_semantic_segmentation(
    model_name: str, data: DatasetDict, class_names: List[str], **params
):
    model_path = os.path.join("weights", f"{model_name}.pt")
    params["task"] = "segment"
    params["mode"] = "predict"
    params["model"] = model_path
    params["save"] = False
    params["verbose"] = False
    params["imgsz"] = [644]
    params["half"] = True
    model = SAM3SemanticPredictor(overrides=params)

    def segment(example):
        with torch.no_grad():
            results: Results = model(example["image"], text=class_names)[0]

        return {
            "mask": merge_masks_to_labeled_tensor(results=results)
            .detach()
            .cpu()
            .numpy(),
        }

    return segment


def run_automatic_mask_generation(model_name: str, data: DatasetDict, **params):
    model_path = os.path.join("weights", f"{model_name}.pt")
    model = SAM(model_path)

    def segment(example):
        results: Results = model(example["image"], verbose=False, **params)[0]
        return results

    return data.map(segment)


def load_SAM(sam_checkpoint, model_type="vit_h", device="cuda"):
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)
    mask_generator = SamAutomaticMaskGenerator(sam)
    return mask_generator


def run_segformer(data: DatasetDict):
    semantic_segmentation = pipeline(
        "image-segmentation", "nvidia/segformer-b1-finetuned-cityscapes-1024-1024"
    )

    def segment(example):
        return semantic_segmentation(example)

    return data.map(segment)


def get_segformer_fn():
    CITYSCAPES_IDS = {
        "road": 0,
        "sidewalk": 1,
        "building": 2,
        "wall": 3,
        "fence": 4,
        "pole": 5,
        "traffic light": 6,
        "traffic sign": 7,
        "vegetation": 8,
        "terrain": 9,
        "sky": 10,
    }

    semantic_segmentation = pipeline(
        "image-segmentation", "nvidia/segformer-b1-finetuned-cityscapes-1024-1024"
    )

    def segment(example):
        return {
            "mask": merge_segmentation_masks(
                semantic_segmentation(example["image"]), CITYSCAPES_IDS
            )
        }

    return segment


if __name__ == "__main__":
    # from dotenv import load_dotenv
    # load_dotenv()
    # from time import time
    # os.listdir()
    # file_path = os.listdir('/home/nicolas/uni/ws25/geoloc/vpr_datasets/Nordland/data/fall')
    # file_path = [os.path.join('/home/nicolas/uni/ws25/geoloc/vpr_datasets/Nordland/data/fall', f) for f in file_path]
    # start = time()
    # run_sam_3(sorted(file_path)[100:110])
    # end = time()
    # print(f"Execution took {end - start} seconds")
    run_automatic_mask_generation("sam3")
