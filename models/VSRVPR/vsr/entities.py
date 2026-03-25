from typing import NamedTuple
import torch
from fhrr import FHRR, create_vocabulary
from skimage.measure import regionprops
from utils import (
    get_semantic_gradient_histogram,
    preprocess_appearance_features,
    encode_local_features,
    shape_from_simple_grid_encoding,
)


Entity = NamedTuple(
    "Entity",
    [
        ("area", float),
        ("pixel_list", torch.Tensor),  # (N, 2) -> [x, y]
        ("class_label", int),
        ("image_size", tuple),  # (h, w)
        ("grad_stat", torch.Tensor),  # (8, n_rel_classes)
    ],
)


def get(
    segmentation_map: torch.Tensor, classes: list[int], params: dict
) -> list[Entity]:
    entities: list[Entity] = []

    for c in classes:
        for stats in regionprops((segmentation_map == c).cpu().numpy().astype(int)):
            if stats.area < params["min_mask_area"]:
                continue
            pixel_list = torch.from_numpy(stats.coords).flip(1)
            grad_stat = get_semantic_gradient_histogram(
                segmentation_map, pixel_list, params
            )
            image_size = segmentation_map.shape
            entities.append(Entity(stats.area, pixel_list, c, image_size, grad_stat))

    return entities


def encode(
    entities: list[Entity], features, params, vsa_dim=4096, device="cuda"
) -> torch.Tensor:
    vsa = FHRR(vsa_dim)
    nx, ny = 5, 5
    nxFB, nyFB = 4, 6
    vocab = create_vocabulary(vsa, params, nx, ny)
    appearance_features = preprocess_appearance_features(features, params)

    def process_entity(entity: Entity):
        class_encoding = vocab.class_labels[entity.class_label]
        neighborhood_encoding = vsa.bundle_complex(
            vocab.sin_hist_cell_enc,
            vocab.cos_hist_cell_enc,
            entity.grad_stat.t().flatten(),
        )
        shape_encoding = shape_from_simple_grid_encoding(
            vsa, entity.pixel_list, vocab, nx, ny, *entity.image_size
        )
        ssi = vsa.bind(class_encoding, shape_encoding, neighborhood_encoding)
        keypoint_encoding, num_keypoints = encode_local_features(
            vsa,
            features["keypoints"],
            appearance_features,
            entity.pixel_list,
            vocab,
            nxFB,
            nyFB,
            *entity.image_size,
        )
        _, encoded_entity_sin, encoded_entity_cos = (
            vsa.bundle(ssi, keypoint_encoding) if num_keypoints > 0 else vsa.bundle(ssi)
        )
        return (
            encoded_entity_sin,
            encoded_entity_cos,
            torch.sqrt(torch.tensor(entity.area, dtype=torch.float32, device=device)),
        )

    return vsa.bundle_complex(
        *[torch.stack(e) for e in zip(*map(process_entity, entities))]
    )
