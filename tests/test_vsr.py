import numpy as np
import pytest
from skimage.measure import regionprops
import torch
from models.VSRVPR.vsr.fhrr import FHRR, create_vocabulary
from models.VSRVPR.vsr.utils import (
    encode_local_features,
    get_projection_matrix,
    get_semantic_gradient_histogram,
    shape_from_simple_grid_encoding,
    wrap_to_pi,
)


def test_projection_matrix():
    pm_first = get_projection_matrix(1024, 100, "cuda")
    pm_second = get_projection_matrix(1024, 100, "cuda")
    assert (pm_first == pm_second).all()
    pm_third = get_projection_matrix(4096, 50, "cuda")
    assert pm_second.shape[0] != pm_third.shape[0]
    pm_fourth = get_projection_matrix(4096, 50, "cuda")
    assert (pm_third == pm_fourth).all()


def test_wrap_to_pi():
    x = torch.tensor(
        [
            *[n * torch.pi for n in np.arange(-3, 3.25, 0.25)],
            -torch.pi - 0.1,
            torch.pi + 0.1,
        ],
        dtype=torch.float32,
    )
    base = [-1, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75]
    expected = torch.tensor(
        [
            *[
                k * torch.pi
                for k in base * 2 + [1, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1]
            ],
            torch.pi - 0.1,
            -torch.pi + 0.1,
        ],
        dtype=torch.float32,
    )
    y = wrap_to_pi(x)
    assert torch.allclose(y, expected, atol=1e-6)


def test_get_semantic_gradient_histogram():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = {"num_classes": 3}
    class_id = 1
    segmentation_map = torch.zeros((20, 20), dtype=torch.long, device=device)
    segmentation_map[5:10, 15:17] = 1
    segmentation_map[0:17, 13:15] = 2

    stats = regionprops((segmentation_map == class_id).cpu().numpy().astype(int))[0]
    pixel_list = torch.from_numpy(stats.coords).to(device).flip(1)
    grad_stat = get_semantic_gradient_histogram(
        segmentation_map, pixel_list, params, device=device
    )

    expected = torch.tensor(
        [
            [5.0, 5.0, 0.0],
            [6.0, 4.0, 0.0],
            [2.0, 8.0, 0.0],
            [1.0, 4.0, 5.0],
            [0.0, 5.0, 5.0],
            [1.0, 4.0, 5.0],
            [2.0, 8.0, 0.0],
            [6.0, 4.0, 0.0],
        ],
        device=device,
    )

    assert (expected == grad_stat).all()


def test_vsr_get_random_vec():
    dim = 1028
    num = 10
    seed = 5
    vsr = FHRR(dim)
    vec1 = vsr.get_random_vecs(10, seed=seed)
    vec2 = vsr.get_random_vecs(10, seed=seed)
    assert vec1.shape == (num, dim)
    assert torch.allclose(vec1, vec2)
    vec3 = vsr.get_random_vecs(num, seed=seed + 1)
    assert not torch.allclose(vec1, vec3)
    vec4 = vsr.get_random_vecs(num)
    vec5 = vsr.get_random_vecs(num)
    assert not torch.allclose(vec4, vec5)


def test_vsr_bind():
    dim = 256
    samples = 10
    vsr = FHRR(dim)

    # --- create 2D test data (samples x dim) ---
    A = torch.rand(samples, dim) * 2 * torch.pi - torch.pi
    B = torch.rand(samples, dim) * 2 * torch.pi - torch.pi
    C = torch.rand(samples, dim) * 2 * torch.pi - torch.pi

    R1 = vsr.bind(A, B, interleave=True)
    expected = wrap_to_pi(A + B)
    assert torch.allclose(R1, expected)

    R2 = vsr.bind(A, B, C, interleave=False)
    expected = wrap_to_pi(torch.vstack([A, B, C]).sum(dim=0))
    assert torch.allclose(R2, expected)

    R_interleave = vsr.bind(A, B, interleave=True)
    R_agg = vsr.bind(A, B, interleave=False)

    assert R_interleave.shape == (samples, dim)
    assert R_agg.shape == (dim,)

    assert torch.all(R2 >= -torch.pi)
    assert torch.all(R2 <= torch.pi)

    R_seq = vsr.bind(vsr.bind(A, B, interleave=True), C, interleave=True)
    R_all = vsr.bind(A, B, C, interleave=True)
    assert torch.allclose(R_seq, R_all, atol=1e-5)

    D = torch.rand(samples, dim + 1)
    with pytest.raises(RuntimeError):
        vsr.bind(A, D)


def test_vsr_bundle():
    dim = 64
    samples = 10
    vsr = FHRR(dim)

    # --- create 2D dummy data (samples x dim) ---
    A = torch.rand(samples, dim) * 2 * torch.pi - torch.pi
    B = torch.rand(samples, dim) * 2 * torch.pi - torch.pi

    # --- case 1: single 2D input ---
    angle, sin, cos = vsr.bundle(A)

    expected_sin = torch.sin(A).sum(dim=0)
    expected_cos = torch.cos(A).sum(dim=0)
    expected_angle = torch.atan2(expected_sin, expected_cos)

    assert torch.allclose(sin, expected_sin, atol=1e-6)
    assert torch.allclose(cos, expected_cos, atol=1e-6)
    assert torch.allclose(angle, expected_angle, atol=1e-6)

    # --- case 2: multiple inputs ---
    angle2, sin2, cos2 = vsr.bundle(A, B)

    expected_sin2 = torch.sin(torch.vstack([A, B])).sum(dim=0)
    expected_cos2 = torch.cos(torch.vstack([A, B])).sum(dim=0)
    expected_angle2 = torch.atan2(expected_sin2, expected_cos2)

    assert torch.allclose(sin2, expected_sin2, atol=1e-6)
    assert torch.allclose(cos2, expected_cos2, atol=1e-6)
    assert torch.allclose(angle2, expected_angle2, atol=1e-6)

    # --- basic shape + range sanity ---
    assert angle.shape == (dim,)
    assert torch.all(angle >= -torch.pi)
    assert torch.all(angle <= torch.pi)


def test_shape_from_simple_grid_encoding():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vsr = FHRR(4)
    nx, ny = 2, 2
    w, h = 20, 20
    segmentation_map = torch.zeros((20, 20), dtype=torch.long, device=device)
    segmentation_map[5:10, 15:17] = 1
    segmentation_map[0:17, 13:15] = 2
    class_id = 1
    stats = regionprops((segmentation_map == class_id).cpu().numpy().astype(int))[0]
    pixel_list = torch.from_numpy(stats.coords).to(device).flip(1)
    v = create_vocabulary(vsr, {"num_classes": 3}, nx, ny)
    result = shape_from_simple_grid_encoding(vsr, pixel_list, v, nx, ny, h, w)
    # Values below are validated using the matlab implementation
    expected = torch.tensor([-2.8860, -1.6362, 0.6707, 0.7656]).to(device=device)
    assert torch.allclose(result, expected, atol=1e-4)


def generate_mixed_keypoints_and_descriptors(
    pixel_list,
    image_shape,
    num_inside=4,
    num_outside=8,
    dim=4,
    seed=0,
):
    torch.manual_seed(seed)

    device = pixel_list.device
    h, w = image_shape

    pixel_list = torch.unique(pixel_list.long(), dim=0)

    assert pixel_list.shape[0] >= num_inside, "Not enough inside pixels"

    inside_idx = torch.randperm(pixel_list.shape[0])[:num_inside]
    kp_inside = pixel_list[inside_idx]

    mask = torch.zeros((h, w), dtype=torch.bool, device=device)
    mask[pixel_list[:, 1], pixel_list[:, 0]] = True

    yy, xx = torch.meshgrid(
        torch.arange(h, device=device),
        torch.arange(w, device=device),
        indexing="ij",
    )
    coords = torch.stack([xx.flatten(), yy.flatten()], dim=1)

    outside_coords = coords[~mask.flatten()]

    assert outside_coords.shape[0] >= num_outside, "Not enough outside pixels"

    outside_idx = torch.randperm(outside_coords.shape[0])[:num_outside]
    kp_outside = outside_coords[outside_idx]

    keypoints = torch.cat([kp_inside, kp_outside], dim=0)
    keypoints = keypoints[torch.randperm(keypoints.shape[0])]
    keypoints = torch.unique(keypoints, dim=0)
    assert keypoints.shape[0] == num_inside + num_outside, (
        "Duplicate keypoints detected"
    )

    descriptors = torch.randn(keypoints.shape[0], dim, device=device)
    descriptors = torch.nn.functional.normalize(descriptors, dim=1)

    return keypoints.long(), descriptors


def test_appearance_feature():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vsr = FHRR(16)
    nx, ny = 5, 5
    w, h = 20, 20
    segmentation_map = torch.zeros((20, 20), dtype=torch.long, device=device)
    segmentation_map[5:10, 15:17] = 1
    segmentation_map[0:17, 13:15] = 2
    class_id = 1
    stats = regionprops((segmentation_map == class_id).cpu().numpy().astype(int))[0]
    pixel_list = torch.from_numpy(stats.coords).to(device).flip(1)
    v = create_vocabulary(vsr, {"num_classes": 3}, nx, ny)
    kp, desc = generate_mixed_keypoints_and_descriptors(pixel_list, (h, w), 4, dim=16)
    res_encoding, res_num_kp = encode_local_features(
        vsr, kp.flip(1), desc, pixel_list, v, 4, 6, h, w
    )
    # Values below are validated using matlab version
    expected_encoding = torch.tensor(
        [
            0.4288,
            1.9679,
            -1.7584,
            -1.4029,
            0.8349,
            0.8478,
            -1.3073,
            1.8980,
            -1.2039,
            -0.9296,
            -2.3064,
            -0.4821,
            0.5812,
            0.8578,
            2.1615,
            -0.4788,
        ],
        device="cuda:0",
    )
    expected_num_keypoints = 4
    assert torch.allclose(res_encoding, expected_encoding, atol=1e-4)
    assert res_num_kp == expected_num_keypoints
