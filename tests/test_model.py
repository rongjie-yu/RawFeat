import numpy as np
import pytest
import torch

from rawfeat.features import (
    SUBPIXEL_METHODS, _refine_subpixel, extract_features, extract_keypoints_numpy, sample_descriptors, score_map,
)
from rawfeat.inference import extract_bayer
from rawfeat.model import RawFeatureExtractor


def test_student_shapes_and_fusion():
    model = RawFeatureExtractor().eval()
    image = torch.randn(2, 4, 32, 40)
    with torch.no_grad():
        train_output = model(image)
        deployed = model.deploy_copy()
        deployed_output = deployed(image)
    assert train_output["logits"].shape == (2, 65, 8, 10)
    assert train_output["descriptors"].shape == (2, 128, 8, 10)
    assert train_output["gray"].shape == (2, 1, 64, 80)
    assert "gray" not in deployed_output
    for name in ("logits", "descriptors"):
        torch.testing.assert_close(train_output[name], deployed_output[name], atol=2e-5, rtol=2e-5)


def test_score_decode_and_descriptor_centers():
    logits = torch.full((1, 65, 2, 2), -20.0)
    logits[:, 3 * 8 + 4] = 20.0
    scores = score_map(logits)
    assert scores.shape == (1, 16, 16)
    assert scores[0, 3, 4] > 0.99
    grid = torch.zeros(2, 2, 2)
    grid[0, 0, 0] = 1
    grid[1, 1, 1] = 1
    samples = sample_descriptors(grid, torch.tensor([[3.5, 3.5], [11.5, 11.5]]), 16, 16)
    torch.testing.assert_close(samples, torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    features = extract_features(logits, torch.randn(1, 128, 2, 2), border=0, max_points=2)
    assert tuple(features[0]["points"][0]) == (4.0, 3.0)


def test_deployment_crop_offset_and_descriptor_norm():
    model = RawFeatureExtractor(auxiliary=False).eval()
    bayer = torch.full((64, 80), 2548.0)
    local = extract_bayer(model, bayer, crop_offset=(0, 0), threshold=0.0, max_points=16)
    global_points = extract_bayer(model, bayer, crop_offset=(100, 200), threshold=0.0, max_points=16)
    torch.testing.assert_close(global_points["points"] - local["points"], torch.tensor([100.0, 200.0]).expand_as(local["points"]))
    assert local["descriptors"].shape[1] == 128
    torch.testing.assert_close(local["descriptors"].norm(dim=1), torch.ones(len(local["points"])))


def test_nms_resolves_equal_score_plateau():
    logits = torch.zeros((1, 65, 4, 4))
    dense = torch.randn((1, 128, 4, 4))
    features = extract_features(logits, dense, threshold=0, border=8, nms_radius=4, max_points=1024)[0]
    points = features["points"]
    assert len(points) == 16
    for index, point in enumerate(points):
        if index + 1 < len(points):
            assert ((points[index + 1:] - point).abs().amax(dim=1) > 4).all()


def test_invalid_pixels_do_not_suppress_valid_keypoints():
    logits = torch.full((1, 65, 4, 4), -20.0)
    logits[:, 64] = 0.0
    logits[0, 7 * 8 + 4, 0, 1] = 10.0  # (12,7) is inside the excluded border.
    logits[0, 1 * 8 + 4, 1, 1] = 8.0   # (12,9) must survive.
    dense = torch.randn(1, 128, 4, 4)
    result = extract_features(logits, dense)[0]
    assert result["points"].tolist() == [[12.0, 9.0]]
    valid = torch.ones(1, 32, 32, dtype=torch.bool)
    valid[0, 7, 12] = False
    result = extract_features(logits, dense, valid=valid, border=0)[0]
    assert result["points"].tolist() == [[12.0, 9.0]]


@pytest.mark.parametrize("method", SUBPIXEL_METHODS[1:])
def test_subpixel_keeps_nms_candidates_and_can_sample_integer_descriptors(method):
    logits = torch.full((1, 65, 2, 2), -20.0)
    logits[:, 64] = 3
    logits[0, 0, 0, 0] = 5
    logits[0, 27, 1, 1] = 5
    logits[0, 28, 1, 1] = 4
    logits[0, 26, 1, 1] = 3
    descriptors = torch.arange(12, dtype=torch.float32).reshape(1, 3, 2, 2) + 1
    integer = extract_features(logits, descriptors, border=0)[0]
    explicit = extract_features(logits, descriptors, border=0, subpixel="none")[0]
    assert all(torch.equal(integer[key], explicit[key]) for key in integer)
    refined = extract_features(logits, descriptors, border=0, subpixel=method)[0]
    ablation = extract_features(logits, descriptors, border=0, subpixel=method, points_only=True)[0]
    torch.testing.assert_close(refined["points"], ablation["points"], atol=0, rtol=0)
    torch.testing.assert_close(ablation["descriptors"], integer["descriptors"], atol=0, rtol=0)
    torch.testing.assert_close(refined["scores"], integer["scores"], atol=0, rtol=0)
    torch.testing.assert_close(refined["points"], torch.from_numpy(
        extract_keypoints_numpy(logits, border=0, subpixel=method)[0]), atol=0, rtol=0)
    border = (integer["points"] == 0).all(dim=1)
    assert int(border.sum()) == 1
    assert torch.equal(refined["points"][border], integer["points"][border])
    assert (refined["points"][~border, 0] > integer["points"][~border, 0]).all()
    assert ((refined["points"] - integer["points"]).abs() <= 0.5).all()
    sampled = sample_descriptors(descriptors[0], refined["points"], 16, 16)
    torch.testing.assert_close(refined["descriptors"], sampled, atol=0, rtol=0)


@pytest.mark.parametrize("method", ("quadratic_prob", "quadratic_log"))
def test_quadratic_peak_fits_a_cross_term_and_rejects_out_of_range_peaks(method):
    y, x = np.mgrid[-1:2, -1:2].astype(np.float32)
    center = np.array([[1, 1]], dtype=np.float32)
    for dx in (0.25, 0.75):
        surface = -4 - (x - dx)**2 - 2 * (y + 0.125)**2 - 0.4 * (x - dx) * (y + 0.125)
        scores = surface + 10 if method == "quadratic_prob" else np.exp(surface)
        expected = [[1.25, 0.875]] if dx < 0.5 else center
        np.testing.assert_allclose(_refine_subpixel(scores, center, method), expected, atol=1e-6)
    np.testing.assert_array_equal(_refine_subpixel(np.ones((3, 3), np.float32), center, method), center)
