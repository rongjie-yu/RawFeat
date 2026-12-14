import pytest
import json

import numpy as np
import torch
from PIL import Image

from rawfeat.cli import _parser
from rawfeat.data import PairGenerator
from rawfeat.noise import CanonELD
from rawfeat.runtime import configure_fp32
from rawfeat.validation import (
    baseline_comparison, baseline_subset, cache_path, cache_validation, case_request, read_manifest,
)


def test_baseline_comparison_reports_every_bucket_and_metric():
    baseline = {bucket: {
        "h_auc_1": 0.1, "h_auc_3": 0.2, "h_auc_5": 0.3,
        "repeatability": 0.4, "match_precision": 0.5,
        "correct_matches": 10, "detected_a": 50, "detected_b": 60,
        "matches": 20, "homography_failures": 2,
        "corner_error": 3.0, "localization_error": 1.0,
    } for bucket in ("clean", "1", "4", "16", "64", "100")}
    student = {bucket: {**values, "h_auc_5": 0.35, "correct_matches": 12,
                        "localization_error": None if bucket == "100" else 0.8}
               for bucket, values in baseline.items()}
    differences = baseline_comparison(student, baseline)
    assert set(differences) == set(baseline)
    assert differences["4"]["h_auc_5_percentage_points"] == pytest.approx(5.0)
    assert differences["4"]["correct_matches"] == 2
    assert differences["4"]["localization_error"] == pytest.approx(-0.2)
    assert differences["100"]["localization_error"] is None


def test_partial_baseline_uses_same_images_and_keeps_failed_cases(tmp_path):
    rows = []
    for position, score in enumerate((0.2, 0.8)):
        for bucket in ("clean", "1", "4", "16", "64", "100"):
            rows.append({"image_position": position, "bucket": bucket,
                         "h_auc_1": score, "h_auc_3": score, "h_auc_5": score,
                         "repeatability": 0.5, "match_precision": 0.5,
                         "corner_error": None, "localization_error": None,
                         "correct_matches": 0, "detected_a": 10, "detected_b": 10, "matches": 0})
    (tmp_path / "per_pair.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    subset = baseline_subset(tmp_path / "summary.json", 1)
    assert subset["1"]["h_auc_5"] == 0.2
    assert subset["1"]["cases"] == 1
    assert subset["1"]["homography_failures"] == 1
    assert subset["1"]["corner_error"] is None
    assert baseline_subset(tmp_path / "summary.json", 2)["1"]["h_auc_5"] == pytest.approx(0.5)


def test_default_validation_request_and_cli_remain_legacy():
    args = _parser().parse_args(["cache-validation"])
    assert (args.geometry_preset, args.appearance_noop_prob, args.independent_rgb_gain) == ("v2", 0.70, False)
    manifest, _ = read_manifest("manifests/coco_val2017_seed2027.json")
    image = dict(manifest["images"][0])
    del image["base_seed"]
    request = case_request(image, image["cases"][0], ".")
    assert request.rgb_gain == 1.0 and request.rgb_gain_b is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v3_cache_is_reproducible_and_shares_clean_targets(tmp_path):
    configure_fp32()
    args = _parser().parse_args(["cache-validation", "--geometry-preset", "v3b",
                                 "--appearance-noop-prob", "0.40", "--independent-rgb-gain"])
    manifest, _ = read_manifest(args.manifest)
    image = {**manifest["images"][0], "image": "test.jpg"}
    pixels = np.random.default_rng(15).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(tmp_path / image["image"])
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({**manifest, "image_count": 1, "case_count": 6, "images": [image]}))
    requests = [case_request(image, case, tmp_path, independent_rgb_gain=True) for case in image["cases"]]
    gains = {(request.rgb_gain, request.rgb_gain_b) for request in requests}
    assert len(gains) == 1
    gain_a, gain_b = gains.pop()
    assert gain_a != gain_b and all(1 / 1.25 <= gain <= 1 / 0.15 for gain in (gain_a, gain_b))

    generator = PairGenerator(CanonELD(args.eld_calibration), torch.device("cuda:0"),
                              geometry_preset=args.geometry_preset, appearance_noop_prob=args.appearance_noop_prob)
    first, second = tmp_path / "first", tmp_path / "second"
    for root in (first, second):
        assert cache_validation(manifest_path, tmp_path, root, generator,
                                independent_rgb_gain=args.independent_rgb_gain)["full_protocol"]
    meta = json.loads((first / "metadata.json").read_text())
    assert meta["geometry_preset"] == "v3b" and meta["appearance_noop_prob"] == 0.40
    assert meta["independent_rgb_gain"] is True
    assert meta["rgb_gain_distribution"] == {"mean": 0.75, "std": 0.25, "min_inv_gain": 0.15, "max_inv_gain": 1.25}
    with pytest.raises(ValueError, match="different cache metadata"):
        cache_validation(manifest_path, tmp_path, first, generator)
    clean = torch.load(cache_path(first, 0, "clean"), weights_only=True)
    for case in image["cases"]:
        left, right = (torch.load(cache_path(root, 0, case["bucket"]), weights_only=True)
                       for root in (first, second))
        assert torch.equal(left["clean_gray"], clean["clean_gray"])
        for key in ("packed", "noisy_bayer_dn", "clean_gray", "valid_pixels", "homography"):
            assert torch.equal(left[key], right[key]), (case["bucket"], key)
