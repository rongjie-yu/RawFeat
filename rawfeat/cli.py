"""Unified RawFeat CLI: train, eval, eval-mid, export, and manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .eval_mid import CANON_14BIT_LUM_FLOOR, GAIN_MODES, HdrSlamNormParams
from .eval_synthetic import PROTOCOLS


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rawfeat", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="run FP32 V4 training")
    p_train.add_argument("--config", required=True, help="YAML config path (e.g. configs/v4.yaml)")
    p_train.add_argument("--resume", default=None, help="checkpoint path or 'auto' for <output>/latest.pt")
    p_train.add_argument("--max-updates", type=int, default=None, help="override total update budget")
    p_train.add_argument("--output", default=None, help="override output directory")

    p_eval = sub.add_parser("eval", help="0-cache GPU synthetic evaluation (COCO-V4N & HPatches-V4N)")
    p_eval.add_argument("--checkpoint", required=True, help="training or deployment .pt checkpoint")
    p_eval.add_argument("--benchmark", choices=("coco-sym", "coco-hdr", "coco-highwb", "hpatches", "all"), default="all")
    p_eval.add_argument("--protocol", choices=tuple(PROTOCOLS), default="deploy")
    p_eval.add_argument("--output", default=None, help="optional directory to save summary.json")
    p_eval.add_argument("--coco-root", default="/homes/rongjie/datasets/coco")
    p_eval.add_argument("--coco-manifest", default="manifests/coco_val2017_seed2027_sym.json")
    p_eval.add_argument("--hpatches-manifest", default="manifests/hpatches_synthetic_raw_v1.json")
    p_eval.add_argument("--eld-calibration", default="third_party/ELD/camera_params/release/CanonEOS5D4_params.npy")
    p_eval.add_argument("--max-images", type=int, default=256)
    p_eval.add_argument("--sequences", nargs="+", default=None, help="optional HPatches sequence subset")
    p_eval.add_argument("--device", default="cuda:0")
    p_eval.add_argument("--workers", type=int, default=8)
    p_eval.add_argument("--save-per-pair", action="store_true", help="also write per_pair.jsonl")

    p_mid = sub.add_parser("eval-mid", help="full-resolution real dark-field MID CR2 evaluation")
    p_mid.add_argument("--checkpoint", type=Path, required=True)
    p_mid.add_argument("--mid-root", type=Path, default=Path("/homes/rongjie/datasets/mid"))
    p_mid.add_argument("--output-dir", type=Path, required=True)
    p_mid.add_argument("--intrinsics", type=Path, default=None)
    p_mid.add_argument("--scenes-file", type=Path, default=None)
    p_mid.add_argument("--scenes", nargs="+", default=None)
    p_mid.add_argument("--all-scenes", action="store_true")
    p_mid.add_argument("--device", default="auto")
    p_mid.add_argument("--gain-mode", choices=GAIN_MODES, default="hdr_slam_auto")
    p_mid.add_argument("--norm-target-log-avg", type=float, default=0.08)
    p_mid.add_argument("--norm-sigma-max", type=float, default=0.012)
    p_mid.add_argument("--norm-soft-knee", type=float, default=0.35)
    p_mid.add_argument("--norm-lum-floor", type=float, default=CANON_14BIT_LUM_FLOOR)
    p_mid.add_argument("--threshold", type=float, default=0.0005)
    p_mid.add_argument("--max-points", type=int, default=2000)
    p_mid.add_argument("--nms-radius", type=int, default=4)
    p_mid.add_argument("--border", type=int, default=8)
    p_mid.add_argument("--subpixel", default="none")
    p_mid.add_argument("--match-ratio", type=float, default=0.9)
    p_mid.add_argument("--min-cosine", type=float, default=0.0)
    p_mid.add_argument("--ransac-threshold", type=float, default=0.00015)
    p_mid.add_argument("--ransac-prob", type=float, default=0.999)
    p_mid.add_argument("--ransac-max-iters", type=int, default=10000)
    p_mid.add_argument("--workers", type=int, default=4)
    p_mid.add_argument("--prefetch", type=int, default=4)
    p_mid.add_argument("--stage-dir", type=Path, default=None)
    p_mid.add_argument("--max-pairs-per-scene", type=int, default=None)
    p_mid.add_argument("--no-ref", action="store_true")
    p_mid.add_argument("--resume", action="store_true")

    p_exp = sub.add_parser("export", help="export fused deployment .pt, dynamic ONNX, and contract_v1.json")
    p_exp.add_argument("--checkpoint", required=True)
    p_exp.add_argument("--output", required=True, help="output directory, .pt path, or .onnx path")
    p_exp.add_argument("--no-onnx", action="store_true", help="skip ONNX export")
    p_exp.add_argument("--input-height", type=int, default=240, help="packed Bayer input height")
    p_exp.add_argument("--input-width", type=int, default=320, help="packed Bayer input width")
    p_exp.add_argument("--opset", type=int, default=17)
    p_exp.add_argument("--device", default="cpu")
    p_exp.add_argument("--static-shape", action="store_true")
    p_exp.add_argument("--skip-validation", action="store_true")
    p_exp.add_argument("--force", action="store_true")

    p_man = sub.add_parser("manifest", help="build deterministic COCO or HPatches evaluation manifests")
    p_man.add_argument("--dataset", choices=("coco", "hpatches"), required=True)
    p_man.add_argument("--output", required=True)
    p_man.add_argument("--coco-root", default="/homes/rongjie/datasets/coco")
    p_man.add_argument("--hpatches-root", default="/homes/rongjie/datasets/hpatches-sequences-release")
    p_man.add_argument("--integrity", default=None)
    p_man.add_argument("--image-count", type=int, default=256)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.command == "train":
        from .train import train

        report = train(args.config, resume=args.resume, max_updates=args.max_updates, output_root=args.output)
    elif args.command == "eval":
        from .eval_synthetic import run_synthetic_eval

        report = run_synthetic_eval(
            args.checkpoint,
            benchmark=args.benchmark,
            protocol=args.protocol,
            output=args.output,
            coco_root=args.coco_root,
            coco_manifest=args.coco_manifest,
            hpatches_manifest=args.hpatches_manifest,
            eld_calibration=args.eld_calibration,
            max_images=args.max_images,
            sequences=args.sequences,
            device=args.device,
            workers=args.workers,
            save_per_pair=args.save_per_pair,
        )
    elif args.command == "eval-mid":
        from .eval_mid import run_mid_eval

        norm = HdrSlamNormParams(
            target_log_avg=args.norm_target_log_avg,
            sigma_max=args.norm_sigma_max,
            soft_knee=args.norm_soft_knee,
            lum_floor=args.norm_lum_floor,
        )
        report = run_mid_eval(
            args.checkpoint,
            mid_root=args.mid_root,
            output_dir=args.output_dir,
            intrinsics_path=args.intrinsics,
            scenes_file=args.scenes_file,
            scenes=args.scenes,
            all_scenes=args.all_scenes,
            device=args.device,
            gain_mode=args.gain_mode,
            norm_params=norm,
            threshold=args.threshold,
            max_points=args.max_points,
            nms_radius=args.nms_radius,
            border=args.border,
            subpixel=args.subpixel,
            match_ratio=args.match_ratio,
            min_cosine=args.min_cosine,
            ransac_threshold=args.ransac_threshold,
            ransac_prob=args.ransac_prob,
            ransac_max_iters=args.ransac_max_iters,
            workers=args.workers,
            prefetch=args.prefetch,
            stage_dir=args.stage_dir,
            max_pairs_per_scene=args.max_pairs_per_scene,
            no_ref=args.no_ref,
            resume=args.resume,
        )
    elif args.command == "export":
        from .export import export_deployment

        report = export_deployment(
            args.checkpoint,
            args.output,
            export_onnx=not args.no_onnx,
            input_height=args.input_height,
            input_width=args.input_width,
            opset=args.opset,
            device=args.device,
            dynamic=not args.static_shape,
            validate=not args.skip_validation,
            overwrite=args.force,
        )
    elif args.command == "manifest":
        from .eval_synthetic import create_coco_manifest, create_hpatches_manifest, manifest_digest

        if args.dataset == "coco":
            m = create_coco_manifest(args.coco_root, args.output, image_count=args.image_count)
            report = {"manifest": args.output, "sha256": manifest_digest(m), "images": m["image_count"], "cases": m["case_count"]}
        else:
            m = create_hpatches_manifest(args.hpatches_root, args.output, integrity_path=args.integrity)
            report = {"manifest": args.output, "sha256": manifest_digest(m), "sequences": m["sequence_count"], "pairs": m["pair_count"]}
    else:
        raise ValueError(f"unknown command: {args.command}")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
