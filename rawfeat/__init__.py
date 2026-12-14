"""RawFeat V4: low-light single-frame Bayer RAW local feature extractor."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from .contract import CONTRACT_V1, contract_from_bayer
from .features import extract_features
from .model import DEPLOYMENT_FORMAT, RawFeatureExtractor, RepVGGBlock, configure_cpu_threads, configure_fp32, load_model

__all__ = [
    "CONTRACT_V1",
    "DEPLOYMENT_FORMAT",
    "RawFeatureExtractor",
    "RepVGGBlock",
    "configure_cpu_threads",
    "configure_fp32",
    "contract_from_bayer",
    "extract_features",
    "load_model",
]
