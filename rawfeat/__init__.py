"""RawFeat V4: low-light single-frame Bayer RAW local feature extractor."""

from .contract import CONTRACT_V1, contract_from_bayer
from .features import extract_features
from .model import DEPLOYMENT_FORMAT, RawFeatureExtractor, RepVGGBlock, configure_fp32, load_model

__all__ = [
    "CONTRACT_V1",
    "DEPLOYMENT_FORMAT",
    "RawFeatureExtractor",
    "RepVGGBlock",
    "configure_fp32",
    "contract_from_bayer",
    "extract_features",
    "load_model",
]
