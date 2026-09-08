"""Compatibility shim: pipeline_c.py imports `src.feature_extractor`, but the
delivered bundle only contains `feature_extractor_v2.py` -- this file was
missing from the Pranaya_to_Nimesh zip. Aliasing to the V2 extractor (present,
and the one real_model.pkl's V2-fusion inference path actually uses at
predict time) unblocks the import without guessing at a second
implementation. Flag to Pranaya: the zip is missing this file outright.
"""
from src.feature_extractor_v2 import (
    GeometricFeatureExtractorV2 as GeometricFeatureExtractor,
    GEOMETRIC_FEATURE_NAMES_V2 as GEOMETRIC_FEATURE_NAMES,
)

__all__ = ["GeometricFeatureExtractor", "GEOMETRIC_FEATURE_NAMES"]
