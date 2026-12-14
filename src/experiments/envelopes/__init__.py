"""Reusable band mathematics, fitted-state replay and retained wild-envelope studies."""
from .core import (CalibrationData, ContainmentResult, EnvelopeValues, FittedEnvelope,
    ProbabilityStatement, TargetDomain, aggregate_coverage, check_finite_containment, evaluate_tightness)
from .fitting import fit_band, save_band, load_band
from .support import fit_support_band
from .linear import LinearModel, QuadraticModel
from .wild import WildLinearDesign, central_design_weights
from .feature_wild import WildFeatureDesign, feature_band_components, full_design_weights
from .polynomial import AdditivePolynomial, PolynomialFeatureBand, polynomial_features
from .mlp_head import FrozenResidualMLP, FrozenMLPBand, calibrate_frozen_head
from .structured_residual import LocalizedResidual
from .contextual_polynomial import TotalDegreeBasis
from .target_supremum import PolynomialTargetSupremum, polynomial_ratio_supremum

__all__ = ["central_design_weights", "CalibrationData", "ContainmentResult", "EnvelopeValues", "FittedEnvelope", "ProbabilityStatement",
    "TargetDomain", "aggregate_coverage", "check_finite_containment", "evaluate_tightness", "fit_band",
    "save_band", "load_band", "fit_support_band", "LinearModel", "QuadraticModel", "WildLinearDesign",
    "WildFeatureDesign", "feature_band_components", "full_design_weights", "AdditivePolynomial",
    "PolynomialFeatureBand", "polynomial_features", "FrozenResidualMLP", "FrozenMLPBand",
    "calibrate_frozen_head", "LocalizedResidual", "TotalDegreeBasis",
    "PolynomialTargetSupremum", "polynomial_ratio_supremum"]
