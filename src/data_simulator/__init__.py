"""Synthetic data simulator transformations package."""

from .transforms import (
    amplitude_scaling,
    inject_white_noise_in_band,
    inject_harmonics,
    inject_sidebands,
    vary_bpfi,
    simulate_speed_variation,
    load_amplitude_modulation,
    vary_impulse_rate,
    inject_complex_artifacts,
    TransformationResult,
)

__all__ = [
    "TransformationResult",
    "amplitude_scaling",
    "inject_white_noise_in_band",
    "inject_harmonics",
    "inject_sidebands",
    "vary_bpfi",
    "simulate_speed_variation",
    "load_amplitude_modulation",
    "vary_impulse_rate",
    "inject_complex_artifacts",
]
