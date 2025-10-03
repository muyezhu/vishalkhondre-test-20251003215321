"""
Vibration Data Simulator Package

A comprehensive toolkit for generating synthetic vibration signals with various
fault conditions, noise levels, and operational scenarios.
"""

__version__ = "1.0.0"
__author__ = "Vibration Analysis Team"

from .core import VibrationSimulator
from .modules import (
    AmplitudeScaler,
    FrequencyNoiseInjector,
    HarmonicInjector,
    SidebandModulator,
    BPFIVariator,
    SpeedVariationSimulator,
    LoadModulator,
    ImpulseVariator,
    ArtifactInjector
)
from .utils import (
    SignalValidator,
    SignalGenerator,
    FFTProcessor,
    MetadataLogger
)

__all__ = [
    'VibrationSimulator',
    'AmplitudeScaler',
    'FrequencyNoiseInjector',
    'HarmonicInjector',
    'SidebandModulator',
    'BPFIVariator',
    'SpeedVariationSimulator',
    'LoadModulator',
    'ImpulseVariator',
    'ArtifactInjector',
    'SignalValidator',
    'SignalGenerator',
    'FFTProcessor',
    'MetadataLogger'
]