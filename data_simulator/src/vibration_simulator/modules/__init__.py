"""
Vibration signal transformation modules
"""

from .amplitude_scaler import AmplitudeScaler
from .frequency_noise_injector import FrequencyNoiseInjector
from .harmonic_injector import HarmonicInjector
from .sideband_modulator import SidebandModulator
from .bpfi_variator import BPFIVariator
from .speed_variation_simulator import SpeedVariationSimulator
from .load_modulator import LoadModulator
from .impulse_variator import ImpulseVariator
from .artifact_injector import ArtifactInjector

__all__ = [
    'AmplitudeScaler',
    'FrequencyNoiseInjector',
    'HarmonicInjector',
    'SidebandModulator',
    'BPFIVariator',
    'SpeedVariationSimulator',
    'LoadModulator',
    'ImpulseVariator',
    'ArtifactInjector'
]