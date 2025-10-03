"""Core synthetic data transformations for vibration signal simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


@dataclass
class TransformationResult:
    """Container for transformation results and metadata."""

    data: np.ndarray
    metadata: Dict[str, Any]


def _compute_rms(signal: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(signal))))


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return float("nan")
    if np.allclose(a, a[0]) and np.allclose(b, b[0]):
        return 1.0
    return float(np.corrcoef(a, b)[0, 1])


def amplitude_scaling(signal: np.ndarray, scaling_factor: float) -> TransformationResult:
    """Scale a time-domain signal by a factor while validating integrity."""

    if not 0.5 <= scaling_factor <= 2.0:
        raise ValueError("scaling_factor must be within [0.5, 2.0]")

    original_rms = _compute_rms(signal)
    scaled_signal = signal * scaling_factor
    scaled_rms = _compute_rms(scaled_signal)
    target_rms = original_rms * scaling_factor
    if target_rms == 0:
        rms_error = 0.0
    else:
        rms_error = abs(scaled_rms - target_rms) / target_rms

    corr = _correlation(signal, scaled_signal)
    if rms_error > 0.01:
        raise ValueError(
            f"Scaled RMS deviates by more than 1% (error={rms_error:.4f})"
        )
    if corr < 0.95:
        raise ValueError(
            f"Waveform correlation below threshold (correlation={corr:.3f})"
        )

    metadata = {
        "transformation": "amplitude_scaling",
        "parameters": {"scaling_factor": scaling_factor},
        "validation": {
            "original_rms": original_rms,
            "scaled_rms": scaled_rms,
            "rms_error": rms_error,
            "correlation": corr,
        },
    }
    return TransformationResult(scaled_signal, metadata)


def inject_white_noise_in_band(
    spectrum: np.ndarray,
    freqs: np.ndarray,
    noise_level_percent: float,
    band_low: float,
    band_high: float,
    rng: np.random.Generator | None = None,
) -> TransformationResult:
    """Inject white noise into an FFT spectrum within a frequency band."""

    if not 1.0 <= noise_level_percent <= 5.0:
        raise ValueError("noise_level_percent must be within [1, 5]")
    if band_low >= band_high:
        raise ValueError("band_low must be less than band_high")
    if spectrum.shape != freqs.shape:
        raise ValueError("spectrum and freqs must have identical shapes")

    rng = rng or np.random.default_rng()
    mask = (freqs >= band_low) & (freqs <= band_high)
    new_spectrum = spectrum.copy()

    amplitudes = np.abs(spectrum)
    reference = np.maximum(amplitudes, 1e-12)
    noise_scale = noise_level_percent / 100.0

    random_phase = rng.uniform(0, 2 * np.pi, size=spectrum.shape)
    noise = reference * noise_scale * (
        np.cos(random_phase) + 1j * np.sin(random_phase)
    )
    noise *= mask
    new_spectrum = spectrum + noise

    noise_power = float(np.sum(np.abs(noise[mask]) ** 2))
    signal_power = float(np.sum(np.abs(spectrum[mask]) ** 2))
    snr = math.inf if noise_power == 0 else signal_power / noise_power

    if np.any(mask):
        outside_mask = ~mask
        if not np.allclose(new_spectrum[outside_mask], spectrum[outside_mask]):
            raise AssertionError("Noise injection modified out-of-band components")

    metadata = {
        "transformation": "frequency_noise_injection",
        "parameters": {
            "noise_level_percent": noise_level_percent,
            "band_low": band_low,
            "band_high": band_high,
        },
        "validation": {
            "snr": snr,
            "band_affected": [float(freqs[mask].min()) if np.any(mask) else None,
                                float(freqs[mask].max()) if np.any(mask) else None],
        },
    }
    return TransformationResult(new_spectrum, metadata)


def _find_nearest_index(freqs: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(freqs - target)))


def inject_harmonics(
    spectrum: np.ndarray,
    freqs: np.ndarray,
    bpfi: float,
    harmonic_multipliers: Sequence[int],
    harmonic_amplitude_ratio: float = 0.25,
) -> TransformationResult:
    """Inject harmonic peaks based on the supplied BPFI."""

    if bpfi <= 0:
        raise ValueError("bpfi must be positive")
    if not harmonic_multipliers:
        raise ValueError("harmonic_multipliers must not be empty")

    new_spectrum = spectrum.copy()
    base_idx = _find_nearest_index(freqs, bpfi)
    base_amplitude = np.abs(spectrum[base_idx])
    if base_amplitude == 0:
        base_amplitude = np.max(np.abs(spectrum)) * 0.5
        if base_amplitude == 0:
            base_amplitude = 1.0

    inserted: List[Tuple[float, float]] = []
    for multiplier in harmonic_multipliers:
        harmonic_freq = bpfi * multiplier
        idx = _find_nearest_index(freqs, harmonic_freq)
        amplitude_to_add = base_amplitude * harmonic_amplitude_ratio
        phase = np.angle(spectrum[base_idx])
        new_spectrum[idx] += amplitude_to_add * np.exp(1j * phase)
        inserted.append((float(freqs[idx]), float(np.abs(new_spectrum[idx]))))

    metadata = {
        "transformation": "harmonic_injection",
        "parameters": {
            "bpfi": bpfi,
            "harmonic_multipliers": list(harmonic_multipliers),
            "harmonic_amplitude_ratio": harmonic_amplitude_ratio,
        },
        "validation": {"harmonics": inserted},
    }
    return TransformationResult(new_spectrum, metadata)


def inject_sidebands(
    spectrum: np.ndarray,
    freqs: np.ndarray,
    carrier_freq: float,
    shaft_speed: float,
    sideband_count: int = 1,
    sideband_amplitude_ratio: float = 0.2,
) -> TransformationResult:
    """Inject symmetric sidebands around a carrier frequency."""

    if carrier_freq <= 0:
        raise ValueError("carrier_freq must be positive")
    if shaft_speed <= 0:
        raise ValueError("shaft_speed must be positive")
    if sideband_count < 1:
        raise ValueError("sideband_count must be at least 1")

    new_spectrum = spectrum.copy()
    carrier_idx = _find_nearest_index(freqs, carrier_freq)
    carrier_amplitude = np.abs(spectrum[carrier_idx])
    if carrier_amplitude == 0:
        carrier_amplitude = np.max(np.abs(spectrum))
        if carrier_amplitude == 0:
            carrier_amplitude = 1.0

    sidebands: List[Tuple[float, float]] = []
    for n in range(1, sideband_count + 1):
        offset = shaft_speed * n
        for target_freq in (carrier_freq - offset, carrier_freq + offset):
            if target_freq < 0 or target_freq > freqs[-1]:
                continue
            idx = _find_nearest_index(freqs, target_freq)
            amplitude_to_add = carrier_amplitude * sideband_amplitude_ratio
            phase = np.angle(spectrum[carrier_idx])
            new_spectrum[idx] += amplitude_to_add * np.exp(1j * phase)
            sidebands.append((float(freqs[idx]), float(np.abs(new_spectrum[idx]))))

    metadata = {
        "transformation": "sideband_injection",
        "parameters": {
            "carrier_freq": carrier_freq,
            "shaft_speed": shaft_speed,
            "sideband_count": sideband_count,
            "sideband_amplitude_ratio": sideband_amplitude_ratio,
        },
        "validation": {"sidebands": sidebands},
    }
    return TransformationResult(new_spectrum, metadata)


def vary_bpfi(
    spectrum: np.ndarray,
    freqs: np.ndarray,
    bpfi: float,
    variation_percent: float,
) -> TransformationResult:
    """Shift the BPFI peak within a ± variation percentage."""

    if abs(variation_percent) > 2.0:
        raise ValueError("variation_percent must be within ±2%")
    if bpfi <= 0:
        raise ValueError("bpfi must be positive")

    new_spectrum = spectrum.copy()
    original_idx = _find_nearest_index(freqs, bpfi)
    shifted_bpfi = bpfi * (1 + variation_percent / 100.0)
    shifted_bpfi = max(0.0, shifted_bpfi)
    shifted_idx = _find_nearest_index(freqs, shifted_bpfi)

    amplitude = spectrum[original_idx]
    new_spectrum[shifted_idx] += amplitude
    new_spectrum[original_idx] *= 0.1

    metadata = {
        "transformation": "bpfi_variation",
        "parameters": {
            "bpfi": bpfi,
            "variation_percent": variation_percent,
        },
        "validation": {
            "original_index": float(freqs[original_idx]),
            "shifted_index": float(freqs[shifted_idx]),
        },
    }
    return TransformationResult(new_spectrum, metadata)


def simulate_speed_variation(
    signal: np.ndarray,
    sample_rate: float,
    base_speed: float,
    target_speed: float,
) -> TransformationResult:
    """Simulate speed variation by time-warping the signal."""

    if signal.ndim != 1:
        raise ValueError("signal must be one-dimensional")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if base_speed <= 0 or target_speed <= 0:
        raise ValueError("speeds must be positive")

    ratio = target_speed / base_speed
    n = signal.size
    indices = np.arange(n)
    warped_positions = (indices * ratio) % n
    warped_signal = np.interp(
        warped_positions,
        indices,
        signal,
        period=n,
    )

    fft = np.fft.rfft(warped_signal)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)

    metadata = {
        "transformation": "speed_variation",
        "parameters": {
            "sample_rate": sample_rate,
            "base_speed": base_speed,
            "target_speed": target_speed,
        },
        "validation": {
            "speed_ratio": ratio,
            "dominant_frequency": float(freqs[np.argmax(np.abs(fft[1:])) + 1])
            if fft.size > 1
            else 0.0,
        },
        "fft": fft,
        "freqs": freqs,
    }
    return TransformationResult(warped_signal, metadata)


def load_amplitude_modulation(
    signal: np.ndarray,
    sample_rate: float,
    modulation_percent: float,
    modulation_frequency: float = 1.0,
) -> TransformationResult:
    """Apply load-based amplitude modulation to a time-domain signal."""

    if not 10.0 <= modulation_percent <= 30.0:
        raise ValueError("modulation_percent must be between 10 and 30")
    if modulation_frequency <= 0:
        raise ValueError("modulation_frequency must be positive")

    t = np.arange(signal.size) / sample_rate
    modulation = 1.0 + (modulation_percent / 100.0) * np.sin(2 * np.pi * modulation_frequency * t)
    modulated_signal = signal * modulation

    corr = _correlation(signal, modulated_signal)
    envelope_shift = float(np.max(modulation))

    if corr < 0.95:
        raise ValueError(
            f"Amplitude modulation correlation below threshold (correlation={corr:.3f})"
        )

    metadata = {
        "transformation": "load_amplitude_modulation",
        "parameters": {
            "modulation_percent": modulation_percent,
            "modulation_frequency": modulation_frequency,
        },
        "validation": {
            "envelope_scale_max": envelope_shift,
            "correlation": corr,
        },
    }
    return TransformationResult(modulated_signal, metadata)


def vary_impulse_rate(
    signal: np.ndarray,
    variation_percent: float,
    rng: np.random.Generator | None = None,
) -> TransformationResult:
    """Introduce jitter in impulse spacing within the specified percentage."""

    if not 0 < variation_percent <= 5.0:
        raise ValueError("variation_percent must be within (0, 5]")

    rng = rng or np.random.default_rng()
    n = signal.size
    indices = np.arange(n)
    jitter = rng.uniform(
        1.0 - variation_percent / 100.0,
        1.0 + variation_percent / 100.0,
        size=n,
    )
    cumulative = np.cumsum(jitter)
    cumulative -= cumulative.min()
    cumulative /= cumulative.max()
    warped_positions = cumulative * (n - 1)

    warped_signal = np.interp(
        warped_positions,
        indices,
        signal,
    )

    peak_indices = _detect_impulse_indices(warped_signal)
    intervals = np.diff(peak_indices) if peak_indices.size > 1 else np.array([])

    metadata = {
        "transformation": "impulse_rate_variation",
        "parameters": {"variation_percent": variation_percent},
        "validation": {
            "intervals": intervals.tolist(),
            "interval_spread": float(intervals.max() - intervals.min()) if intervals.size else 0.0,
        },
    }
    return TransformationResult(warped_signal, metadata)


def _detect_impulse_indices(signal: np.ndarray, threshold_ratio: float = 0.5) -> np.ndarray:
    if signal.size == 0:
        return np.array([], dtype=int)
    threshold = threshold_ratio * np.max(signal)
    peak_indices = np.flatnonzero(signal >= threshold)
    if peak_indices.size == 0:
        return peak_indices
    # Group contiguous indices into single impulse positions.
    groups = np.split(peak_indices, np.where(np.diff(peak_indices) > 1)[0] + 1)
    centers = [int(np.mean(group)) for group in groups if group.size > 0]
    return np.array(centers, dtype=int)


def inject_complex_artifacts(
    signal: np.ndarray,
    sample_rate: float,
    artifact_frequencies: Sequence[float],
    artifact_amplitude_ratio: float = 0.1,
) -> TransformationResult:
    """Inject weak sinusoidal artifacts into a vibration signal."""

    if artifact_amplitude_ratio <= 0 or artifact_amplitude_ratio >= 1.0:
        raise ValueError("artifact_amplitude_ratio must be within (0, 1)")

    dominant_amplitude = np.max(np.abs(signal))
    if dominant_amplitude == 0:
        dominant_amplitude = 1.0

    t = np.arange(signal.size) / sample_rate
    artifact_signal = np.zeros_like(signal, dtype=float)
    for freq in artifact_frequencies:
        if freq <= 0:
            continue
        artifact_signal += np.sin(2 * np.pi * freq * t)
    if np.any(artifact_signal):
        artifact_signal /= np.max(np.abs(artifact_signal))
    artifact_signal *= dominant_amplitude * artifact_amplitude_ratio

    combined_signal = signal + artifact_signal

    metadata = {
        "transformation": "complex_artifact_injection",
        "parameters": {
            "artifact_frequencies": list(artifact_frequencies),
            "artifact_amplitude_ratio": artifact_amplitude_ratio,
        },
        "validation": {
            "dominant_amplitude": float(dominant_amplitude),
            "artifact_peak": float(np.max(np.abs(artifact_signal))) if np.any(artifact_signal) else 0.0,
        },
    }
    return TransformationResult(combined_signal, metadata)
