import numpy as np
import pytest

from data_simulator import (
    amplitude_scaling,
    inject_white_noise_in_band,
    inject_harmonics,
    inject_sidebands,
    vary_bpfi,
    simulate_speed_variation,
    load_amplitude_modulation,
    vary_impulse_rate,
    inject_complex_artifacts,
)


SAMPLE_RATE = 4096
DURATION = 1.0
N_SAMPLES = int(SAMPLE_RATE * DURATION)
TIME = np.arange(N_SAMPLES) / SAMPLE_RATE


def create_sine(freq: float, amplitude: float = 1.0, phase: float = 0.0) -> np.ndarray:
    return amplitude * np.sin(2 * np.pi * freq * TIME + phase)


def compute_fft(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(signal.size, d=1 / SAMPLE_RATE)
    return spectrum, freqs


def dominant_frequency(spectrum: np.ndarray, freqs: np.ndarray) -> float:
    if spectrum.size <= 1:
        return 0.0
    idx = np.argmax(np.abs(spectrum[1:])) + 1
    return float(freqs[idx])


def test_amplitude_scaling_validates_rms_and_correlation():
    signal = create_sine(100.0)
    result = amplitude_scaling(signal, 1.75)
    original_rms = np.sqrt(np.mean(signal**2))
    scaled_rms = np.sqrt(np.mean(result.data**2))
    assert pytest.approx(original_rms * 1.75, rel=0.01) == scaled_rms
    assert result.metadata["validation"]["correlation"] >= 0.95


def test_frequency_noise_injection_confined_to_band():
    signal = create_sine(200.0)
    spectrum, freqs = compute_fft(signal)
    rng = np.random.default_rng(1)
    result = inject_white_noise_in_band(spectrum, freqs, 3.0, 80.0, 1000.0, rng=rng)
    mask = (freqs >= 80.0) & (freqs <= 1000.0)
    diff = result.data - spectrum
    assert np.allclose(diff[~mask], 0.0)
    snr = result.metadata["validation"]["snr"]
    assert snr > 0


def test_harmonic_injection_adds_expected_peaks():
    base_freq = 250.0
    signal = create_sine(base_freq)
    spectrum, freqs = compute_fft(signal)
    result = inject_harmonics(spectrum, freqs, base_freq, [2, 3, 4])
    for multiplier in [2, 3, 4]:
        target = base_freq * multiplier
        idx = np.argmin(np.abs(freqs - target))
        assert np.abs(result.data[idx]) > np.abs(spectrum[idx])


def test_sideband_injection_symmetry():
    carrier = 600.0
    shaft_speed = 30.0
    signal = create_sine(carrier)
    spectrum, freqs = compute_fft(signal)
    result = inject_sidebands(spectrum, freqs, carrier, shaft_speed, sideband_count=2)
    for n in range(1, 3):
        for target in (carrier - n * shaft_speed, carrier + n * shaft_speed):
            idx = np.argmin(np.abs(freqs - target))
            assert np.abs(result.data[idx]) > np.abs(spectrum[idx])


def test_vary_bpfi_shifts_peak():
    bpfi = 500.0
    signal = create_sine(bpfi)
    spectrum, freqs = compute_fft(signal)
    result = vary_bpfi(spectrum, freqs, bpfi, 1.5)
    new_dominant = dominant_frequency(result.data, freqs)
    assert pytest.approx(bpfi * 1.015, abs=5.0) == new_dominant


def test_simulate_speed_variation_scales_frequency():
    base_freq = 200.0
    signal = create_sine(base_freq)
    result = simulate_speed_variation(signal, SAMPLE_RATE, base_speed=20.0, target_speed=30.0)
    fft = result.metadata["fft"]
    freqs = result.metadata["freqs"]
    dominant = dominant_frequency(fft, freqs)
    assert pytest.approx(base_freq * 1.5, rel=0.05) == dominant


def test_load_amplitude_modulation_envelope_and_correlation():
    signal = create_sine(120.0)
    result = load_amplitude_modulation(signal, SAMPLE_RATE, 20.0, modulation_frequency=2.0)
    envelope_scale = result.metadata["validation"]["envelope_scale_max"]
    assert pytest.approx(1 + 0.2, rel=0.05) == envelope_scale
    assert result.metadata["validation"]["correlation"] >= 0.95


def _create_impulse_train(interval: int) -> np.ndarray:
    signal = np.zeros(N_SAMPLES)
    signal[::interval] = 1.0
    return signal


def test_vary_impulse_rate_produces_interval_spread():
    signal = _create_impulse_train(100)
    rng = np.random.default_rng(2)
    result = vary_impulse_rate(signal, 5.0, rng=rng)
    intervals = np.array(result.metadata["validation"]["intervals"])
    if intervals.size > 1:
        spread = intervals.max() - intervals.min()
        assert spread > 0


def test_complex_artifact_injection_adds_weak_components():
    base_signal = create_sine(300.0, amplitude=2.0)
    result = inject_complex_artifacts(base_signal, SAMPLE_RATE, [60.0, 120.0], artifact_amplitude_ratio=0.1)
    combined_spectrum, freqs = compute_fft(result.data)
    base_spectrum, _ = compute_fft(base_signal)
    for freq in [60.0, 120.0]:
        idx = np.argmin(np.abs(freqs - freq))
        assert np.abs(combined_spectrum[idx]) > np.abs(base_spectrum[idx])
    base_idx = np.argmin(np.abs(freqs - 300.0))
    assert np.abs(combined_spectrum[base_idx]) > np.abs(base_spectrum[base_idx]) * 0.9
