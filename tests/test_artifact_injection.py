import numpy as np
import pytest
from src.synthetic_data_simulator.artifact_injection import inject_artifacts

@pytest.fixture
def dominant_signal():
    """Generate a signal with a dominant frequency component."""
    fs = 10000
    t = np.arange(0, 1, 1/fs)
    # A strong signal at 300 Hz
    signal = np.sin(2 * np.pi * 300 * t)
    return signal, fs

def test_artifact_injection_detectable(dominant_signal):
    """Test that weak artifacts are detectable in the FFT spectrum."""
    signal, fs = dominant_signal
    weak_freqs = [60, 120]
    
    composite_signal = inject_artifacts(signal, weak_freqs, fs)
    
    fft_composite = np.fft.rfft(composite_signal)
    fft_original = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq((len(signal)), 1/fs)
    
    for freq in weak_freqs:
        idx = np.argmin(np.abs(freqs - freq))
        # The amplitude at the artifact frequency should have increased significantly
        assert np.abs(fft_composite[idx]) > np.abs(fft_original[idx]) + 1e-9
        
        # Check if the peak is prominent enough to be detected
        local_max = np.max(np.abs(fft_composite[idx-2:idx+3]))
        assert np.isclose(np.abs(fft_composite[idx]), local_max)


def test_primary_signal_remains_dominant(dominant_signal):
    """Test that the primary signal frequency remains dominant."""
    signal, fs = dominant_signal
    weak_freqs = [60, 120]
    
    composite_signal = inject_artifacts(signal, weak_freqs, fs, artifact_amplitude_percent=5.0)
    
    fft_composite = np.fft.rfft(composite_signal)
    freqs = np.fft.rfftfreq(len(signal), 1/fs)
    
    # Find the amplitude of the original dominant peak
    dominant_freq = 300
    dominant_idx = np.argmin(np.abs(freqs - dominant_freq))
    dominant_amplitude = np.abs(fft_composite[dominant_idx])
    
    # Find the amplitude of the strongest artifact
    max_artifact_amplitude = 0
    for freq in weak_freqs:
        idx = np.argmin(np.abs(freqs - freq))
        if np.abs(fft_composite[idx]) > max_artifact_amplitude:
            max_artifact_amplitude = np.abs(fft_composite[idx])
            
    # The dominant peak should be much larger than the artifact peaks
    assert dominant_amplitude > max_artifact_amplitude * 10 # Should be ~20x larger (100/5)

def test_total_power_increase(dominant_signal):
    """Test that the total signal power increase is within limits."""
    signal, fs = dominant_signal
    weak_freqs = [60, 120]
    
    original_power = np.sum(signal**2)
    
    composite_signal = inject_artifacts(signal, weak_freqs, fs, artifact_amplitude_percent=5.0)
    
    new_power = np.sum(composite_signal**2)
    
    # The user story says "<10%". Let's test for that.
    # The power of a sine wave A*sin() is proportional to A^2.
    # We are adding two sine waves with amplitude 0.05 * max(original).
    # The power increase will be related to the sum of squares of the amplitudes.
    power_increase_ratio = (new_power - original_power) / original_power
    
    # This is a rough check, but it should be small.
    assert power_increase_ratio < 0.1

def test_invalid_inputs(dominant_signal):
    """Test that invalid inputs raise ValueErrors."""
    signal, fs = dominant_signal
    with pytest.raises(ValueError):
        inject_artifacts(signal, [60], fs, artifact_amplitude_percent=-5.0)
    with pytest.raises(ValueError):
        inject_artifacts(signal, [60], fs, artifact_amplitude_percent=110.0)