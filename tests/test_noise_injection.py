import numpy as np
import pytest
from src.synthetic_data_simulator.noise_injection import inject_noise

@pytest.fixture
def sample_fft_signal():
    """Generate a sample FFT of a sine wave."""
    fs = 10000  # Sampling frequency
    t = np.arange(0, 1, 1/fs)  # Time vector
    signal = np.sin(2 * np.pi * 100 * t)  # 100 Hz sine wave
    return np.fft.rfft(signal)

def test_inject_noise_in_band(sample_fft_signal):
    """Test that noise is injected only within the specified frequency band."""
    fs = 10000
    n = len(sample_fft_signal)
    original_signal_len = (n - 1) * 2
    freqs = np.fft.rfftfreq(original_signal_len, 1/fs)
    
    band_low, band_high = 800, 1200  # Hz
    noise_level_percent = 5.0
    
    noisy_fft = inject_noise(sample_fft_signal, noise_level_percent, band_low, band_high, fs)
    
    # Indices for the frequency band and out-of-band
    band_indices = np.where((freqs >= band_low) & (freqs <= band_high))[0]
    out_of_band_indices = np.where((freqs < band_low) | (freqs > band_high))[0]
    
    # Check that the signal has changed within the band
    assert not np.allclose(sample_fft_signal[band_indices], noisy_fft[band_indices]), "Noise was not added in the specified band."
    
    # Check that the signal has not changed outside the band
    assert np.allclose(sample_fft_signal[out_of_band_indices], noisy_fft[out_of_band_indices]), "Signal was altered outside the noise band."

def test_inject_noise_amplitude(sample_fft_signal):
    """Test that the injected noise has the expected amplitude."""
    fs = 10000
    band_low, band_high = 800, 1200
    noise_level_percent = 5.0
    
    noisy_fft = inject_noise(sample_fft_signal, noise_level_percent, band_low, band_high, fs)
    
    n = len(sample_fft_signal)
    original_signal_len = (n - 1) * 2
    freqs = np.fft.rfftfreq(original_signal_len, 1/fs)
    band_indices = np.where((freqs >= band_low) & (freqs <= band_high))[0]
    
    # Calculate the noise that was added
    added_noise = noisy_fft[band_indices] - sample_fft_signal[band_indices]
    
    # The RMS of the added noise should be close to the target noise amplitude
    peak_amplitude = np.max(np.abs(sample_fft_signal))
    expected_noise_amplitude = peak_amplitude * (noise_level_percent / 100.0)
    
    # The expected RMS of the complex noise is `noise_amplitude`.
    # Since we have N points, the total power is sum(|c_k|^2).
    # The average power is sum(|c_k|^2)/N.  The RMS is sqrt(average power).
    # For our noise, the variance of real and imag parts is (noise_amplitude/sqrt(2))^2 = noise_amplitude^2/2.
    # The expected value of |noise|^2 is E[real^2 + imag^2] = variance_real + variance_imag = noise_amplitude^2.
    # So the RMS of the noise is sqrt(mean(|added_noise|^2)) which should be close to noise_amplitude.
    
    rms_noise = np.sqrt(np.mean(np.abs(added_noise)**2))
    
    # We check if the RMS of the added noise is within a reasonable tolerance of the expected amplitude.
    # This is a statistical test, so we use a larger tolerance.
    assert np.isclose(rms_noise, expected_noise_amplitude, rtol=0.2), f"Noise amplitude is not correct. Expected ~{expected_noise_amplitude}, got {rms_noise}."


def test_inject_noise_invalid_inputs(sample_fft_signal):
    """Test that invalid inputs raise ValueErrors."""
    fs = 10000
    with pytest.raises(ValueError):
        inject_noise(sample_fft_signal, -5.0, 100, 200, fs)  # Negative noise level
    with pytest.raises(ValueError):
        inject_noise(sample_fft_signal, 105.0, 100, 200, fs) # Noise level > 100
    with pytest.raises(ValueError):
        inject_noise(sample_fft_signal, 5.0, 200, 100, fs)   # band_low > band_high

def test_inject_noise_no_band(sample_fft_signal):
    """Test that no noise is added if the band is outside the signal's frequency range."""
    fs = 10000
    band_low, band_high = 6000, 7000  # Outside the Nyquist frequency
    noisy_fft = inject_noise(sample_fft_signal, 5.0, band_low, band_high, fs)
    assert np.allclose(sample_fft_signal, noisy_fft), "Signal was altered even though the band was out of range."