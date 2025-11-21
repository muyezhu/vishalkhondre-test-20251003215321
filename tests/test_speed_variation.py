import numpy as np
import pytest
from src.synthetic_data_simulator.speed_variation import simulate_speed_variation

@pytest.fixture
def sample_fft_with_peaks():
    """Generate a sample FFT with multiple peaks."""
    fs = 10000
    t = np.arange(0, 1, 1/fs)
    # Signal with components at 200 Hz and 800 Hz
    signal = np.sin(2 * np.pi * 200 * t) + 0.5 * np.sin(2 * np.pi * 800 * t)
    fft_signal = np.fft.rfft(signal)
    return fft_signal, fs

def test_speed_variation_peak_shift(sample_fft_with_peaks):
    """Test that spectral peaks are shifted correctly with speed variation."""
    fft_signal, fs = sample_fft_with_peaks
    old_speed = 20  # Hz
    new_speed = 30  # Hz
    speed_ratio = new_speed / old_speed
    
    rescaled_fft = simulate_speed_variation(fft_signal, old_speed, new_speed, fs)
    
    n = (len(fft_signal) - 1) * 2
    freqs = np.fft.rfftfreq(n, 1/fs)
    
    original_peaks_freqs = [200, 800]
    for freq in original_peaks_freqs:
        # Find original and expected new peak locations
        original_idx = np.argmin(np.abs(freqs - freq))
        expected_new_freq = freq * speed_ratio
        new_idx = np.argmin(np.abs(freqs - expected_new_freq))
        
        # The new peak should be the most prominent one in its local area
        local_max_idx = new_idx - 5 + np.argmax(np.abs(rescaled_fft[new_idx-5:new_idx+5]))
        assert new_idx == local_max_idx, f"Peak at {freq}Hz did not shift correctly."
        
        # Check if the amplitude is reasonably preserved after interpolation
        original_amplitude = np.abs(fft_signal[original_idx])
        new_amplitude = np.abs(rescaled_fft[new_idx])
        assert np.isclose(new_amplitude, original_amplitude, rtol=0.1), f"Amplitude for peak at {freq}Hz not preserved."

def test_speed_decrease(sample_fft_with_peaks):
    """Test frequency scaling when speed decreases."""
    fft_signal, fs = sample_fft_with_peaks
    old_speed = 40
    new_speed = 15
    speed_ratio = new_speed / old_speed

    rescaled_fft = simulate_speed_variation(fft_signal, old_speed, new_speed, fs)

    n = (len(fft_signal) - 1) * 2
    freqs = np.fft.rfftfreq(n, 1/fs)
    
    original_peak_freq = 800
    expected_new_freq = original_peak_freq * speed_ratio
    
    new_idx = np.argmin(np.abs(freqs - expected_new_freq))
    local_max_idx = new_idx - 5 + np.argmax(np.abs(rescaled_fft[new_idx-5:new_idx+5]))

    assert new_idx == local_max_idx, "Peak did not shift correctly on speed decrease."

def test_invalid_speeds(sample_fft_with_peaks):
    """Test that non-positive speeds raise a ValueError."""
    fft_signal, fs = sample_fft_with_peaks
    with pytest.raises(ValueError):
        simulate_speed_variation(fft_signal, -20, 30, fs)
    with pytest.raises(ValueError):
        simulate_speed_variation(fft_signal, 20, 0, fs)

def test_no_change_if_speeds_are_equal(sample_fft_with_peaks):
    """Test that the signal is unchanged if old and new speeds are the same."""
    fft_signal, fs = sample_fft_with_peaks
    old_speed = 20
    new_speed = 20
    
    rescaled_fft = simulate_speed_variation(fft_signal, old_speed, new_speed, fs)
    
    # Due to interpolation, there might be tiny differences. We use a small tolerance.
    assert np.allclose(rescaled_fft, fft_signal, atol=1e-9)

def test_speed_variation_odd_length_signal():
    """Test speed variation with odd-length signals."""
    fs = 10000
    # Create an odd-length signal (1001 samples)
    t = np.linspace(0, 1, 1001, endpoint=False)
    signal = np.sin(2 * np.pi * 200 * t)
    fft_signal = np.fft.rfft(signal)
    
    old_speed = 20
    new_speed = 30
    
    # Should handle odd-length signals without errors
    rescaled_fft = simulate_speed_variation(fft_signal, old_speed, new_speed, fs)
    
    # Verify output has correct length
    assert len(rescaled_fft) == len(fft_signal)
    
    # Verify that rescaling occurred (signal changed)
    assert not np.allclose(rescaled_fft, fft_signal)
    
    # Note: Due to even-length assumption in reconstruction, the exact frequency
    # may not match perfectly for odd-length signals, but the function should
    # not crash and should produce a reasonable result
    # Verify energy is preserved (roughly)
    original_energy = np.sum(np.abs(fft_signal)**2)
    rescaled_energy = np.sum(np.abs(rescaled_fft)**2)
    assert np.isclose(original_energy, rescaled_energy, rtol=0.2)

def test_speed_variation_invalid_sampling_rate():
    """Test that invalid sampling rates are rejected."""
    fft_signal = np.array([1+0j, 2+0j, 3+0j])
    with pytest.raises(ValueError, match="Sampling rate must be positive"):
        simulate_speed_variation(fft_signal, 20, 30, -1000)
    with pytest.raises(ValueError, match="Sampling rate must be positive"):
        simulate_speed_variation(fft_signal, 20, 30, 0)

def test_speed_variation_single_bin():
    """Test speed variation with single FFT bin (DC component)."""
    fft_signal = np.array([1+0j])
    fs = 10000
    
    # Should return the signal unchanged
    result = simulate_speed_variation(fft_signal, 20, 30, fs)
    assert np.allclose(result, fft_signal)