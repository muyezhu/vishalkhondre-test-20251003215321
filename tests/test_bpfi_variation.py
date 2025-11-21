import numpy as np
import pytest
from src.synthetic_data_simulator.bpfi_variation import vary_bpfi
from src.synthetic_data_simulator.harmonic_injection import inject_harmonics

@pytest.fixture
def sample_fft_with_harmonics():
    """Generate a sample FFT with BPFI and harmonics."""
    fs = 10000
    t = np.arange(0, 1, 1/fs)
    bpfi_freq = 500  # Hz
    
    # Create a signal with a fundamental frequency
    signal = np.sin(2 * np.pi * bpfi_freq * t)
    fft_signal = np.fft.rfft(signal)
    
    # Add some harmonics
    harmonic_multipliers = [2, 3]
    fft_with_harmonics = inject_harmonics(fft_signal, bpfi_freq, harmonic_multipliers, fs, harmonic_amplitude_percent=50.0)
    
    return fft_with_harmonics, bpfi_freq, fs

def test_vary_bpfi_peak_shift(sample_fft_with_harmonics):
    """Test that the BPFI peak is shifted correctly."""
    fft_signal, bpfi, fs = sample_fft_with_harmonics
    variation_percent = 2.0  # +2% shift
    
    modified_fft, new_bpfi = vary_bpfi(fft_signal, bpfi, variation_percent, fs)
    
    n = (len(fft_signal) - 1) * 2
    freqs = np.fft.rfftfreq(n, 1/fs)
    
    expected_new_bpfi = bpfi * (1 + variation_percent / 100.0)
    assert np.isclose(new_bpfi, expected_new_bpfi)
    
    original_bpfi_index = np.argmin(np.abs(freqs - bpfi))
    new_bpfi_index = np.argmin(np.abs(freqs - new_bpfi))
    
    # The peak at the old BPFI location should be gone (or very small)
    assert np.abs(modified_fft[original_bpfi_index]) < 1e-9
    
    # A new peak should exist at the new BPFI location
    assert np.abs(modified_fft[new_bpfi_index]) > 0
    # And its amplitude should match the original peak's amplitude
    assert np.isclose(np.abs(modified_fft[new_bpfi_index]), np.abs(fft_signal[original_bpfi_index]))

def test_vary_bpfi_harmonic_shift(sample_fft_with_harmonics):
    """Test that harmonics are also shifted proportionally."""
    fft_signal, bpfi, fs = sample_fft_with_harmonics
    variation_percent = -1.5  # -1.5% shift
    
    modified_fft, new_bpfi = vary_bpfi(fft_signal, bpfi, variation_percent, fs)
    
    n = (len(fft_signal) - 1) * 2
    freqs = np.fft.rfftfreq(n, 1/fs)
    
    for m in [2, 3]:
        original_harmonic_freq = bpfi * m
        new_harmonic_freq = new_bpfi * m
        
        original_harmonic_index = np.argmin(np.abs(freqs - original_harmonic_freq))
        new_harmonic_index = np.argmin(np.abs(freqs - new_harmonic_freq))
        
        # The peak at the old harmonic location should be gone
        assert np.abs(modified_fft[original_harmonic_index]) < 1e-9
        
        # The new peak should have the original amplitude
        assert np.isclose(np.abs(modified_fft[new_harmonic_index]), np.abs(fft_signal[original_harmonic_index]))

def test_vary_bpfi_invalid_inputs(sample_fft_with_harmonics):
    """Test that invalid inputs raise ValueErrors."""
    fft_signal, bpfi, fs = sample_fft_with_harmonics
    with pytest.raises(ValueError):
        vary_bpfi(fft_signal, bpfi, 150, fs) # Variation > 100%
    with pytest.raises(ValueError):
        vary_bpfi(fft_signal, -bpfi, 2.0, fs) # Negative BPFI

def test_no_unrelated_frequencies_affected(sample_fft_with_harmonics):
    """Test that unrelated frequency components are not affected."""
    fft_signal, bpfi, fs = sample_fft_with_harmonics
    
    # Add an unrelated peak
    unrelated_freq = 1200 # Hz
    unrelated_index = np.argmin(np.abs(np.fft.rfftfreq((len(fft_signal) - 1) * 2, 1/fs) - unrelated_freq))
    fft_signal[unrelated_index] = 100 
    
    original_unrelated_amplitude = np.abs(fft_signal[unrelated_index])
    
    modified_fft, _ = vary_bpfi(fft_signal, bpfi, 2.0, fs)
    
    # The unrelated peak should be unchanged
    assert np.isclose(np.abs(modified_fft[unrelated_index]), original_unrelated_amplitude)