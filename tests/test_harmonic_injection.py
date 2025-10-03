import numpy as np
import pytest
from src.synthetic_data_simulator.harmonic_injection import inject_harmonics

@pytest.fixture
def sample_fft_with_bpfi():
    """Generate a sample FFT with a peak at a known BPFI."""
    fs = 10000
    t = np.arange(0, 1, 1/fs)
    bpfi_freq = 250  # Hz
    signal = np.sin(2 * np.pi * bpfi_freq * t)
    fft_signal = np.fft.rfft(signal)
    return fft_signal, bpfi_freq, fs

def test_inject_harmonics_peak_creation(sample_fft_with_bpfi):
    """Test that harmonic peaks are created at the correct frequencies."""
    fft_signal, bpfi, fs = sample_fft_with_bpfi
    harmonic_multipliers = [2, 3, 4]
    
    modified_fft = inject_harmonics(fft_signal, bpfi, harmonic_multipliers, fs)
    
    n = (len(fft_signal) - 1) * 2
    freqs = np.fft.rfftfreq(n, 1/fs)
    
    original_bpfi_index = np.argmin(np.abs(freqs - bpfi))
    original_bpfi_amplitude = np.abs(fft_signal[original_bpfi_index])

    for m in harmonic_multipliers:
        harmonic_freq = bpfi * m
        harmonic_index = np.argmin(np.abs(freqs - harmonic_freq))
        
        # Check that the amplitude at the harmonic frequency is larger than it was
        assert np.abs(modified_fft[harmonic_index]) > np.abs(fft_signal[harmonic_index])
        
        # Check that the added amplitude is significant
        added_amplitude = np.abs(modified_fft[harmonic_index]) - np.abs(fft_signal[harmonic_index])
        expected_amplitude = original_bpfi_amplitude * 0.10 # default is 10%
        assert np.isclose(added_amplitude, expected_amplitude, rtol=1e-5)

def test_no_false_peaks_introduced(sample_fft_with_bpfi):
    """Test that no peaks are introduced at non-harmonic frequencies."""
    fft_signal, bpfi, fs = sample_fft_with_bpfi
    harmonic_multipliers = [2, 3]
    
    modified_fft = inject_harmonics(fft_signal, bpfi, harmonic_multipliers, fs)
    
    n = (len(fft_signal) - 1) * 2
    freqs = np.fft.rfftfreq(n, 1/fs)
    
    # Check frequencies that are not harmonics
    non_harmonic_freqs = [bpfi * 1.5, bpfi * 2.5, bpfi * 5]
    for freq in non_harmonic_freqs:
        idx = np.argmin(np.abs(freqs - freq))
        # The amplitude at these frequencies should not have changed
        assert np.isclose(np.abs(modified_fft[idx]), np.abs(fft_signal[idx]), atol=1e-9)

def test_inject_harmonics_invalid_bpfi(sample_fft_with_bpfi):
    """Test that a non-positive BPFI raises a ValueError."""
    fft_signal, _, fs = sample_fft_with_bpfi
    with pytest.raises(ValueError):
        inject_harmonics(fft_signal, -250, [2, 3], fs)
    with pytest.raises(ValueError):
        inject_harmonics(fft_signal, 0, [2, 3], fs)

def test_inject_harmonics_no_bpfi_peak():
    """Test harmonic injection when the base signal has no BPFI peak."""
    fs = 10000
    t = np.arange(0, 1, 1/fs)
    signal = np.sin(2 * np.pi * 100 * t) # A signal without the BPFI frequency
    fft_signal = np.fft.rfft(signal)
    bpfi = 250
    harmonic_multipliers = [2, 3]

    modified_fft = inject_harmonics(fft_signal, bpfi, harmonic_multipliers, fs)

    n = (len(fft_signal) - 1) * 2
    freqs = np.fft.rfftfreq(n, 1/fs)

    # The function should still add harmonics based on a fraction of the max signal amplitude
    max_amplitude = np.max(np.abs(fft_signal))
    expected_amplitude = max_amplitude * 0.1 * 0.1 # 10% of max_amp * 10% harmonic_amp_percent

    for m in harmonic_multipliers:
        harmonic_freq = bpfi * m
        harmonic_index = np.argmin(np.abs(freqs - harmonic_freq))
        added_amplitude = np.abs(modified_fft[harmonic_index]) - np.abs(fft_signal[harmonic_index])
        assert np.isclose(added_amplitude, expected_amplitude, rtol=1e-5)