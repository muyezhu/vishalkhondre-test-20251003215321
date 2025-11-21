import numpy as np
import pytest
from src.synthetic_data_simulator.sideband_modulation import modulate_sidebands

@pytest.fixture
def sample_fft_with_carrier():
    """Generate a sample FFT with a peak at a known carrier frequency."""
    fs = 10000
    t = np.arange(0, 1, 1/fs)
    carrier_freq = 600  # Hz
    signal = np.sin(2 * np.pi * carrier_freq * t)
    fft_signal = np.fft.rfft(signal)
    return fft_signal, carrier_freq, fs

def test_modulate_sidebands_placement(sample_fft_with_carrier):
    """Test that sidebands are placed symmetrically around the carrier."""
    fft_signal, carrier_freq, fs = sample_fft_with_carrier
    shaft_speed = 30  # Hz
    
    modified_fft = modulate_sidebands(fft_signal, carrier_freq, shaft_speed, fs)
    
    n = (len(fft_signal) - 1) * 2
    freqs = np.fft.rfftfreq(n, 1/fs)
    
    # Expected sideband frequencies
    upper_sb_freq = carrier_freq + shaft_speed
    lower_sb_freq = carrier_freq - shaft_speed
    
    upper_sb_index = np.argmin(np.abs(freqs - upper_sb_freq))
    lower_sb_index = np.argmin(np.abs(freqs - lower_sb_freq))
    
    # Check that amplitude has increased at sideband frequencies
    assert np.abs(modified_fft[upper_sb_index]) > np.abs(fft_signal[upper_sb_index])
    assert np.abs(modified_fft[lower_sb_index]) > np.abs(fft_signal[lower_sb_index])

def test_modulate_sidebands_amplitude(sample_fft_with_carrier):
    """Test that sidebands have the correct amplitude."""
    fft_signal, carrier_freq, fs = sample_fft_with_carrier
    shaft_speed = 30
    sideband_amplitude_percent = 20.0

    modified_fft = modulate_sidebands(fft_signal, carrier_freq, shaft_speed, fs, sideband_amplitude_percent)

    n = (len(fft_signal) - 1) * 2
    freqs = np.fft.rfftfreq(n, 1/fs)
    
    carrier_index = np.argmin(np.abs(freqs - carrier_freq))
    carrier_amplitude = np.abs(fft_signal[carrier_index])
    expected_sideband_amplitude = carrier_amplitude * (sideband_amplitude_percent / 100.0)

    upper_sb_freq = carrier_freq + shaft_speed
    upper_sb_index = np.argmin(np.abs(freqs - upper_sb_freq))
    added_upper_amplitude = np.abs(modified_fft[upper_sb_index]) - np.abs(fft_signal[upper_sb_index])
    
    assert np.isclose(added_upper_amplitude, expected_sideband_amplitude, rtol=1e-5)

def test_no_carrier_peak(sample_fft_with_carrier):
    """Test that no sidebands are added if the carrier peak is absent."""
    fft_signal, _, fs = sample_fft_with_carrier
    # Use a carrier frequency where there is no peak
    carrier_freq = 1000
    shaft_speed = 30
    
    modified_fft = modulate_sidebands(fft_signal, carrier_freq, shaft_speed, fs)
    
    assert np.allclose(fft_signal, modified_fft), "Signal was modified even though no carrier peak was present."

def test_invalid_inputs(sample_fft_with_carrier):
    """Test that invalid inputs raise ValueErrors."""
    fft_signal, carrier_freq, fs = sample_fft_with_carrier
    with pytest.raises(ValueError):
        modulate_sidebands(fft_signal, -carrier_freq, 30, fs)
    with pytest.raises(ValueError):
        modulate_sidebands(fft_signal, carrier_freq, -30, fs)
    with pytest.raises(ValueError):
        modulate_sidebands(fft_signal, carrier_freq, 0, fs)