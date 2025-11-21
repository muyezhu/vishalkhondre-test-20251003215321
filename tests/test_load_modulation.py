import numpy as np
import pytest
from scipy.signal import hilbert
from src.synthetic_data_simulator.load_modulation import modulate_load

@pytest.fixture
def sample_signal():
    """Generate a sample sine wave signal."""
    fs = 10000
    t = np.arange(0, 1, 1/fs)
    return np.sin(2 * np.pi * 200 * t)  # 200 Hz carrier wave

def test_load_modulation_envelope(sample_signal):
    """Test that the amplitude envelope varies as expected."""
    fs = 10000
    modulation_percent = 20.0
    mod_factor = modulation_percent / 100.0
    
    modulated_signal = modulate_load(sample_signal, modulation_percent, sampling_rate=fs)
    
    # Use Hilbert transform to get the analytical signal and the envelope
    analytical_signal = hilbert(modulated_signal)
    envelope = np.abs(analytical_signal)
    
    # The envelope of the original signal is ~1.0
    # With abs(sin) modulation, envelope varies from 1.0 to (1 + mod_factor)
    # We check the max and min of the envelope
    # There can be some transient effects at the start/end, so we check the middle part
    middle_envelope = envelope[1000:-1000]
    
    # Max should be around 1 + mod_factor
    assert np.isclose(np.max(middle_envelope), 1 + mod_factor, rtol=0.05)
    # Min should be around 1.0 (baseline, since it's one-sided modulation)
    assert np.isclose(np.min(middle_envelope), 1.0, rtol=0.1)

def test_load_modulation_waveform_correlation(sample_signal):
    """Test that the underlying waveform shape is preserved."""
    fs = 10000
    modulation_percent = 30.0
    
    modulated_signal = modulate_load(sample_signal, modulation_percent, sampling_rate=fs)
    
    # Demodulate the signal by dividing by the envelope to recover the carrier
    t = np.arange(len(sample_signal)) / fs
    modulating_freq = 1.0 # default
    mod_factor = modulation_percent / 100.0
    # Match the implementation: abs(sin) creates one-sided modulation
    envelope = 1 + mod_factor * np.abs(np.sin(np.pi * modulating_freq * t))
    demodulated_signal = modulated_signal / envelope
    
    # The correlation between the original and demodulated signal should be high
    correlation = np.corrcoef(sample_signal, demodulated_signal)[0, 1]
    assert correlation > 0.99

def test_invalid_inputs(sample_signal):
    """Test that invalid inputs raise ValueErrors."""
    with pytest.raises(ValueError):
        modulate_load(sample_signal, -10) # Negative modulation percent
    with pytest.raises(ValueError):
        modulate_load(sample_signal, 110) # Modulation percent > 100
    with pytest.raises(ValueError):
        modulate_load(sample_signal, 20, modulating_freq=-1) # Negative modulating freq

def test_zero_signal():
    """Test modulation on a zero signal."""
    zero_signal = np.zeros(1000)
    modulated_signal = modulate_load(zero_signal, 20)
    assert np.all(modulated_signal == 0)