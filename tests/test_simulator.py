import numpy as np
import pytest
from src.synthetic_data_simulator.simulator import Simulator

@pytest.fixture
def base_signal():
    """Generate a base signal for the simulator."""
    fs = 10000
    t = np.arange(0, 1, 1/fs)
    signal = np.sin(2 * np.pi * 100 * t) + 0.5 * np.sin(2 * np.pi * 300 * t)
    return signal, fs

def test_simulator_chaining(base_signal):
    """Test the chaining of multiple transformation methods."""
    signal, fs = base_signal
    simulator = Simulator(signal, fs)
    
    original_rms = np.sqrt(np.mean(signal**2))
    
    simulator.scale_amplitude(1.5)
    simulator.inject_noise(5.0, 800, 1200)
    
    # Check that both transformations were applied
    
    # 1. Check scaling
    new_rms = np.sqrt(np.mean(simulator.get_signal()**2))
    # Noise adds power, so the new RMS should be slightly higher than just scaling
    assert new_rms > original_rms * 1.5 
    
    # 2. Check noise injection
    fft_original_scaled = np.fft.rfft(signal * 1.5)
    fft_final = simulator.get_fft_signal()
    freqs = np.fft.rfftfreq((len(signal)), 1/fs)
    noise_band_indices = np.where((freqs >= 800) & (freqs <= 1200))[0]
    
    # The signal should have changed in the noise band
    assert not np.allclose(fft_original_scaled[noise_band_indices], fft_final[noise_band_indices])
    
    # 3. Check metadata
    assert len(simulator.get_metadata()) == 2
    assert "scaling" in simulator.get_metadata()[0]
    assert "noise" in simulator.get_metadata()[1]

def test_time_and_fft_sync(base_signal):
    """Test that time-domain and frequency-domain signals are kept in sync."""
    signal, fs = base_signal
    simulator = Simulator(signal, fs)
    
    # Apply a time-domain operation
    simulator.scale_amplitude(2.0)
    
    # The FFT should reflect this change
    expected_fft = np.fft.rfft(signal * 2.0)
    assert np.allclose(simulator.get_fft_signal(), expected_fft, atol=1e-9)
    
    # Apply a frequency-domain operation
    simulator.inject_noise(5.0, 500, 600)
    
    # The time-domain signal should reflect this change
    expected_time_signal = np.fft.irfft(simulator.get_fft_signal(), n=len(signal))
    assert np.allclose(simulator.get_signal(), expected_time_signal, atol=1e-9)

def test_metadata_logging(base_signal):
    """Test that metadata is logged correctly for each operation."""
    signal, fs = base_signal
    simulator = Simulator(signal, fs)
    
    simulator.inject_harmonics(100, [2, 3])
    simulator.modulate_load(20)
    
    metadata = simulator.get_metadata()
    assert len(metadata) == 2
    assert "harmonics" in metadata[0]
    assert "load modulation" in metadata[1]

def test_simulator_getters(base_signal):
    """Test the getter methods of the simulator."""
    signal, fs = base_signal
    simulator = Simulator(signal, fs)

    # get_signal() should return a copy, not a reference
    time_signal_copy = simulator.get_signal()
    time_signal_copy[0] = 999
    assert simulator.get_signal()[0] != 999
    
    # get_fft_signal() should return a copy
    fft_signal_copy = simulator.get_fft_signal()
    fft_signal_copy[0] = 999
    assert simulator.get_fft_signal()[0] != 999
    
    assert isinstance(simulator.get_metadata(), list)