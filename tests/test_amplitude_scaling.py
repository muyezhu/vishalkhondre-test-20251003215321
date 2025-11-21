import numpy as np
import pytest
from src.synthetic_data_simulator.amplitude_scaling import scale_amplitude

@pytest.fixture
def sample_signal():
    """Generate a sample sine wave signal."""
    fs = 1000  # Sampling frequency
    t = np.arange(0, 1, 1/fs)  # Time vector
    return np.sin(2 * np.pi * 50 * t)  # 50 Hz sine wave

def test_scale_amplitude_rms(sample_signal):
    """Test if the RMS value is scaled correctly."""
    scaling_factor = 1.5
    original_rms = np.sqrt(np.mean(sample_signal**2))
    
    scaled_signal = scale_amplitude(sample_signal, scaling_factor)
    scaled_rms = np.sqrt(np.mean(scaled_signal**2))
    
    expected_rms = original_rms * scaling_factor
    assert np.isclose(scaled_rms, expected_rms, rtol=1e-5), f"RMS scaling failed: expected {expected_rms}, got {scaled_rms}"

def test_scale_amplitude_waveform_shape(sample_signal):
    """Test if the waveform shape is preserved after scaling."""
    scaling_factor = 2.0
    scaled_signal = scale_amplitude(sample_signal, scaling_factor)
    
    # The correlation coefficient should be 1.0 for perfect shape preservation
    correlation_matrix = np.corrcoef(sample_signal, scaled_signal)
    correlation_coefficient = correlation_matrix[0, 1]
    
    assert correlation_coefficient > 0.99, f"Waveform shape not preserved. Correlation: {correlation_coefficient}"

def test_scale_amplitude_zero_signal():
    """Test scaling a zero signal."""
    zero_signal = np.zeros(100)
    scaled_signal = scale_amplitude(zero_signal, 1.5)
    assert np.all(scaled_signal == 0), "Scaling a zero signal should result in a zero signal."

def test_scale_amplitude_invalid_factor():
    """Test that a non-positive scaling factor raises a ValueError."""
    signal = np.array([1, 2, 3])
    with pytest.raises(ValueError):
        scale_amplitude(signal, -1.0)
    with pytest.raises(ValueError):
        scale_amplitude(signal, 0)

@pytest.mark.parametrize("scaling_factor", [0.5, 1.0, 2.0])
def test_scale_amplitude_various_factors(sample_signal, scaling_factor):
    """Test scaling with various valid factors."""
    original_rms = np.sqrt(np.mean(sample_signal**2))
    
    scaled_signal = scale_amplitude(sample_signal, scaling_factor)
    scaled_rms = np.sqrt(np.mean(scaled_signal**2))
    
    expected_rms = original_rms * scaling_factor
    assert np.isclose(scaled_rms, expected_rms, rtol=1e-5)

def test_scale_amplitude_invalid_input_type():
    """Test that non-numpy array inputs are rejected."""
    with pytest.raises(TypeError, match="must be a numpy array"):
        scale_amplitude([1, 2, 3], 1.5)

def test_scale_amplitude_empty_signal():
    """Test that empty signals are rejected."""
    with pytest.raises(ValueError, match="must not be empty"):
        scale_amplitude(np.array([]), 1.5)

def test_scale_amplitude_nan_signal():
    """Test that signals with NaN are rejected."""
    signal = np.array([1.0, np.nan, 3.0])
    with pytest.raises(ValueError, match="NaN or infinite"):
        scale_amplitude(signal, 1.5)

def test_scale_amplitude_inf_signal():
    """Test that signals with infinity are rejected."""
    signal = np.array([1.0, np.inf, 3.0])
    with pytest.raises(ValueError, match="NaN or infinite"):
        scale_amplitude(signal, 1.5)

def test_scale_amplitude_near_zero_signal():
    """Test scaling a near-zero signal."""
    near_zero_signal = np.array([1e-100, 1e-100, 1e-100])
    scaled_signal = scale_amplitude(near_zero_signal, 1.5)
    # Should return a copy of the signal unchanged
    assert np.allclose(scaled_signal, near_zero_signal)