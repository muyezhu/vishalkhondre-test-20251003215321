import numpy as np
import pytest
from src.synthetic_data_simulator.validation import (
    validate_signal,
    validate_percentage,
    validate_positive,
    validate_sampling_rate,
    validate_frequency_band
)


def test_validate_signal_valid():
    """Test that valid signals pass validation."""
    signal = np.array([1.0, 2.0, 3.0])
    validate_signal(signal)  # Should not raise


def test_validate_signal_not_array():
    """Test that non-numpy arrays are rejected."""
    with pytest.raises(TypeError, match="must be a numpy array"):
        validate_signal([1, 2, 3])


def test_validate_signal_empty():
    """Test that empty signals are rejected."""
    with pytest.raises(ValueError, match="must not be empty"):
        validate_signal(np.array([]))


def test_validate_signal_nan():
    """Test that signals with NaN are rejected."""
    signal = np.array([1.0, np.nan, 3.0])
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_signal(signal)


def test_validate_signal_inf():
    """Test that signals with infinity are rejected."""
    signal = np.array([1.0, np.inf, 3.0])
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_signal(signal)


def test_validate_percentage_valid():
    """Test that valid percentages pass validation."""
    validate_percentage(50.0)
    validate_percentage(0.0)
    validate_percentage(100.0)


def test_validate_percentage_negative():
    """Test that negative percentages are rejected."""
    with pytest.raises(ValueError, match="must be between 0 and 100"):
        validate_percentage(-1.0)


def test_validate_percentage_over_100():
    """Test that percentages over 100 are rejected."""
    with pytest.raises(ValueError, match="must be between 0 and 100"):
        validate_percentage(101.0)


def test_validate_positive_valid():
    """Test that positive values pass validation."""
    validate_positive(1.0)
    validate_positive(0.001)
    validate_positive(1000.0)


def test_validate_positive_zero():
    """Test that zero is rejected."""
    with pytest.raises(ValueError, match="must be positive"):
        validate_positive(0.0)


def test_validate_positive_negative():
    """Test that negative values are rejected."""
    with pytest.raises(ValueError, match="must be positive"):
        validate_positive(-1.0)


def test_validate_sampling_rate_valid():
    """Test that valid sampling rates pass validation."""
    validate_sampling_rate(10000)
    validate_sampling_rate(1)
    validate_sampling_rate(100000)


def test_validate_sampling_rate_zero():
    """Test that zero sampling rate is rejected."""
    with pytest.raises(ValueError, match="must be positive"):
        validate_sampling_rate(0)


def test_validate_sampling_rate_negative():
    """Test that negative sampling rates are rejected."""
    with pytest.raises(ValueError, match="must be positive"):
        validate_sampling_rate(-1000)


def test_validate_sampling_rate_too_high():
    """Test that unreasonably high sampling rates are rejected."""
    with pytest.raises(ValueError, match="unreasonably high"):
        validate_sampling_rate(int(2e9))


def test_validate_frequency_band_valid():
    """Test that valid frequency bands pass validation."""
    validate_frequency_band(100.0, 1000.0)
    validate_frequency_band(0.0, 5000.0, nyquist_freq=10000.0)


def test_validate_frequency_band_inverted():
    """Test that inverted frequency bands are rejected."""
    with pytest.raises(ValueError, match="greater than lower"):
        validate_frequency_band(1000.0, 100.0)


def test_validate_frequency_band_negative():
    """Test that negative frequency bounds are rejected."""
    with pytest.raises(ValueError, match="non-negative"):
        validate_frequency_band(-100.0, 1000.0)


def test_validate_frequency_band_above_nyquist():
    """Test that bands above Nyquist are rejected."""
    with pytest.raises(ValueError, match="below Nyquist"):
        validate_frequency_band(6000.0, 7000.0, nyquist_freq=5000.0)
