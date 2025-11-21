"""
Validation utilities for synthetic data simulator.

This module provides common validation functions to ensure input data
quality and prevent invalid operations.
"""
import numpy as np


def validate_signal(signal: np.ndarray, signal_name: str = "signal") -> None:
    """
    Validates that a signal is appropriate for processing.
    
    Args:
        signal (np.ndarray): The signal to validate.
        signal_name (str): Name of the signal for error messages.
    
    Raises:
        TypeError: If signal is not a numpy array.
        ValueError: If signal is empty or contains invalid values.
    """
    if not isinstance(signal, np.ndarray):
        raise TypeError(f"{signal_name} must be a numpy array.")
    
    if signal.size == 0:
        raise ValueError(f"{signal_name} must not be empty.")
    
    if not np.isfinite(signal).all():
        raise ValueError(f"{signal_name} contains NaN or infinite values.")


def validate_percentage(value: float, param_name: str = "percentage") -> None:
    """
    Validates that a percentage value is in the valid range [0, 100].
    
    Args:
        value (float): The percentage value to validate.
        param_name (str): Name of the parameter for error messages.
    
    Raises:
        ValueError: If value is not between 0 and 100.
    """
    if not (0 <= value <= 100):
        raise ValueError(f"{param_name} must be between 0 and 100.")


def validate_positive(value: float, param_name: str = "value") -> None:
    """
    Validates that a value is positive.
    
    Args:
        value (float): The value to validate.
        param_name (str): Name of the parameter for error messages.
    
    Raises:
        ValueError: If value is not positive.
    """
    if value <= 0:
        raise ValueError(f"{param_name} must be positive.")


def validate_sampling_rate(sampling_rate: int, signal_length: int = None) -> None:
    """
    Validates that a sampling rate is appropriate.
    
    Args:
        sampling_rate (int): The sampling rate in Hz.
        signal_length (int, optional): Length of the signal for additional validation.
    
    Raises:
        ValueError: If sampling rate is invalid.
    """
    if sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive.")
    
    # Check for unreasonably high sampling rates (likely an error)
    if sampling_rate > 1e9:  # 1 GHz
        raise ValueError("Sampling rate is unreasonably high (> 1 GHz).")
    
    # Check for unreasonably low sampling rates
    if sampling_rate < 1:
        raise ValueError("Sampling rate must be at least 1 Hz.")


def validate_frequency_band(band_low: float, band_high: float, nyquist_freq: float = None) -> None:
    """
    Validates that a frequency band is properly defined.
    
    Args:
        band_low (float): Lower frequency bound in Hz.
        band_high (float): Upper frequency bound in Hz.
        nyquist_freq (float, optional): Nyquist frequency for range checking.
    
    Raises:
        ValueError: If frequency band is invalid.
    """
    if band_low < 0:
        raise ValueError("Lower frequency bound must be non-negative.")
    
    if band_high <= band_low:
        raise ValueError("Upper frequency bound must be greater than lower frequency bound.")
    
    if nyquist_freq is not None and band_low >= nyquist_freq:
        raise ValueError(f"Lower frequency bound ({band_low} Hz) must be below Nyquist frequency ({nyquist_freq} Hz).")
