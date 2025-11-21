import numpy as np

def scale_amplitude(signal: np.ndarray, scaling_factor: float) -> np.ndarray:
    """
    Scales the amplitude of a time-domain signal by a given factor.

    Args:
        signal (np.ndarray): The input time-domain signal.
        scaling_factor (float): The factor by which to scale the signal's amplitude.

    Returns:
        np.ndarray: The scaled time-domain signal.
    
    Raises:
        ValueError: If scaling_factor is not positive.
        TypeError: If signal is not a numpy array.
        ValueError: If signal is empty or contains invalid values.
    """
    # Input validation
    if not isinstance(signal, np.ndarray):
        raise TypeError("Signal must be a numpy array.")
    
    if signal.size == 0:
        raise ValueError("Signal must not be empty.")
    
    if not np.isfinite(signal).all():
        raise ValueError("Signal contains NaN or infinite values.")
    
    if scaling_factor <= 0:
        raise ValueError("Scaling factor must be positive.")
    
    # Calculate the original RMS of the signal
    original_rms = np.sqrt(np.mean(signal**2))
    
    # If the original RMS is near zero (using numerical tolerance), we cannot scale it.
    if np.isclose(original_rms, 0, atol=1e-10):
        return signal.copy()
    
    # Calculate the desired RMS
    target_rms = original_rms * scaling_factor
    
    # Scale the signal
    scaled_signal = signal * (target_rms / original_rms)
    
    return scaled_signal