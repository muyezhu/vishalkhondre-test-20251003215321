import numpy as np

def scale_amplitude(signal: np.ndarray, scaling_factor: float) -> np.ndarray:
    """
    Scales the amplitude of a time-domain signal by a given factor.

    Args:
        signal (np.ndarray): The input time-domain signal.
        scaling_factor (float): The factor by which to scale the signal's amplitude.

    Returns:
        np.ndarray: The scaled time-domain signal.
    """
    if scaling_factor <= 0:
        raise ValueError("Scaling factor must be positive.")
    
    # Calculate the original RMS of the signal
    original_rms = np.sqrt(np.mean(signal**2))
    
    # If the original RMS is zero, we cannot scale it.
    if original_rms == 0:
        return signal
    
    # Calculate the desired RMS
    target_rms = original_rms * scaling_factor
    
    # Scale the signal
    scaled_signal = signal * (target_rms / original_rms)
    
    return scaled_signal