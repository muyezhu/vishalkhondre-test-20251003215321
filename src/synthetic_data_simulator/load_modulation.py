import numpy as np

def modulate_load(
    signal: np.ndarray,
    modulation_percent: float,
    modulating_freq: float = 1.0,
    sampling_rate: int = 10000
) -> np.ndarray:
    """
    Simulates varying load conditions by modulating the amplitude of a time-domain signal.

    Args:
        signal (np.ndarray): The input time-domain signal.
        modulation_percent (float): The percentage of amplitude modulation (e.g., 20 for ±20%).
        modulating_freq (float): The frequency of the load variation cycle in Hz.
        sampling_rate (int): The sampling rate of the signal.

    Returns:
        np.ndarray: The signal with load-based amplitude modulation.
    """
    if not (0 <= modulation_percent <= 100):
        raise ValueError("Modulation percentage must be between 0 and 100.")
    if modulating_freq <= 0:
        raise ValueError("Modulating frequency must be positive.")

    num_samples = len(signal)
    if num_samples == 0:
        return signal.copy()

    t = np.arange(num_samples) / sampling_rate
    
    # Create a sinusoidal modulation envelope.
    # Based on the spec example: "Normal Amplitude: 1.0g, Load Modulation: 20% -> 1.2g"
    # This indicates a one-sided increase: from 1.0 to 1.0 + modulation_percent/100
    # We use a rectified sine wave: (1 + abs(sin)) varies from 1 to 2, scaled to get desired range
    mod_factor = modulation_percent / 100.0
    
    # Option 1: Symmetric modulation (varies ±mod_factor around 1.0)
    # envelope = 1 + mod_factor * np.sin(2 * np.pi * modulating_freq * t)
    
    # Option 2: One-sided modulation matching spec (varies from 1.0 to 1.0 + mod_factor)
    # Using abs(sin) gives values from 0 to 1, which we scale to get 1.0 to 1.0 + mod_factor
    envelope = 1 + mod_factor * np.abs(np.sin(np.pi * modulating_freq * t))
    
    modulated_signal = signal * envelope
    
    return modulated_signal