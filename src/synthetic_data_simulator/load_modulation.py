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
    # The envelope varies between (1 - mod_factor) and (1 + mod_factor).
    mod_factor = modulation_percent / 100.0
    # We use (1 + sin) / 2 to get a signal from 0 to 1, then scale and shift.
    # A simpler way is to use a sine wave centered at 1.
    # Let's make it vary from 1 up to 1 + modulation_percent/100
    # The user story says "modulating signal amplitude 10-30%", example "Normal Amplitude: 1.0g, Load Modulation: 20% -> 1.2g"
    # This implies a one-sided modulation. Let's make the envelope go from 1.0 to (1.0 + mod_factor)
    # A simple way to achieve this is `1 + (mod_factor/2) + (mod_factor/2) * sin(...)` -> varies from 1 to 1+mod_factor
    # A simpler interpretation is that the amplitude is scaled proportionally, so the envelope is `1 + mod_factor * sin(...)`
    # Let's stick to a simple sinusoidal modulation around the original amplitude.
    # The envelope will vary from (1 - modulation_percent/100) to (1 + modulation_percent/100)
    envelope = 1 + mod_factor * np.sin(2 * np.pi * modulating_freq * t)
    
    modulated_signal = signal * envelope
    
    return modulated_signal