import numpy as np

def modulate_sidebands(
    fft_signal: np.ndarray,
    carrier_freq: float,
    shaft_speed: float,
    sampling_rate: int,
    sideband_amplitude_percent: float = 15.0
) -> np.ndarray:
    """
    Simulates amplitude modulation by injecting sidebands around a carrier frequency.

    Args:
        fft_signal (np.ndarray): The input FFT spectrum.
        carrier_freq (float): The central frequency (carrier) in Hz.
        shaft_speed (float): The shaft speed in Hz, which determines sideband spacing.
        sampling_rate (int): The sampling rate of the original signal.
        sideband_amplitude_percent (float): Amplitude of sidebands as a percentage of the carrier peak.

    Returns:
        np.ndarray: The FFT spectrum with added sidebands.
    """
    if carrier_freq <= 0 or shaft_speed <= 0:
        raise ValueError("Carrier frequency and shaft speed must be positive.")

    n = len(fft_signal)
    original_signal_len = (n - 1) * 2 if n > 1 else 0
    if original_signal_len <= 0:
        return fft_signal.copy()
        
    freqs = np.fft.rfftfreq(original_signal_len, 1 / sampling_rate)
    modified_fft = fft_signal.copy()

    # Find the carrier frequency peak and its amplitude
    carrier_index = np.argmin(np.abs(freqs - carrier_freq))
    carrier_amplitude = np.abs(modified_fft[carrier_index])

    if carrier_amplitude == 0:
        # If no carrier peak, we cannot add sidebands relative to it.
        return modified_fft

    sideband_amplitude = carrier_amplitude * (sideband_amplitude_percent / 100.0)
    carrier_phase = np.angle(modified_fft[carrier_index])

    # Define sideband frequencies (upper and lower)
    upper_sideband_freq = carrier_freq + shaft_speed
    lower_sideband_freq = carrier_freq - shaft_speed

    # Inject upper sideband
    if upper_sideband_freq < sampling_rate / 2:
        upper_sb_index = np.argmin(np.abs(freqs - upper_sideband_freq))
        modified_fft[upper_sb_index] += sideband_amplitude * np.exp(1j * carrier_phase)

    # Inject lower sideband
    if lower_sideband_freq > 0:
        lower_sb_index = np.argmin(np.abs(freqs - lower_sideband_freq))
        modified_fft[lower_sb_index] += sideband_amplitude * np.exp(1j * carrier_phase)

    return modified_fft