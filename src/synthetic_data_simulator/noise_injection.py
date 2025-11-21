import numpy as np

def inject_noise(
    fft_signal: np.ndarray,
    noise_level_percent: float,
    band_low: int,
    band_high: int,
    sampling_rate: int
) -> np.ndarray:
    """
    Injects white noise into an FFT signal within a specific frequency band.

    Args:
        fft_signal (np.ndarray): The input FFT spectrum.
        noise_level_percent (float): The amplitude of the noise to add (as a percentage of the peak amplitude).
        band_low (int): The lower bound of the frequency band for noise injection (in Hz).
        band_high (int): The upper bound of the frequency band for noise injection (in Hz).
        sampling_rate (int): The sampling rate of the original signal.

    Returns:
        np.ndarray: The FFT spectrum with added noise.
    """
    if not (0 <= noise_level_percent <= 100):
        raise ValueError("Noise level must be between 0 and 100.")
    if band_low >= band_high:
        raise ValueError("Low frequency bound must be less than high frequency bound.")
    if band_low < 0:
        raise ValueError("Low frequency bound must be non-negative.")
    if sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive.")

    n = len(fft_signal)
    if n == 0:
        return fft_signal.copy()
    
    # Reconstruct original signal length (assume even length for consistency)
    original_signal_len = 2 * (n - 1) if n > 1 else 1
    freqs = np.fft.rfftfreq(original_signal_len, 1 / sampling_rate)
    
    # Find the indices corresponding to the frequency band
    band_indices = np.where((freqs >= band_low) & (freqs <= band_high))[0]

    if len(band_indices) == 0:
        return fft_signal  # No frequencies in the specified band

    # Determine the noise amplitude based on the peak in the original signal
    peak_amplitude = np.max(np.abs(fft_signal))
    noise_amplitude = peak_amplitude * (noise_level_percent / 100.0)

    # Generate white noise for the specified band
    # The noise should be complex to have both real and imaginary parts
    noise = (np.random.randn(len(band_indices)) + 1j * np.random.randn(len(band_indices))) * noise_amplitude / np.sqrt(2)

    # Add noise to the specified band
    noisy_fft_signal = fft_signal.copy()
    noisy_fft_signal[band_indices] += noise

    return noisy_fft_signal