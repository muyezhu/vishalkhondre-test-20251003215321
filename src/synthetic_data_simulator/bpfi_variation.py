import numpy as np

def vary_bpfi(
    fft_signal: np.ndarray,
    bpfi: float,
    variation_percent: float,
    sampling_rate: int
) -> tuple[np.ndarray, float]:
    """
    Simulates frequency drift by varying the BPFI within a given percentage.

    Args:
        fft_signal (np.ndarray): The input FFT spectrum.
        bpfi (float): The original BPFI in Hz.
        variation_percent (float): The percentage by which to vary the BPFI (e.g., 2.0 for ±2%).
        sampling_rate (int): The sampling rate of the original signal.

    Returns:
        tuple[np.ndarray, float]: A tuple containing the modified FFT spectrum and the new BPFI frequency.
    """
    if not (-100 < variation_percent < 100):
        raise ValueError("Variation percentage must be between -100 and 100.")
    if bpfi <= 0:
        raise ValueError("BPFI must be positive.")

    n = len(fft_signal)
    original_signal_len = (n - 1) * 2 if n > 1 else 0
    if original_signal_len <= 0:
        return fft_signal.copy(), bpfi

    freqs = np.fft.rfftfreq(original_signal_len, 1 / sampling_rate)
    modified_fft = fft_signal.copy()

    # Calculate the new BPFI frequency
    new_bpfi = bpfi * (1 + variation_percent / 100.0)
    
    if new_bpfi > sampling_rate / 2 or new_bpfi <= 0:
        # If the new BPFI is out of bounds, do not modify the signal
        return modified_fft, bpfi

    # Find the original and new BPFI indices
    original_bpfi_index = np.argmin(np.abs(freqs - bpfi))
    new_bpfi_index = np.argmin(np.abs(freqs - new_bpfi))

    if original_bpfi_index == new_bpfi_index:
        # No change needed if the index remains the same
        return modified_fft, new_bpfi

    # Move the BPFI peak to the new location
    # This simple implementation moves the energy. A more complex one might interpolate.
    bpfi_peak_value = modified_fft[original_bpfi_index]
    modified_fft[original_bpfi_index] = 0
    modified_fft[new_bpfi_index] += bpfi_peak_value
    
    # Also shift harmonics if they exist. We assume they are at integer multiples.
    # A more robust implementation would need to identify harmonic peaks.
    for i in range(2, int((sampling_rate / 2) / bpfi)):
        original_harmonic_freq = bpfi * i
        new_harmonic_freq = new_bpfi * i
        
        if new_harmonic_freq > sampling_rate / 2:
            break
            
        original_harmonic_index = np.argmin(np.abs(freqs - original_harmonic_freq))
        new_harmonic_index = np.argmin(np.abs(freqs - new_harmonic_freq))

        if np.abs(modified_fft[original_harmonic_index]) > 0 and original_harmonic_index != new_harmonic_index:
            harmonic_peak_value = modified_fft[original_harmonic_index]
            modified_fft[original_harmonic_index] = 0
            modified_fft[new_harmonic_index] += harmonic_peak_value

    return modified_fft, new_bpfi