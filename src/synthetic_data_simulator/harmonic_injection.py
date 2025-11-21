import numpy as np

def inject_harmonics(
    fft_signal: np.ndarray,
    bpfi: float,
    harmonic_multipliers: list,
    sampling_rate: int,
    harmonic_amplitude_percent: float = 10.0
) -> np.ndarray:
    """
    Injects harmonic peaks into an FFT signal at multiples of the BPFI.

    Args:
        fft_signal (np.ndarray): The input FFT spectrum.
        bpfi (float): The Ball Pass Frequency of the Inner race (in Hz).
        harmonic_multipliers (list): A list of integers representing the harmonics to add (e.g., [2, 3, 4]).
        sampling_rate (int): The sampling rate of the original signal.
        harmonic_amplitude_percent (float): The amplitude of the harmonics as a percentage of the BPFI peak.

    Returns:
        np.ndarray: The FFT spectrum with added harmonics.
    """
    if bpfi <= 0:
        raise ValueError("BPFI must be positive.")
    
    n = len(fft_signal)
    original_signal_len = (n - 1) * 2 if n > 1 else 0
    if original_signal_len <= 0:
        return fft_signal.copy()

    freqs = np.fft.rfftfreq(original_signal_len, 1 / sampling_rate)
    
    modified_fft = fft_signal.copy()
    
    # Find the index and amplitude of the fundamental BPFI peak
    bpfi_index = np.argmin(np.abs(freqs - bpfi))
    bpfi_amplitude_at_freq = np.abs(fft_signal[bpfi_index])
    
    max_amplitude = np.max(np.abs(fft_signal))
    
    # Use a small threshold to decide if the BPFI peak exists
    if max_amplitude > 0 and (bpfi_amplitude_at_freq / max_amplitude) < 1e-3:
        # BPFI peak is not significant or doesn't exist.
        # Base harmonic amplitude on a fraction of the max amplitude.
        base_amplitude = np.max(np.abs(fft_signal)) * 0.1 
        phase = 0 # Use a default phase
    else:
        # BPFI peak exists, use it as reference
        base_amplitude = bpfi_amplitude_at_freq
        phase = np.angle(fft_signal[bpfi_index])

    if base_amplitude == 0:
        return fft_signal

    harmonic_amplitude = base_amplitude * (harmonic_amplitude_percent / 100.0)

    for multiplier in harmonic_multipliers:
        harmonic_freq = bpfi * multiplier
        if harmonic_freq > sampling_rate / 2:
            continue  # Skip harmonics above Nyquist frequency

        # Find the index for the harmonic frequency
        harmonic_index = np.argmin(np.abs(freqs - harmonic_freq))
        
        # Add the harmonic peak
        modified_fft[harmonic_index] += harmonic_amplitude * np.exp(1j * phase)

    return modified_fft