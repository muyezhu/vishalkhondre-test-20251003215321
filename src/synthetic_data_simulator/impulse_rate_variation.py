import numpy as np

def vary_impulse_rate(
    periodic_impulse_signal: np.ndarray,
    variation_range_percent: float,
    impulse_interval_samples: int
) -> np.ndarray:
    """
    Simulates irregular spacing of fault impulses by varying their repetition rate.

    Args:
        periodic_impulse_signal (np.ndarray): A time-domain signal with periodic impulses.
        variation_range_percent (float): The range of variation (jitter) as a percentage of the impulse interval (e.g., 5 for ±5%).
        impulse_interval_samples (int): The number of samples in one impulse interval.

    Returns:
        np.ndarray: A time-domain signal with variable impulse spacing.
    """
    if not (0 <= variation_range_percent <= 100):
        raise ValueError("Variation range must be between 0 and 100.")
    if impulse_interval_samples <= 0:
        raise ValueError("Impulse interval must be positive.")

    if np.all(periodic_impulse_signal == 0):
        return periodic_impulse_signal.copy()

    # Find the locations of the impulses using adaptive threshold
    # A simple way is to find peaks. Assuming impulses are sharp peaks.
    from scipy.signal import find_peaks
    
    signal_max = np.max(np.abs(periodic_impulse_signal))
    signal_std = np.std(periodic_impulse_signal)
    
    # Use adaptive threshold: higher of 50% of max or 3 standard deviations above mean
    threshold = max(signal_max * 0.5, 3 * signal_std)
    
    peaks, properties = find_peaks(periodic_impulse_signal, height=threshold, distance=impulse_interval_samples // 2)

    if len(peaks) < 2:
        # Not enough impulses to vary the rate - return original signal
        return periodic_impulse_signal.copy()

    varied_signal = np.zeros_like(periodic_impulse_signal)
    
    # The maximum shift in samples
    max_shift = int(impulse_interval_samples * (variation_range_percent / 100.0))
    
    # The first impulse can stay where it is, or be shifted as well.
    # Let's keep the first one fixed for simplicity.
    
    current_pos = peaks[0]
    # We need to copy the shape of the impulse. Let's assume the impulse is a single sample spike for simplicity.
    # A more advanced version would copy the waveform of the impulse.
    impulse_amplitude = periodic_impulse_signal[peaks[0]]
    varied_signal[current_pos] = impulse_amplitude

    for i in range(1, len(peaks)):
        # Calculate random shift for the next impulse
        shift = np.random.randint(-max_shift, max_shift + 1)
        
        # New position is the ideal periodic position + shift
        ideal_next_pos = peaks[0] + i * impulse_interval_samples
        new_pos = ideal_next_pos + shift
        
        if 0 <= new_pos < len(varied_signal):
            # For simplicity, we just place a spike. If impulses have a shape, we would copy it.
            varied_signal[new_pos] = periodic_impulse_signal[peaks[i]]

    return varied_signal