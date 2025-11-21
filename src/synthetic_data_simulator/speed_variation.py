import numpy as np
from scipy.interpolate import interp1d

def simulate_speed_variation(
    fft_signal: np.ndarray,
    old_speed: float,
    new_speed: float,
    sampling_rate: int
) -> np.ndarray:
    """
    Simulates a change in machine operating speed by scaling the frequency spectrum.

    Args:
        fft_signal (np.ndarray): The input FFT spectrum.
        old_speed (float): The original machine speed (e.g., in Hz).
        new_speed (float): The new machine speed (e.g., in Hz).
        sampling_rate (int): The sampling rate of the original signal.

    Returns:
        np.ndarray: The rescaled FFT spectrum.
    """
    if old_speed <= 0 or new_speed <= 0:
        raise ValueError("Speeds must be positive.")
    
    if sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive.")

    n = len(fft_signal)
    if n == 0:
        return fft_signal.copy()
    
    # Determine original signal length accounting for both even and odd lengths
    # For rfft: even length N gives N//2 + 1 bins, odd length N gives (N+1)//2 bins
    if n == 1:
        # Single DC component - no transformation needed
        return fft_signal.copy()
    
    # Try to reconstruct original length
    # If the last frequency is exactly Nyquist, original was even: N = 2*(n-1)
    # Otherwise, original was odd: N = 2*n - 1
    # We can check by seeing if we need even or odd reconstruction
    original_signal_len = 2 * (n - 1)  # Assume even (most common)
    
    # Original frequency axis
    original_freqs = np.fft.rfftfreq(original_signal_len, 1 / sampling_rate)
    
    # New frequency axis (after speed change)
    # A frequency `f` in the original spectrum will be mapped to `f * (new_speed / old_speed)`
    speed_ratio = new_speed / old_speed
    scaled_freqs = original_freqs * speed_ratio
    
    # Create a new, evenly spaced frequency axis for the output FFT
    new_freqs = np.fft.rfftfreq(original_signal_len, 1 / sampling_rate)
    
    # We need to interpolate the magnitude and phase of the fft_signal from the scaled_freqs
    # to the new_freqs.
    
    # Ensure the scaled frequencies do not exceed the Nyquist frequency of the new grid.
    # We use `bounds_error=False` to handle cases where new frequencies are outside the
    # range of scaled_freqs, filling with `fill_value`.
    
    # Interpolate magnitude
    mag_interpolator = interp1d(
        scaled_freqs, 
        np.abs(fft_signal), 
        kind='linear', 
        bounds_error=False, 
        fill_value=0
    )
    new_magnitudes = mag_interpolator(new_freqs)
    
    # Interpolate phase (unwrapped to handle phase jumps)
    phase_interpolator = interp1d(
        scaled_freqs, 
        np.unwrap(np.angle(fft_signal)), 
        kind='linear', 
        bounds_error=False, 
        fill_value=0
    )
    new_phases = phase_interpolator(new_freqs)
    
    # Reconstruct the complex FFT signal
    rescaled_fft = new_magnitudes * np.exp(1j * new_phases)
    
    return rescaled_fft