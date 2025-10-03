"""
FFT processing utilities for frequency domain analysis
"""

import numpy as np
from typing import Tuple, Optional, List
from scipy import signal as sp_signal
from scipy.fft import fft, ifft, fftfreq


class FFTProcessor:
    """Handle FFT operations and frequency domain processing"""
    
    @staticmethod
    def compute_fft(
        signal: np.ndarray,
        sampling_rate: float,
        window: Optional[str] = 'hann',
        detrend: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute FFT of signal with optional windowing
        
        Args:
            signal: Time domain signal
            sampling_rate: Sampling rate in Hz
            window: Window type ('hann', 'hamming', 'blackman', None)
            detrend: Whether to remove DC offset
            
        Returns:
            frequencies: Frequency array (positive frequencies only)
            magnitude: Magnitude spectrum
        """
        # Detrend signal
        if detrend:
            signal = signal - np.mean(signal)
            
        # Apply window
        if window:
            window_func = sp_signal.get_window(window, len(signal))
            signal = signal * window_func
            
        # Compute FFT
        fft_values = fft(signal)
        frequencies = fftfreq(len(signal), 1/sampling_rate)
        
        # Keep only positive frequencies
        positive_freq_idx = frequencies >= 0
        frequencies = frequencies[positive_freq_idx]
        magnitude = np.abs(fft_values[positive_freq_idx])
        
        # Normalize
        magnitude = magnitude / len(signal) * 2
        magnitude[0] = magnitude[0] / 2  # DC component
        
        return frequencies, magnitude
    
    @staticmethod
    def compute_ifft(
        fft_values: np.ndarray,
        sampling_rate: float
    ) -> np.ndarray:
        """
        Compute inverse FFT to get time domain signal
        
        Args:
            fft_values: Complex FFT values
            sampling_rate: Sampling rate in Hz
            
        Returns:
            time_signal: Reconstructed time domain signal
        """
        time_signal = np.real(ifft(fft_values))
        return time_signal
    
    @staticmethod
    def find_peaks(
        frequencies: np.ndarray,
        magnitude: np.ndarray,
        min_height: Optional[float] = None,
        min_distance_hz: float = 10.0,
        num_peaks: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Find peaks in frequency spectrum
        
        Args:
            frequencies: Frequency array
            magnitude: Magnitude spectrum
            min_height: Minimum peak height (auto if None)
            min_distance_hz: Minimum distance between peaks in Hz
            num_peaks: Return only top N peaks
            
        Returns:
            peak_frequencies: Frequencies of detected peaks
            peak_magnitudes: Magnitudes of detected peaks
        """
        if min_height is None:
            min_height = np.mean(magnitude) + 2 * np.std(magnitude)
            
        # Convert Hz distance to sample distance
        freq_resolution = frequencies[1] - frequencies[0]
        min_distance_samples = int(min_distance_hz / freq_resolution)
        
        # Find peaks
        peaks, properties = sp_signal.find_peaks(
            magnitude,
            height=min_height,
            distance=min_distance_samples
        )
        
        peak_frequencies = frequencies[peaks]
        peak_magnitudes = magnitude[peaks]
        
        # Sort by magnitude and return top N if requested
        if num_peaks is not None:
            sorted_idx = np.argsort(peak_magnitudes)[::-1][:num_peaks]
            peak_frequencies = peak_frequencies[sorted_idx]
            peak_magnitudes = peak_magnitudes[sorted_idx]
            
        return peak_frequencies, peak_magnitudes
    
    @staticmethod
    def get_frequency_band(
        frequencies: np.ndarray,
        magnitude: np.ndarray,
        band_low: float,
        band_high: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract frequency band from spectrum
        
        Args:
            frequencies: Frequency array
            magnitude: Magnitude spectrum
            band_low: Lower frequency limit
            band_high: Upper frequency limit
            
        Returns:
            band_frequencies: Frequencies in band
            band_magnitude: Magnitudes in band
        """
        band_mask = (frequencies >= band_low) & (frequencies <= band_high)
        return frequencies[band_mask], magnitude[band_mask]
    
    @staticmethod
    def compute_spectrum_from_complex(
        fft_complex: np.ndarray,
        sampling_rate: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert complex FFT to magnitude spectrum
        
        Args:
            fft_complex: Complex FFT values
            sampling_rate: Sampling rate
            
        Returns:
            frequencies: Frequency array
            magnitude: Magnitude spectrum
        """
        n_samples = len(fft_complex)
        frequencies = fftfreq(n_samples, 1/sampling_rate)[:n_samples//2]
        magnitude = np.abs(fft_complex[:n_samples//2]) * 2 / n_samples
        magnitude[0] = magnitude[0] / 2  # DC component
        return frequencies, magnitude
    
    @staticmethod
    def create_complex_fft_from_spectrum(
        frequencies: np.ndarray,
        magnitude: np.ndarray,
        phase: Optional[np.ndarray] = None,
        n_samples: int = None
    ) -> np.ndarray:
        """
        Create complex FFT from magnitude spectrum
        
        Args:
            frequencies: Frequency array (positive only)
            magnitude: Magnitude spectrum
            phase: Phase spectrum (zeros if None)
            n_samples: Total number of samples
            
        Returns:
            fft_complex: Complex FFT values
        """
        if n_samples is None:
            n_samples = len(frequencies) * 2
            
        if phase is None:
            phase = np.zeros_like(magnitude)
            
        # Create full spectrum (positive and negative frequencies)
        full_fft = np.zeros(n_samples, dtype=complex)
        
        # Positive frequencies
        positive_length = len(magnitude)
        full_fft[:positive_length] = magnitude * np.exp(1j * phase)
        
        # Negative frequencies (complex conjugate)
        if n_samples % 2 == 0:
            full_fft[-positive_length+1:] = np.conj(full_fft[1:positive_length][::-1])
        else:
            full_fft[-positive_length+1:] = np.conj(full_fft[1:positive_length][::-1])
            
        # Adjust for proper scaling
        full_fft = full_fft * n_samples / 2
        full_fft[0] = full_fft[0] * 2  # DC component
        
        return full_fft