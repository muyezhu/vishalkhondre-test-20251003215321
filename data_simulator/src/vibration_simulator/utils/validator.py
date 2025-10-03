"""
Signal validation utilities for quality assurance
"""

import numpy as np
from typing import Tuple, Dict, Optional
from scipy import stats
from scipy.signal import correlate


class SignalValidator:
    """Validate signal transformations and quality metrics"""
    
    @staticmethod
    def compute_rms(signal: np.ndarray) -> float:
        """
        Compute RMS (Root Mean Square) of signal
        
        Args:
            signal: Time domain signal
            
        Returns:
            rms_value: RMS value in signal units
        """
        return np.sqrt(np.mean(signal**2))
    
    @staticmethod
    def compute_snr(signal: np.ndarray, noise: np.ndarray) -> float:
        """
        Compute Signal-to-Noise Ratio in dB
        
        Args:
            signal: Clean signal
            noise: Noise component
            
        Returns:
            snr_db: SNR in decibels
        """
        signal_power = np.mean(signal**2)
        noise_power = np.mean(noise**2)
        
        if noise_power == 0:
            return float('inf')
            
        snr_db = 10 * np.log10(signal_power / noise_power)
        return snr_db
    
    @staticmethod
    def compute_correlation(signal1: np.ndarray, signal2: np.ndarray) -> float:
        """
        Compute correlation coefficient between two signals
        
        Args:
            signal1: First signal
            signal2: Second signal
            
        Returns:
            correlation: Correlation coefficient (-1 to 1)
        """
        # Ensure same length
        min_length = min(len(signal1), len(signal2))
        signal1 = signal1[:min_length]
        signal2 = signal2[:min_length]
        
        # Remove mean
        signal1 = signal1 - np.mean(signal1)
        signal2 = signal2 - np.mean(signal2)
        
        # Compute correlation
        correlation = np.corrcoef(signal1, signal2)[0, 1]
        return correlation
    
    @staticmethod
    def validate_amplitude_scaling(
        original: np.ndarray,
        scaled: np.ndarray,
        expected_factor: float,
        tolerance: float = 0.01
    ) -> Dict[str, any]:
        """
        Validate amplitude scaling operation
        
        Args:
            original: Original signal
            scaled: Scaled signal
            expected_factor: Expected scaling factor
            tolerance: Acceptable error tolerance
            
        Returns:
            validation_results: Dictionary with validation metrics
        """
        original_rms = SignalValidator.compute_rms(original)
        scaled_rms = SignalValidator.compute_rms(scaled)
        
        actual_factor = scaled_rms / original_rms if original_rms > 0 else 0
        factor_error = abs(actual_factor - expected_factor) / expected_factor
        
        correlation = SignalValidator.compute_correlation(original, scaled)
        
        return {
            'original_rms': original_rms,
            'scaled_rms': scaled_rms,
            'expected_factor': expected_factor,
            'actual_factor': actual_factor,
            'factor_error_percent': factor_error * 100,
            'correlation': correlation,
            'within_tolerance': factor_error <= tolerance,
            'shape_preserved': correlation >= 0.95
        }
    
    @staticmethod
    def validate_frequency_content(
        original_fft: Tuple[np.ndarray, np.ndarray],
        modified_fft: Tuple[np.ndarray, np.ndarray],
        band_low: Optional[float] = None,
        band_high: Optional[float] = None
    ) -> Dict[str, any]:
        """
        Validate frequency domain modifications
        
        Args:
            original_fft: (frequencies, magnitude) of original
            modified_fft: (frequencies, magnitude) of modified
            band_low: Lower frequency bound for analysis
            band_high: Upper frequency bound for analysis
            
        Returns:
            validation_results: Dictionary with frequency validation metrics
        """
        orig_freq, orig_mag = original_fft
        mod_freq, mod_mag = modified_fft
        
        # Ensure same frequency resolution
        assert len(orig_freq) == len(mod_freq), "Frequency arrays must have same length"
        
        results = {}
        
        # Overall spectral difference
        spectral_diff = np.mean(np.abs(mod_mag - orig_mag))
        results['overall_spectral_difference'] = spectral_diff
        
        # In-band analysis
        if band_low is not None and band_high is not None:
            band_mask = (orig_freq >= band_low) & (orig_freq <= band_high)
            in_band_diff = np.mean(np.abs(mod_mag[band_mask] - orig_mag[band_mask]))
            out_band_mask = ~band_mask
            out_band_diff = np.mean(np.abs(mod_mag[out_band_mask] - orig_mag[out_band_mask]))
            
            results['in_band_difference'] = in_band_diff
            results['out_of_band_difference'] = out_band_diff
            results['band_isolation_ratio'] = in_band_diff / (out_band_diff + 1e-10)
        
        # Peak preservation
        from ..utils.fft_processor import FFTProcessor
        orig_peaks_freq, orig_peaks_mag = FFTProcessor.find_peaks(
            orig_freq, orig_mag, num_peaks=10
        )
        mod_peaks_freq, mod_peaks_mag = FFTProcessor.find_peaks(
            mod_freq, mod_mag, num_peaks=10
        )
        
        # Check if main peaks are preserved
        peak_preservation = 0
        for peak_freq in orig_peaks_freq[:5]:  # Check top 5 peaks
            # Find closest peak in modified
            if len(mod_peaks_freq) > 0:
                closest_idx = np.argmin(np.abs(mod_peaks_freq - peak_freq))
                if abs(mod_peaks_freq[closest_idx] - peak_freq) < 5:  # Within 5 Hz
                    peak_preservation += 1
                    
        results['peak_preservation_ratio'] = peak_preservation / min(5, len(orig_peaks_freq))
        
        return results
    
    @staticmethod
    def validate_signal_quality(signal: np.ndarray) -> Dict[str, any]:
        """
        Comprehensive signal quality metrics
        
        Args:
            signal: Time domain signal
            
        Returns:
            quality_metrics: Dictionary with quality indicators
        """
        metrics = {}
        
        # Basic statistics
        metrics['rms'] = SignalValidator.compute_rms(signal)
        metrics['peak_value'] = np.max(np.abs(signal))
        metrics['crest_factor'] = metrics['peak_value'] / metrics['rms'] if metrics['rms'] > 0 else 0
        metrics['mean'] = np.mean(signal)
        metrics['std_dev'] = np.std(signal)
        
        # Check for clipping
        max_expected = metrics['mean'] + 6 * metrics['std_dev']
        min_expected = metrics['mean'] - 6 * metrics['std_dev']
        clipping_ratio = np.sum((signal >= max_expected) | (signal <= min_expected)) / len(signal)
        metrics['potential_clipping'] = clipping_ratio > 0.001
        
        # Kurtosis (peakedness)
        metrics['kurtosis'] = stats.kurtosis(signal)
        
        # Check for NaN or Inf
        metrics['contains_nan'] = np.any(np.isnan(signal))
        metrics['contains_inf'] = np.any(np.isinf(signal))
        
        return metrics
    
    @staticmethod
    def compute_envelope(signal: np.ndarray) -> np.ndarray:
        """
        Compute signal envelope using Hilbert transform
        
        Args:
            signal: Time domain signal
            
        Returns:
            envelope: Signal envelope
        """
        from scipy.signal import hilbert
        analytic_signal = hilbert(signal)
        envelope = np.abs(analytic_signal)
        return envelope