"""
Module 3: Harmonic Injection for Bearing Fault Simulation
"""

import numpy as np
from typing import Tuple, Dict, List, Optional
from ..utils.fft_processor import FFTProcessor
from ..utils.validator import SignalValidator
from ..utils.metadata_logger import MetadataLogger


class HarmonicInjector:
    """
    Inject harmonics of fault frequencies (e.g., BPFI) to simulate fault progression
    """
    
    def __init__(self, metadata_logger: Optional[MetadataLogger] = None):
        """
        Initialize harmonic injector
        
        Args:
            metadata_logger: Optional metadata logger instance
        """
        self.metadata_logger = metadata_logger
        self.default_harmonic_multipliers = [2, 3, 4]
        self.harmonic_amplitude_decay = 0.5  # Each harmonic is 50% of previous
    
    def inject_harmonics(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        fundamental_freq: float,
        harmonic_multipliers: Optional[List[int]] = None,
        harmonic_amplitudes: Optional[List[float]] = None,
        relative_amplitudes: bool = True,
        validate: bool = True
    ) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Inject harmonic frequencies into signal
        
        Args:
            signal: Input time-domain signal
            sampling_rate: Sampling rate in Hz
            fundamental_freq: Fundamental frequency (e.g., BPFI) in Hz
            harmonic_multipliers: List of harmonic multipliers [2, 3, 4]
            harmonic_amplitudes: Amplitudes for each harmonic (auto if None)
            relative_amplitudes: If True, amplitudes are relative to fundamental
            validate: Whether to perform validation
            
        Returns:
            signal_with_harmonics: Signal with added harmonics
            metadata: Transformation metadata
        """
        if harmonic_multipliers is None:
            harmonic_multipliers = self.default_harmonic_multipliers
        
        # Create input metadata
        input_metadata = None
        if self.metadata_logger:
            input_metadata = self.metadata_logger.create_signal_metadata(
                signal, sampling_rate, "time_domain"
            )
        
        # Compute FFT
        frequencies, magnitude = FFTProcessor.compute_fft(signal, sampling_rate)
        phase = np.angle(np.fft.fft(signal)[:len(frequencies)])
        
        # Store original for validation
        original_magnitude = magnitude.copy()
        
        # Find fundamental frequency amplitude
        fund_idx = np.argmin(np.abs(frequencies - fundamental_freq))
        fundamental_amplitude = magnitude[fund_idx]
        
        # Auto-generate harmonic amplitudes if not provided
        if harmonic_amplitudes is None:
            harmonic_amplitudes = []
            current_amp = fundamental_amplitude
            for _ in harmonic_multipliers:
                current_amp *= self.harmonic_amplitude_decay
                harmonic_amplitudes.append(current_amp)
        
        # Apply relative scaling if requested
        if relative_amplitudes and fundamental_amplitude > 0:
            harmonic_amplitudes = [amp * fundamental_amplitude for amp in harmonic_amplitudes]
        
        # Inject each harmonic
        injected_harmonics = []
        for mult, amp in zip(harmonic_multipliers, harmonic_amplitudes):
            harmonic_freq = fundamental_freq * mult
            
            # Skip if harmonic exceeds Nyquist
            if harmonic_freq >= sampling_rate / 2:
                continue
            
            # Find closest frequency bin
            harmonic_idx = np.argmin(np.abs(frequencies - harmonic_freq))
            actual_freq = frequencies[harmonic_idx]
            
            # Add harmonic
            magnitude[harmonic_idx] = np.sqrt(magnitude[harmonic_idx]**2 + amp**2)
            
            injected_harmonics.append({
                'multiplier': mult,
                'target_freq': harmonic_freq,
                'actual_freq': actual_freq,
                'amplitude': amp,
                'frequency_error': abs(actual_freq - harmonic_freq)
            })
        
        # Reconstruct time-domain signal
        n_samples = len(signal)
        fft_complex = FFTProcessor.create_complex_fft_from_spectrum(
            frequencies, magnitude, phase, n_samples
        )
        signal_with_harmonics = FFTProcessor.compute_ifft(fft_complex, sampling_rate)
        
        # Ensure same length
        signal_with_harmonics = signal_with_harmonics[:len(signal)]
        
        # Create output metadata
        output_metadata = None
        if self.metadata_logger:
            output_metadata = self.metadata_logger.create_signal_metadata(
                signal_with_harmonics, sampling_rate, "time_domain_harmonics"
            )
        
        # Validation
        validation_results = None
        if validate:
            # Detect peaks in output spectrum
            new_frequencies, new_magnitude = FFTProcessor.compute_fft(
                signal_with_harmonics, sampling_rate
            )
            peaks_freq, peaks_mag = FFTProcessor.find_peaks(
                new_frequencies, new_magnitude, num_peaks=20
            )
            
            # Check if harmonics are present
            harmonics_found = []
            for harm in injected_harmonics:
                target_freq = harm['actual_freq']
                # Check if peak exists near harmonic frequency
                if len(peaks_freq) > 0:
                    closest_peak_idx = np.argmin(np.abs(peaks_freq - target_freq))
                    if abs(peaks_freq[closest_peak_idx] - target_freq) < 5:  # Within 5 Hz
                        harmonics_found.append({
                            'target_freq': target_freq,
                            'found_freq': peaks_freq[closest_peak_idx],
                            'magnitude': peaks_mag[closest_peak_idx]
                        })
            
            validation_results = {
                'harmonics_injected': len(injected_harmonics),
                'harmonics_detected': len(harmonics_found),
                'detection_ratio': len(harmonics_found) / len(injected_harmonics) if injected_harmonics else 0,
                'harmonics_detail': harmonics_found
            }
        
        # Log transformation
        if self.metadata_logger and input_metadata and output_metadata:
            self.metadata_logger.log_transformation(
                module_name="HarmonicInjector",
                parameters={
                    'fundamental_freq': fundamental_freq,
                    'harmonic_multipliers': harmonic_multipliers,
                    'harmonic_amplitudes': harmonic_amplitudes
                },
                input_metadata=input_metadata,
                output_metadata=output_metadata,
                validation_results=validation_results
            )
        
        # Prepare metadata
        metadata = {
            'fundamental_freq': fundamental_freq,
            'fundamental_amplitude': fundamental_amplitude,
            'injected_harmonics': injected_harmonics,
            'validation': validation_results
        }
        
        return signal_with_harmonics, metadata
    
    def inject_bpfi_harmonics(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        bpfi: float,
        severity: str = 'moderate',
        validate: bool = True
    ) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Inject BPFI harmonics based on fault severity
        
        Args:
            signal: Input time-domain signal
            sampling_rate: Sampling rate in Hz
            bpfi: Ball Pass Frequency Inner race in Hz
            severity: 'mild', 'moderate', or 'severe'
            validate: Whether to perform validation
            
        Returns:
            signal_with_harmonics: Signal with BPFI harmonics
            metadata: Transformation metadata
        """
        severity_configs = {
            'mild': {
                'multipliers': [2],
                'amplitudes': [0.3]  # 30% of fundamental
            },
            'moderate': {
                'multipliers': [2, 3],
                'amplitudes': [0.5, 0.25]  # 50%, 25%
            },
            'severe': {
                'multipliers': [2, 3, 4],
                'amplitudes': [0.7, 0.5, 0.3]  # 70%, 50%, 30%
            }
        }
        
        if severity not in severity_configs:
            raise ValueError(f"Severity must be one of {list(severity_configs.keys())}")
        
        config = severity_configs[severity]
        
        return self.inject_harmonics(
            signal,
            sampling_rate,
            bpfi,
            harmonic_multipliers=config['multipliers'],
            harmonic_amplitudes=config['amplitudes'],
            relative_amplitudes=True,
            validate=validate
        )