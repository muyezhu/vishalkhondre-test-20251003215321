"""
Module 2: Frequency-Domain Noise Injection (White Noise)
"""

import numpy as np
from typing import Tuple, Dict, Optional
from ..utils.fft_processor import FFTProcessor
from ..utils.validator import SignalValidator
from ..utils.metadata_logger import MetadataLogger


class FrequencyNoiseInjector:
    """
    Inject white noise in specific frequency bands to simulate sensor/environmental noise
    """
    
    def __init__(self, metadata_logger: Optional[MetadataLogger] = None):
        """
        Initialize frequency noise injector
        
        Args:
            metadata_logger: Optional metadata logger instance
        """
        self.metadata_logger = metadata_logger
        self.min_noise_percent = 1.0
        self.max_noise_percent = 5.0
    
    def inject_noise(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        noise_level_percent: float,
        band_low: float,
        band_high: float,
        validate: bool = True
    ) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Inject white noise in specified frequency band
        
        Args:
            signal: Input time-domain signal
            sampling_rate: Sampling rate in Hz
            noise_level_percent: Noise amplitude as percentage (1-5%)
            band_low: Lower frequency limit in Hz
            band_high: Upper frequency limit in Hz
            validate: Whether to perform validation
            
        Returns:
            noisy_signal: Signal with added noise
            metadata: Transformation metadata
        """
        # Validate noise level
        if not self.min_noise_percent <= noise_level_percent <= self.max_noise_percent:
            raise ValueError(
                f"Noise level must be between {self.min_noise_percent}% "
                f"and {self.max_noise_percent}%"
            )
        
        # Validate frequency band
        nyquist = sampling_rate / 2
        if band_high > nyquist:
            raise ValueError(f"Band high frequency cannot exceed Nyquist frequency ({nyquist} Hz)")
        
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
        
        # Find frequency band indices
        band_indices = np.where((frequencies >= band_low) & (frequencies <= band_high))[0]
        
        # Calculate noise amplitude
        if len(band_indices) > 0:
            # Get average amplitude in band
            band_amplitudes = magnitude[band_indices]
            avg_amplitude = np.mean(band_amplitudes[band_amplitudes > 0])
            
            if avg_amplitude > 0:
                noise_amplitude = avg_amplitude * (noise_level_percent / 100)
                
                # Generate random noise in frequency domain
                noise_real = np.random.normal(0, noise_amplitude/2, len(band_indices))
                noise_imag = np.random.normal(0, noise_amplitude/2, len(band_indices))
                
                # Add noise to magnitude (preserve phase)
                for i, idx in enumerate(band_indices):
                    # Add noise while preserving phase
                    current_complex = magnitude[idx] * np.exp(1j * phase[idx])
                    noise_complex = noise_real[i] + 1j * noise_imag[i]
                    new_complex = current_complex + noise_complex
                    magnitude[idx] = np.abs(new_complex)
                    phase[idx] = np.angle(new_complex)
        
        # Reconstruct time-domain signal
        n_samples = len(signal)
        fft_complex = FFTProcessor.create_complex_fft_from_spectrum(
            frequencies, magnitude, phase, n_samples
        )
        noisy_signal = FFTProcessor.compute_ifft(fft_complex, sampling_rate)
        
        # Ensure same length as input
        noisy_signal = noisy_signal[:len(signal)]
        
        # Create output metadata
        output_metadata = None
        if self.metadata_logger:
            output_metadata = self.metadata_logger.create_signal_metadata(
                noisy_signal, sampling_rate, "time_domain_noisy"
            )
        
        # Validation
        validation_results = None
        if validate:
            validation_results = SignalValidator.validate_frequency_content(
                (frequencies, original_magnitude),
                (frequencies, magnitude),
                band_low,
                band_high
            )
            
            # Add SNR calculation
            noise_component = noisy_signal - signal
            validation_results['snr_db'] = SignalValidator.compute_snr(signal, noise_component)
        
        # Log transformation
        if self.metadata_logger and input_metadata and output_metadata:
            self.metadata_logger.log_transformation(
                module_name="FrequencyNoiseInjector",
                parameters={
                    'noise_level_percent': noise_level_percent,
                    'band_low': band_low,
                    'band_high': band_high
                },
                input_metadata=input_metadata,
                output_metadata=output_metadata,
                validation_results=validation_results
            )
        
        # Prepare metadata
        metadata = {
            'noise_level_percent': noise_level_percent,
            'frequency_band': (band_low, band_high),
            'band_indices_count': len(band_indices),
            'validation': validation_results
        }
        
        return noisy_signal, metadata
    
    def inject_broadband_noise(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        noise_level_percent: float,
        validate: bool = True
    ) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Inject broadband white noise across entire spectrum
        
        Args:
            signal: Input time-domain signal
            sampling_rate: Sampling rate in Hz
            noise_level_percent: Noise level as percentage
            validate: Whether to perform validation
            
        Returns:
            noisy_signal: Signal with broadband noise
            metadata: Transformation metadata
        """
        return self.inject_noise(
            signal,
            sampling_rate,
            noise_level_percent,
            band_low=0,
            band_high=sampling_rate/2,
            validate=validate
        )
    
    def inject_multi_band_noise(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        noise_bands: list,
        validate: bool = True
    ) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Inject noise in multiple frequency bands
        
        Args:
            signal: Input time-domain signal
            sampling_rate: Sampling rate in Hz
            noise_bands: List of dicts with keys 'band_low', 'band_high', 'noise_level'
            validate: Whether to perform validation
            
        Returns:
            noisy_signal: Signal with multi-band noise
            metadata: Transformation metadata
        """
        cumulative_signal = signal.copy()
        all_metadata = []
        
        for band_config in noise_bands:
            cumulative_signal, band_metadata = self.inject_noise(
                cumulative_signal,
                sampling_rate,
                band_config['noise_level'],
                band_config['band_low'],
                band_config['band_high'],
                validate=False  # Validate at the end
            )
            all_metadata.append(band_metadata)
        
        # Overall validation if requested
        validation_results = None
        if validate:
            noise_component = cumulative_signal - signal
            snr_db = SignalValidator.compute_snr(signal, noise_component)
            validation_results = {'overall_snr_db': snr_db}
        
        metadata = {
            'noise_bands': noise_bands,
            'band_metadata': all_metadata,
            'validation': validation_results
        }
        
        return cumulative_signal, metadata