"""
Module 5: BPFI Variation for Realistic Frequency Shift
"""

import numpy as np
from typing import Tuple, Dict, Optional, List
from ..utils.fft_processor import FFTProcessor
from ..utils.validator import SignalValidator
from ..utils.metadata_logger import MetadataLogger


class BPFIVariator:
    """
    Simulate BPFI frequency variations due to bearing geometry or measurement error
    """
    
    def __init__(self, metadata_logger: Optional[MetadataLogger] = None):
        """
        Initialize BPFI variator
        
        Args:
            metadata_logger: Optional metadata logger instance
        """
        self.metadata_logger = metadata_logger
        self.max_variation_percent = 2.0  # ±2% maximum variation
    
    def vary_bpfi(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        original_bpfi: float,
        variation_percent: float,
        preserve_harmonics: bool = True,
        validate: bool = True
    ) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Shift BPFI frequency by specified percentage
        
        Args:
            signal: Input time-domain signal
            sampling_rate: Sampling rate in Hz
            original_bpfi: Original BPFI frequency in Hz
            variation_percent: Frequency variation (-2% to +2%)
            preserve_harmonics: Whether to shift harmonics proportionally
            validate: Whether to perform validation
            
        Returns:
            varied_signal: Signal with shifted BPFI
            metadata: Transformation metadata
        """
        # Validate variation
        if abs(variation_percent) > self.max_variation_percent:
            raise ValueError(
                f"Variation must be within ±{self.max_variation_percent}%"
            )
        
        # Create input metadata
        input_metadata = None
        if self.metadata_logger:
            input_metadata = self.metadata_logger.create_signal_metadata(
                signal, sampling_rate, "time_domain"
            )
        
        # Compute FFT
        frequencies, magnitude = FFTProcessor.compute_fft(signal, sampling_rate)
        phase = np.angle(np.fft.fft(signal)[:len(frequencies)])
        
        # Calculate new BPFI
        new_bpfi = original_bpfi * (1 + variation_percent / 100)
        frequency_shift = new_bpfi - original_bpfi
        
        # Find BPFI and its harmonics in spectrum
        bpfi_components = []
        if preserve_harmonics:
            # Look for fundamental and harmonics
            for harmonic in range(1, 5):  # Up to 4x BPFI
                target_freq = original_bpfi * harmonic
                if target_freq < sampling_rate / 2:
                    idx = np.argmin(np.abs(frequencies - target_freq))
                    # Check if there's significant energy
                    if magnitude[idx] > np.mean(magnitude) + np.std(magnitude):
                        bpfi_components.append({
                            'harmonic': harmonic,
                            'original_freq': frequencies[idx],
                            'original_idx': idx,
                            'magnitude': magnitude[idx],
                            'phase': phase[idx]
                        })
        else:
            # Only shift fundamental
            idx = np.argmin(np.abs(frequencies - original_bpfi))
            if magnitude[idx] > np.mean(magnitude) + np.std(magnitude):
                bpfi_components.append({
                    'harmonic': 1,
                    'original_freq': frequencies[idx],
                    'original_idx': idx,
                    'magnitude': magnitude[idx],
                    'phase': phase[idx]
                })
        
        # Create new spectrum with shifted components
        new_magnitude = magnitude.copy()
        new_phase = phase.copy()
        
        # Zero out original components
        for comp in bpfi_components:
            new_magnitude[comp['original_idx']] = 0
        
        # Add shifted components
        shifted_components = []
        for comp in bpfi_components:
            new_freq = comp['original_freq'] + frequency_shift * comp['harmonic']
            if 0 < new_freq < sampling_rate / 2:
                new_idx = np.argmin(np.abs(frequencies - new_freq))
                # Add magnitude (combine if frequency bin already has content)
                new_magnitude[new_idx] = np.sqrt(
                    new_magnitude[new_idx]**2 + comp['magnitude']**2
                )
                # Average phase if combining
                if new_magnitude[new_idx] > 0:
                    new_phase[new_idx] = np.angle(
                        new_magnitude[new_idx] * np.exp(1j * new_phase[new_idx]) +
                        comp['magnitude'] * np.exp(1j * comp['phase'])
                    )
                else:
                    new_phase[new_idx] = comp['phase']
                
                shifted_components.append({
                    'harmonic': comp['harmonic'],
                    'original_freq': comp['original_freq'],
                    'new_freq': frequencies[new_idx],
                    'target_freq': new_freq,
                    'magnitude': comp['magnitude']
                })
        
        # Reconstruct time-domain signal
        n_samples = len(signal)
        fft_complex = FFTProcessor.create_complex_fft_from_spectrum(
            frequencies, new_magnitude, new_phase, n_samples
        )
        varied_signal = FFTProcessor.compute_ifft(fft_complex, sampling_rate)
        
        # Ensure same length
        varied_signal = varied_signal[:len(signal)]
        
        # Create output metadata
        output_metadata = None
        if self.metadata_logger:
            output_metadata = self.metadata_logger.create_signal_metadata(
                varied_signal, sampling_rate, "time_domain_bpfi_varied"
            )
        
        # Validation
        validation_results = None
        if validate:
            # Verify frequency shift
            new_frequencies, new_spectrum = FFTProcessor.compute_fft(
                varied_signal, sampling_rate
            )
            
            # Check if new BPFI is present
            new_bpfi_idx = np.argmin(np.abs(new_frequencies - new_bpfi))
            new_bpfi_magnitude = new_spectrum[new_bpfi_idx]
            
            validation_results = {
                'original_bpfi': original_bpfi,
                'target_bpfi': new_bpfi,
                'actual_bpfi': new_frequencies[new_bpfi_idx],
                'frequency_shift': frequency_shift,
                'variation_percent': variation_percent,
                'components_shifted': len(shifted_components),
                'new_bpfi_magnitude': float(new_bpfi_magnitude)
            }
        
        # Log transformation
        if self.metadata_logger and input_metadata and output_metadata:
            self.metadata_logger.log_transformation(
                module_name="BPFIVariator",
                parameters={
                    'original_bpfi': original_bpfi,
                    'variation_percent': variation_percent,
                    'preserve_harmonics': preserve_harmonics
                },
                input_metadata=input_metadata,
                output_metadata=output_metadata,
                validation_results=validation_results
            )
        
        # Prepare metadata
        metadata = {
            'original_bpfi': original_bpfi,
            'new_bpfi': new_bpfi,
            'variation_percent': variation_percent,
            'frequency_shift': frequency_shift,
            'shifted_components': shifted_components,
            'validation': validation_results
        }
        
        return varied_signal, metadata
    
    def generate_bpfi_variations(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        original_bpfi: float,
        variation_range: Tuple[float, float] = (-2.0, 2.0),
        num_variations: int = 5,
        validate: bool = True
    ) -> Dict[str, Tuple[np.ndarray, Dict]]:
        """
        Generate multiple BPFI variations
        
        Args:
            signal: Input time-domain signal
            sampling_rate: Sampling rate in Hz
            original_bpfi: Original BPFI frequency
            variation_range: (min, max) variation percentage
            num_variations: Number of variations to generate
            validate: Whether to validate each variation
            
        Returns:
            variations: Dictionary of variation_name -> (signal, metadata)
        """
        variations = {}
        
        # Generate variation percentages
        if num_variations == 1:
            variation_percentages = [0.0]
        else:
            variation_percentages = np.linspace(
                variation_range[0], variation_range[1], num_variations
            )
        
        for i, var_percent in enumerate(variation_percentages):
            varied_signal, metadata = self.vary_bpfi(
                signal,
                sampling_rate,
                original_bpfi,
                var_percent,
                preserve_harmonics=True,
                validate=validate
            )
            
            variation_name = f"bpfi_variation_{i+1}_percent_{var_percent:.2f}"
            variations[variation_name] = (varied_signal, metadata)
        
        return variations