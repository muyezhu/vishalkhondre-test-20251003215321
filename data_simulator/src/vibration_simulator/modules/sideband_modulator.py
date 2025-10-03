"""
Module 4: Sideband Modulation for Rotating Component Effects
"""

import numpy as np
from typing import Tuple, Dict, List, Optional
from ..utils.fft_processor import FFTProcessor
from ..utils.validator import SignalValidator
from ..utils.metadata_logger import MetadataLogger


class SidebandModulator:
    """
    Add sideband modulation effects due to rotating components
    """
    
    def __init__(self, metadata_logger: Optional[MetadataLogger] = None):
        """
        Initialize sideband modulator
        
        Args:
            metadata_logger: Optional metadata logger instance
        """
        self.metadata_logger = metadata_logger
        self.max_sideband_orders = 3  # Maximum number of sidebands on each side
    
    def add_sidebands(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        carrier_freq: float,
        modulation_freq: float,
        sideband_amplitudes: Optional[List[float]] = None,
        num_sidebands: int = 2,
        symmetric: bool = True,
        validate: bool = True
    ) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Add amplitude modulation sidebands to signal
        
        Args:
            signal: Input time-domain signal
            sampling_rate: Sampling rate in Hz
            carrier_freq: Carrier frequency (e.g., gear mesh frequency)
            modulation_freq: Modulation frequency (e.g., shaft speed)
            sideband_amplitudes: Amplitudes for each sideband order
            num_sidebands: Number of sidebands on each side
            symmetric: Whether sidebands are symmetric
            validate: Whether to perform validation
            
        Returns:
            modulated_signal: Signal with sidebands
            metadata: Transformation metadata
        """
        # Limit number of sidebands
        num_sidebands = min(num_sidebands, self.max_sideband_orders)
        
        # Create input metadata
        input_metadata = None
        if self.metadata_logger:
            input_metadata = self.metadata_logger.create_signal_metadata(
                signal, sampling_rate, "time_domain"
            )
        
        # Compute FFT
        frequencies, magnitude = FFTProcessor.compute_fft(signal, sampling_rate)
        phase = np.angle(np.fft.fft(signal)[:len(frequencies)])
        
        # Store original
        original_magnitude = magnitude.copy()
        
        # Find carrier amplitude
        carrier_idx = np.argmin(np.abs(frequencies - carrier_freq))
        carrier_amplitude = magnitude[carrier_idx]
        
        # Auto-generate sideband amplitudes if not provided
        if sideband_amplitudes is None:
            # Exponential decay: 50%, 25%, 12.5% of carrier
            sideband_amplitudes = [carrier_amplitude * (0.5 ** i) for i in range(1, num_sidebands + 1)]
        
        # Add sidebands
        added_sidebands = []
        for order in range(1, num_sidebands + 1):
            # Lower sideband
            lower_freq = carrier_freq - order * modulation_freq
            if lower_freq > 0:
                lower_idx = np.argmin(np.abs(frequencies - lower_freq))
                amplitude = sideband_amplitudes[order - 1]
                magnitude[lower_idx] = np.sqrt(magnitude[lower_idx]**2 + amplitude**2)
                
                added_sidebands.append({
                    'type': 'lower',
                    'order': order,
                    'frequency': frequencies[lower_idx],
                    'target_frequency': lower_freq,
                    'amplitude': amplitude
                })
            
            # Upper sideband
            if symmetric:
                upper_freq = carrier_freq + order * modulation_freq
                if upper_freq < sampling_rate / 2:
                    upper_idx = np.argmin(np.abs(frequencies - upper_freq))
                    amplitude = sideband_amplitudes[order - 1]
                    magnitude[upper_idx] = np.sqrt(magnitude[upper_idx]**2 + amplitude**2)
                    
                    added_sidebands.append({
                        'type': 'upper',
                        'order': order,
                        'frequency': frequencies[upper_idx],
                        'target_frequency': upper_freq,
                        'amplitude': amplitude
                    })
        
        # Reconstruct time-domain signal
        n_samples = len(signal)
        fft_complex = FFTProcessor.create_complex_fft_from_spectrum(
            frequencies, magnitude, phase, n_samples
        )
        modulated_signal = FFTProcessor.compute_ifft(fft_complex, sampling_rate)
        
        # Ensure same length
        modulated_signal = modulated_signal[:len(signal)]
        
        # Create output metadata
        output_metadata = None
        if self.metadata_logger:
            output_metadata = self.metadata_logger.create_signal_metadata(
                modulated_signal, sampling_rate, "time_domain_modulated"
            )
        
        # Validation
        validation_results = None
        if validate:
            # Check for sidebands in spectrum
            new_frequencies, new_magnitude = FFTProcessor.compute_fft(
                modulated_signal, sampling_rate
            )
            
            # Verify sidebands
            sidebands_verified = []
            for sideband in added_sidebands:
                target_freq = sideband['frequency']
                idx = np.argmin(np.abs(new_frequencies - target_freq))
                if new_magnitude[idx] > np.mean(new_magnitude) + np.std(new_magnitude):
                    sidebands_verified.append({
                        'type': sideband['type'],
                        'order': sideband['order'],
                        'frequency': new_frequencies[idx],
                        'magnitude': new_magnitude[idx]
                    })
            
            validation_results = {
                'sidebands_added': len(added_sidebands),
                'sidebands_verified': len(sidebands_verified),
                'carrier_freq_actual': frequencies[carrier_idx],
                'modulation_freq': modulation_freq,
                'symmetric': symmetric
            }
        
        # Log transformation
        if self.metadata_logger and input_metadata and output_metadata:
            self.metadata_logger.log_transformation(
                module_name="SidebandModulator",
                parameters={
                    'carrier_freq': carrier_freq,
                    'modulation_freq': modulation_freq,
                    'num_sidebands': num_sidebands,
                    'symmetric': symmetric
                },
                input_metadata=input_metadata,
                output_metadata=output_metadata,
                validation_results=validation_results
            )
        
        # Prepare metadata
        metadata = {
            'carrier_freq': carrier_freq,
            'carrier_amplitude': carrier_amplitude,
            'modulation_freq': modulation_freq,
            'added_sidebands': added_sidebands,
            'validation': validation_results
        }
        
        return modulated_signal, metadata
    
    def add_complex_modulation(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        modulation_pairs: List[Dict],
        validate: bool = True
    ) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Add multiple modulation patterns
        
        Args:
            signal: Input time-domain signal
            sampling_rate: Sampling rate in Hz
            modulation_pairs: List of dicts with 'carrier_freq' and 'modulation_freq'
            validate: Whether to perform validation
            
        Returns:
            modulated_signal: Signal with complex modulation
            metadata: Transformation metadata
        """
        cumulative_signal = signal.copy()
        all_metadata = []
        
        for mod_config in modulation_pairs:
            cumulative_signal, mod_metadata = self.add_sidebands(
                cumulative_signal,
                sampling_rate,
                carrier_freq=mod_config['carrier_freq'],
                modulation_freq=mod_config['modulation_freq'],
                num_sidebands=mod_config.get('num_sidebands', 2),
                validate=False
            )
            all_metadata.append(mod_metadata)
        
        # Overall validation
        validation_results = None
        if validate:
            validation_results = {
                'num_modulation_patterns': len(modulation_pairs),
                'total_sidebands': sum(len(m['added_sidebands']) for m in all_metadata)
            }
        
        metadata = {
            'modulation_pairs': modulation_pairs,
            'individual_metadata': all_metadata,
            'validation': validation_results
        }
        
        return cumulative_signal, metadata