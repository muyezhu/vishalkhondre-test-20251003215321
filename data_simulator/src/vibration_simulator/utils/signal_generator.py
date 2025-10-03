"""
Signal generation utilities for creating base vibration signals
"""

import numpy as np
from typing import Tuple, Optional, List
from dataclasses import dataclass


@dataclass
class SignalConfig:
    """Configuration for signal generation"""
    sampling_rate: float = 10000  # Hz
    duration: float = 1.0  # seconds
    amplitude: float = 1.0  # g-units
    frequency: float = 100.0  # Hz
    phase: float = 0.0  # radians


class SignalGenerator:
    """Generate basic vibration signals for testing and simulation"""
    
    @staticmethod
    def generate_sine_wave(config: SignalConfig) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a sine wave signal
        
        Args:
            config: Signal configuration parameters
            
        Returns:
            time_array: Time values in seconds
            signal: Generated signal in g-units
        """
        samples = int(config.sampling_rate * config.duration)
        time_array = np.linspace(0, config.duration, samples, endpoint=False)
        signal = config.amplitude * np.sin(2 * np.pi * config.frequency * time_array + config.phase)
        return time_array, signal
    
    @staticmethod
    def generate_impulse_train(
        sampling_rate: float,
        duration: float,
        impulse_frequency: float,
        impulse_amplitude: float = 1.0,
        impulse_width: float = 0.001
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate periodic impulse train signal
        
        Args:
            sampling_rate: Sampling rate in Hz
            duration: Signal duration in seconds
            impulse_frequency: Frequency of impulses in Hz
            impulse_amplitude: Amplitude of impulses in g-units
            impulse_width: Width of each impulse in seconds
            
        Returns:
            time_array: Time values
            signal: Impulse train signal
        """
        samples = int(sampling_rate * duration)
        time_array = np.linspace(0, duration, samples, endpoint=False)
        signal = np.zeros(samples)
        
        # Calculate impulse positions
        impulse_period = 1.0 / impulse_frequency
        impulse_samples = int(impulse_width * sampling_rate)
        
        for i in range(int(duration * impulse_frequency)):
            start_idx = int(i * impulse_period * sampling_rate)
            end_idx = min(start_idx + impulse_samples, samples)
            if start_idx < samples:
                signal[start_idx:end_idx] = impulse_amplitude
                
        return time_array, signal
    
    @staticmethod
    def generate_bearing_fault_signal(
        sampling_rate: float,
        duration: float,
        shaft_speed: float,
        bpfi: float,
        base_amplitude: float = 0.1,
        fault_amplitude: float = 1.0,
        noise_level: float = 0.05
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic bearing fault signal
        
        Args:
            sampling_rate: Sampling rate in Hz
            duration: Signal duration in seconds
            shaft_speed: Shaft rotation speed in Hz
            bpfi: Ball Pass Frequency Inner race in Hz
            base_amplitude: Background vibration amplitude
            fault_amplitude: Fault impulse amplitude
            noise_level: Noise level (RMS)
            
        Returns:
            time_array: Time values
            signal: Synthetic bearing fault signal
        """
        time_array, base_signal = SignalGenerator.generate_sine_wave(
            SignalConfig(
                sampling_rate=sampling_rate,
                duration=duration,
                amplitude=base_amplitude,
                frequency=shaft_speed
            )
        )
        
        # Add fault impulses at BPFI
        _, fault_impulses = SignalGenerator.generate_impulse_train(
            sampling_rate=sampling_rate,
            duration=duration,
            impulse_frequency=bpfi,
            impulse_amplitude=fault_amplitude,
            impulse_width=0.002
        )
        
        # Add some modulation
        modulation = 1 + 0.2 * np.sin(2 * np.pi * shaft_speed * time_array)
        fault_impulses *= modulation
        
        # Combine signals
        signal = base_signal + fault_impulses
        
        # Add noise
        if noise_level > 0:
            noise = np.random.normal(0, noise_level, len(signal))
            signal += noise
            
        return time_array, signal
    
    @staticmethod
    def generate_multi_component_signal(
        sampling_rate: float,
        duration: float,
        components: List[dict]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate signal with multiple frequency components
        
        Args:
            sampling_rate: Sampling rate in Hz
            duration: Signal duration in seconds
            components: List of component dictionaries with keys:
                       'frequency', 'amplitude', 'phase'
                       
        Returns:
            time_array: Time values
            signal: Multi-component signal
        """
        samples = int(sampling_rate * duration)
        time_array = np.linspace(0, duration, samples, endpoint=False)
        signal = np.zeros(samples)
        
        for comp in components:
            freq = comp.get('frequency', 100)
            amp = comp.get('amplitude', 1.0)
            phase = comp.get('phase', 0)
            signal += amp * np.sin(2 * np.pi * freq * time_array + phase)
            
        return time_array, signal