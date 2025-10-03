"""
Tests for FFT Processor utility
"""

import numpy as np
import pytest
from vibration_simulator.utils import FFTProcessor, SignalGenerator


class TestFFTProcessor:
    """Test FFT processing functionality"""
    
    @pytest.fixture
    def processor(self):
        """Create FFT processor instance"""
        return FFTProcessor()
    
    @pytest.fixture
    def test_signal(self):
        """Generate multi-component test signal"""
        generator = SignalGenerator()
        sampling_rate = 10000
        duration = 1.0
        
        _, signal = generator.generate_multi_component_signal(
            sampling_rate=sampling_rate,
            duration=duration,
            components=[
                {'frequency': 100, 'amplitude': 1.0},
                {'frequency': 200, 'amplitude': 0.5},
                {'frequency': 300, 'amplitude': 0.3}
            ]
        )
        return signal, sampling_rate
    
    def test_compute_fft(self, processor, test_signal):
        """Test FFT computation"""
        signal, sampling_rate = test_signal
        frequencies, magnitude = processor.compute_fft(signal, sampling_rate)
        
        # Check frequency resolution
        freq_resolution = frequencies[1] - frequencies[0]
        expected_resolution = sampling_rate / len(signal)
        assert np.isclose(freq_resolution, expected_resolution)
        
        # Check Nyquist frequency
        assert frequencies[-1] <= sampling_rate / 2
        
        # Check DC component normalization
        dc_signal = np.ones(1000)
        _, dc_mag = processor.compute_fft(dc_signal, sampling_rate)
        assert np.isclose(dc_mag[0], 1.0, rtol=0.01)
    
    def test_find_peaks(self, processor, test_signal):
        """Test peak detection"""
        signal, sampling_rate = test_signal
        frequencies, magnitude = processor.compute_fft(signal, sampling_rate)
        
        peak_freqs, peak_mags = processor.find_peaks(
            frequencies, magnitude, num_peaks=3
        )
        
        # Should find 3 peaks at 100, 200, 300 Hz
        expected_freqs = [100, 200, 300]
        for expected_freq in expected_freqs:
            assert any(np.abs(peak_freq - expected_freq) < 5 for peak_freq in peak_freqs)
    
    def test_frequency_band_extraction(self, processor, test_signal):
        """Test frequency band extraction"""
        signal, sampling_rate = test_signal
        frequencies, magnitude = processor.compute_fft(signal, sampling_rate)
        
        # Extract band around 200 Hz
        band_freq, band_mag = processor.get_frequency_band(
            frequencies, magnitude, band_low=150, band_high=250
        )
        
        assert band_freq[0] >= 150
        assert band_freq[-1] <= 250
        assert len(band_freq) > 0
    
    def test_fft_ifft_reconstruction(self, processor, test_signal):
        """Test signal reconstruction via FFT/IFFT"""
        signal, sampling_rate = test_signal
        
        # Forward FFT
        frequencies, magnitude = processor.compute_fft(signal, sampling_rate)
        phase = np.angle(np.fft.fft(signal)[:len(frequencies)])
        
        # Reconstruct complex FFT
        fft_complex = processor.create_complex_fft_from_spectrum(
            frequencies, magnitude, phase, len(signal)
        )
        
        # Inverse FFT
        reconstructed = processor.compute_ifft(fft_complex, sampling_rate)
        
        # Check reconstruction accuracy
        reconstruction_error = np.mean(np.abs(signal - reconstructed))
        assert reconstruction_error < 1e-10
    
    def test_windowing_effect(self, processor):
        """Test different window functions"""
        # Create signal with spectral leakage
        sampling_rate = 1000
        duration = 1.0
        t = np.linspace(0, duration, int(sampling_rate * duration), endpoint=False)
        signal = np.sin(2 * np.pi * 50.5 * t)  # Non-integer cycles
        
        # Compare with and without window
        freq_no_window, mag_no_window = processor.compute_fft(
            signal, sampling_rate, window=None
        )
        freq_hann, mag_hann = processor.compute_fft(
            signal, sampling_rate, window='hann'
        )
        
        # Hann window should reduce spectral leakage
        # Check peak sharpness by comparing magnitude at peak vs nearby
        peak_idx = np.argmax(mag_hann)
        
        # Ratio of peak to nearby bins should be higher with window
        no_window_ratio = mag_no_window[peak_idx] / mag_no_window[peak_idx + 5]
        hann_ratio = mag_hann[peak_idx] / mag_hann[peak_idx + 5]
        
        assert hann_ratio > no_window_ratio