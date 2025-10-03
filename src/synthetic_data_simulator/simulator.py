import numpy as np
from src.synthetic_data_simulator.amplitude_scaling import scale_amplitude
from src.synthetic_data_simulator.noise_injection import inject_noise
from src.synthetic_data_simulator.harmonic_injection import inject_harmonics
from src.synthetic_data_simulator.sideband_modulation import modulate_sidebands
from src.synthetic_data_simulator.bpfi_variation import vary_bpfi
from src.synthetic_data_simulator.speed_variation import simulate_speed_variation
from src.synthetic_data_simulator.load_modulation import modulate_load
from src.synthetic_data_simulator.impulse_rate_variation import vary_impulse_rate
from src.synthetic_data_simulator.artifact_injection import inject_artifacts

class Simulator:
    def __init__(self, signal: np.ndarray, sampling_rate: int):
        self.sampling_rate = sampling_rate
        self._time_signal = np.copy(signal)
        self._fft_signal = np.fft.rfft(signal)
        self.metadata = []
        self.speed = None # Can be set to track speed variations

    def _update_fft(self):
        self._fft_signal = np.fft.rfft(self._time_signal)

    def _update_time(self):
        self._time_signal = np.fft.irfft(self._fft_signal, n=len(self._time_signal))

    def scale_amplitude(self, scaling_factor: float):
        self._time_signal = scale_amplitude(self._time_signal, scaling_factor)
        self._update_fft()
        self.metadata.append(f"Applied amplitude scaling with factor: {scaling_factor}")
        return self

    def inject_noise(self, noise_level_percent: float, band_low: int, band_high: int):
        self._fft_signal = inject_noise(self._fft_signal, noise_level_percent, band_low, band_high, self.sampling_rate)
        self._update_time()
        self.metadata.append(f"Injected {noise_level_percent}% noise in {band_low}-{band_high}Hz band")
        return self

    def inject_harmonics(self, bpfi: float, harmonic_multipliers: list, harmonic_amplitude_percent: float = 10.0):
        self._fft_signal = inject_harmonics(self._fft_signal, bpfi, harmonic_multipliers, self.sampling_rate, harmonic_amplitude_percent)
        self._update_time()
        self.metadata.append(f"Injected harmonics for BPFI={bpfi}Hz at multipliers: {harmonic_multipliers}")
        return self
    
    def modulate_sidebands(self, carrier_freq: float, shaft_speed: float, sideband_amplitude_percent: float = 15.0):
        self._fft_signal = modulate_sidebands(self._fft_signal, carrier_freq, shaft_speed, self.sampling_rate, sideband_amplitude_percent)
        self._update_time()
        self.metadata.append(f"Modulated sidebands around {carrier_freq}Hz with shaft speed {shaft_speed}Hz")
        return self

    def vary_bpfi(self, bpfi: float, variation_percent: float):
        self._fft_signal, new_bpfi = vary_bpfi(self._fft_signal, bpfi, variation_percent, self.sampling_rate)
        self._update_time()
        self.metadata.append(f"Varied BPFI from {bpfi}Hz to {new_bpfi}Hz ({variation_percent}%)")
        return self

    def simulate_speed_variation(self, old_speed: float, new_speed: float):
        self._fft_signal = simulate_speed_variation(self._fft_signal, old_speed, new_speed, self.sampling_rate)
        self._update_time()
        self.speed = new_speed
        self.metadata.append(f"Simulated speed variation from {old_speed}Hz to {new_speed}Hz")
        return self

    def modulate_load(self, modulation_percent: float, modulating_freq: float = 1.0):
        self._time_signal = modulate_load(self._time_signal, modulation_percent, modulating_freq, self.sampling_rate)
        self._update_fft()
        self.metadata.append(f"Applied {modulation_percent}% load modulation at {modulating_freq}Hz")
        return self

    def vary_impulse_rate(self, variation_range_percent: float, impulse_interval_samples: int):
        self._time_signal = vary_impulse_rate(self._time_signal, variation_range_percent, impulse_interval_samples)
        self._update_fft()
        self.metadata.append(f"Varied impulse rate with {variation_range_percent}% jitter")
        return self

    def inject_artifacts(self, weak_frequencies: list, artifact_amplitude_percent: float = 5.0):
        self._time_signal = inject_artifacts(self._time_signal, weak_frequencies, self.sampling_rate, artifact_amplitude_percent)
        self._update_fft()
        self.metadata.append(f"Injected weak artifacts at frequencies: {weak_frequencies}")
        return self

    def get_signal(self):
        return np.copy(self._time_signal)

    def get_fft_signal(self):
        return np.copy(self._fft_signal)
    
    def get_metadata(self):
        return self.metadata