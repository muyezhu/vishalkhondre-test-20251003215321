import numpy as np

def inject_artifacts(
    signal: np.ndarray,
    weak_frequencies: list,
    sampling_rate: int,
    artifact_amplitude_percent: float = 5.0
) -> np.ndarray:
    """
    Adds weak, unrelated frequency components to a signal.

    Args:
        signal (np.ndarray): The input time-domain signal.
        weak_frequencies (list): A list of frequencies (in Hz) to add as weak artifacts.
        sampling_rate (int): The sampling rate of the signal.
        artifact_amplitude_percent (float): The amplitude of the artifacts as a percentage of the dominant signal component.

    Returns:
        np.ndarray: The signal with added artifacts.
    """
    if not (0 <= artifact_amplitude_percent <= 100):
        raise ValueError("Artifact amplitude percentage must be between 0 and 100.")

    if len(weak_frequencies) == 0:
        return signal.copy()

    # Determine artifact amplitude relative to the signal's amplitude
    # Use time-domain max amplitude as reference
    max_signal_amplitude = np.max(np.abs(signal))
    
    if np.isclose(max_signal_amplitude, 0, atol=1e-10):
        # If the signal is essentially zero, we can't determine artifact amplitude.
        # Return the original signal unchanged.
        return signal.copy()
    
    # Define artifact amplitude as a percentage of the max signal amplitude
    time_domain_artifact_amplitude = max_signal_amplitude * (artifact_amplitude_percent / 100.0)


    t = np.arange(len(signal)) / sampling_rate
    composite_signal = signal.copy()

    for freq in weak_frequencies:
        if freq > sampling_rate / 2:
            continue
        artifact_signal = time_domain_artifact_amplitude * np.sin(2 * np.pi * freq * t)
        composite_signal += artifact_signal

    return composite_signal