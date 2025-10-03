"""
Metadata logging for traceability of synthetic data generation
"""

import json
import yaml
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import hashlib
import numpy as np


class MetadataLogger:
    """Log and track metadata for synthetic signal generation"""
    
    def __init__(self, log_dir: Optional[Path] = None):
        """
        Initialize metadata logger
        
        Args:
            log_dir: Directory to save metadata logs
        """
        self.log_dir = Path(log_dir) if log_dir else Path.cwd() / "metadata_logs"
        self.log_dir.mkdir(exist_ok=True)
        self.current_session = {
            'session_id': self._generate_session_id(),
            'start_time': datetime.now().isoformat(),
            'transformations': []
        }
    
    def _generate_session_id(self) -> str:
        """Generate unique session ID"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        random_hash = hashlib.md5(str(datetime.now().timestamp()).encode()).hexdigest()[:8]
        return f"SIM_{timestamp}_{random_hash}"
    
    def log_transformation(
        self,
        module_name: str,
        parameters: Dict[str, Any],
        input_metadata: Dict[str, Any],
        output_metadata: Dict[str, Any],
        validation_results: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Log a transformation operation
        
        Args:
            module_name: Name of the transformation module
            parameters: Parameters used for transformation
            input_metadata: Metadata about input signal
            output_metadata: Metadata about output signal
            validation_results: Optional validation metrics
            
        Returns:
            transformation_record: Complete transformation record
        """
        transformation = {
            'transformation_id': self._generate_transformation_id(),
            'timestamp': datetime.now().isoformat(),
            'module': module_name,
            'parameters': self._serialize_parameters(parameters),
            'input': input_metadata,
            'output': output_metadata,
            'validation': validation_results or {}
        }
        
        self.current_session['transformations'].append(transformation)
        return transformation
    
    def _generate_transformation_id(self) -> str:
        """Generate unique transformation ID"""
        transform_count = len(self.current_session['transformations'])
        return f"{self.current_session['session_id']}_T{transform_count:04d}"
    
    def _serialize_parameters(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Serialize parameters for storage"""
        serialized = {}
        for key, value in params.items():
            if isinstance(value, np.ndarray):
                serialized[key] = {
                    'type': 'numpy_array',
                    'shape': value.shape,
                    'dtype': str(value.dtype),
                    'summary': {
                        'mean': float(np.mean(value)),
                        'std': float(np.std(value)),
                        'min': float(np.min(value)),
                        'max': float(np.max(value))
                    }
                }
            elif isinstance(value, (list, tuple)):
                serialized[key] = list(value)
            else:
                serialized[key] = value
        return serialized
    
    def create_signal_metadata(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        signal_type: str = "vibration",
        additional_info: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Create metadata for a signal
        
        Args:
            signal: Time domain signal
            sampling_rate: Sampling rate in Hz
            signal_type: Type of signal
            additional_info: Additional metadata
            
        Returns:
            metadata: Signal metadata dictionary
        """
        from .validator import SignalValidator
        
        metadata = {
            'signal_type': signal_type,
            'sampling_rate': sampling_rate,
            'duration': len(signal) / sampling_rate,
            'n_samples': len(signal),
            'statistics': {
                'rms': float(SignalValidator.compute_rms(signal)),
                'mean': float(np.mean(signal)),
                'std': float(np.std(signal)),
                'min': float(np.min(signal)),
                'max': float(np.max(signal)),
                'peak': float(np.max(np.abs(signal)))
            },
            'checksum': hashlib.md5(signal.tobytes()).hexdigest()
        }
        
        if additional_info:
            metadata['additional_info'] = additional_info
            
        return metadata
    
    def save_session(self, filename: Optional[str] = None, format: str = 'json') -> Path:
        """
        Save current session metadata
        
        Args:
            filename: Custom filename (auto-generated if None)
            format: Output format ('json' or 'yaml')
            
        Returns:
            file_path: Path to saved file
        """
        if filename is None:
            filename = f"{self.current_session['session_id']}_metadata"
            
        self.current_session['end_time'] = datetime.now().isoformat()
        self.current_session['total_transformations'] = len(self.current_session['transformations'])
        
        if format == 'json':
            file_path = self.log_dir / f"{filename}.json"
            with open(file_path, 'w') as f:
                json.dump(self.current_session, f, indent=2)
        elif format == 'yaml':
            file_path = self.log_dir / f"{filename}.yaml"
            with open(file_path, 'w') as f:
                yaml.dump(self.current_session, f, default_flow_style=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
            
        return file_path
    
    def load_session(self, file_path: Path) -> Dict[str, Any]:
        """
        Load session metadata from file
        
        Args:
            file_path: Path to metadata file
            
        Returns:
            session_data: Loaded session data
        """
        file_path = Path(file_path)
        
        if file_path.suffix == '.json':
            with open(file_path, 'r') as f:
                return json.load(f)
        elif file_path.suffix in ['.yaml', '.yml']:
            with open(file_path, 'r') as f:
                return yaml.safe_load(f)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    def generate_report(self) -> str:
        """
        Generate human-readable report of current session
        
        Returns:
            report: Formatted report string
        """
        report_lines = [
            f"Synthetic Data Generation Report",
            f"================================",
            f"Session ID: {self.current_session['session_id']}",
            f"Start Time: {self.current_session['start_time']}",
            f"Total Transformations: {len(self.current_session['transformations'])}",
            f"",
            f"Transformations Applied:",
            f"------------------------"
        ]
        
        for i, transform in enumerate(self.current_session['transformations'], 1):
            report_lines.extend([
                f"\n{i}. {transform['module']}",
                f"   Time: {transform['timestamp']}",
                f"   Parameters: {json.dumps(transform['parameters'], indent=6)}",
                f"   Input RMS: {transform['input']['statistics']['rms']:.4f}",
                f"   Output RMS: {transform['output']['statistics']['rms']:.4f}"
            ])
            
            if transform['validation']:
                report_lines.append(f"   Validation: {json.dumps(transform['validation'], indent=6)}")
        
        return "\n".join(report_lines)