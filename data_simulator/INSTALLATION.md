# Installation Guide

## Prerequisites

- Python 3.8 or higher
- pip package manager

## Installation Steps

1. **Clone the repository** (if not already done):
   ```bash
   git clone https://github.com/yourusername/vibration-data-simulator.git
   cd vibration-data-simulator
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install the package**:
   
   For development with all dependencies:
   ```bash
   pip install -e ".[dev]"
   ```
   
   For standard installation:
   ```bash
   pip install -e .
   ```
   
   Or install dependencies first:
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation**:
   ```bash
   python test_simulator.py
   ```

## Quick Test

After installation, test the simulator:

```python
from vibration_simulator import VibrationSimulator

# Create simulator instance
simulator = VibrationSimulator()

# Generate a test signal
time, signal = simulator.generate_base_signal(
    signal_type='bearing_fault',
    duration=1.0,
    sampling_rate=10000
)

print(f"Generated signal with {len(signal)} samples")
```

## Troubleshooting

### Import Error: No module named 'numpy'
Install the required dependencies:
```bash
pip install -r requirements.txt
```

### Permission Denied
If you get permission errors, try installing with user flag:
```bash
pip install --user -r requirements.txt
```

### Virtual Environment Issues
Make sure you've activated your virtual environment:
```bash
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

## Docker Installation (Alternative)

If you prefer using Docker:

1. Build the Docker image:
   ```bash
   docker build -t vibration-simulator .
   ```

2. Run the container:
   ```bash
   docker run -it -v $(pwd)/data:/app/data vibration-simulator
   ```

## Next Steps

1. Check out the examples in `examples/demo_vibration_simulator.ipynb`
2. Read the comprehensive documentation in `README.md`
3. Try the command-line interface: `python generate_data.py --help`