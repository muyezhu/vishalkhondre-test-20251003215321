FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY setup.py .
COPY README.md .

# Install the package
RUN pip install -e .

# Copy additional files
COPY generate_data.py .
COPY config_example.yaml .
COPY examples/ ./examples/

# Create data directory
RUN mkdir -p /app/data

# Set environment variable
ENV PYTHONUNBUFFERED=1

# Default command
CMD ["python", "generate_data.py", "--help"]