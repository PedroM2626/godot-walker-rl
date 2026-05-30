FROM python:3.10-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    wget \
    curl \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Expose Godot RL Port and MLflow Port
EXPOSE 11008
EXPOSE 5000

# Set environment variables for MLflow
ENV MLFLOW_TRACKING_URI=sqlite:///mlflow.db

# Default command to run training
CMD ["python", "train.py"]
