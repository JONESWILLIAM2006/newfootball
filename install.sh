#!/bin/bash

echo "=================================="
echo "Football Tactical Analysis System"
echo "Installation Script"
echo "=================================="
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"
echo ""

# Create virtual environment (optional but recommended)
read -p "Create virtual environment? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    echo "Virtual environment activated"
    echo ""
fi

# Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt
echo ""

# Install package
echo "Installing football-tactical-analysis package..."
pip install -e .
echo ""

# Download YOLO model
echo "Downloading YOLOv8x model..."
python3 -c "from ultralytics import YOLO; model = YOLO('yolov8x.pt')"
echo ""

# Create output directories
echo "Creating output directories..."
mkdir -p outputs
mkdir -p outputs/videos
mkdir -p outputs/data
mkdir -p outputs/reports
echo ""

echo "=================================="
echo "Installation Complete!"
echo "=================================="
echo ""
echo "Next steps:"
echo "1. Place your video file in the project directory"
echo "2. Run: python main_pipeline.py --input your_video.mp4 --calibrate --output outputs/videos/analyzed.mp4"
echo "3. Or use the example script: python examples/basic_analysis.py"
echo ""
echo "For help: python main_pipeline.py --help"
echo ""

# Check CUDA availability
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available())" 2>/dev/null || echo "PyTorch not installed yet - will be installed with dependencies"
