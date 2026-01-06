#!/bin/bash

# Activate virtual environment and run analysis
# Usage: ./run_analysis.sh <video_path>

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

VIDEO_PATH="${1:-annotated_1754930729.mp4}"

echo "===================================="
echo "Football Tactical Analysis"
echo "===================================="
echo ""
echo "Video: $VIDEO_PATH"
echo ""

# Check if video exists
if [ ! -f "$VIDEO_PATH" ]; then
    echo "❌ Error: Video file not found: $VIDEO_PATH"
    echo ""
    echo "Please provide the correct path:"
    echo "  ./run_analysis.sh /path/to/your/video.mp4"
    echo ""
    exit 1
fi

# Activate virtual environment
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
    PYTHON_CMD="python"
else
    echo "No virtual environment found, using python3..."
    PYTHON_CMD="python3"
fi

echo ""
echo "Starting analysis..."
echo ""

# Run analysis with calibration
$PYTHON_CMD main_pipeline.py \
    --input "$VIDEO_PATH" \
    --output "outputs/videos/analyzed_$(date +%s).mp4" \
    --calibrate \
    --export-json "outputs/data/analysis_$(date +%s).json" \
    --export-csv "outputs/data/analysis_$(date +%s).csv"

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo ""
    echo "===================================="
    echo "✅ Analysis Complete!"
    echo "===================================="
    echo ""
    echo "Outputs saved to outputs/ directory"
    echo ""
else
    echo ""
    echo "❌ Analysis failed with exit code $EXIT_CODE"
    echo ""
fi

exit $EXIT_CODE
