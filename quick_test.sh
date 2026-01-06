#!/bin/bash

# Quick test analysis (first 5 seconds, no calibration)
# Usage: ./quick_test.sh <video_path>

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

VIDEO_PATH="${1:-annotated_1754930729.mp4}"

echo "===================================="
echo "Quick Test Analysis (5 seconds)"
echo "===================================="
echo ""

# Check if video exists
if [ ! -f "$VIDEO_PATH" ]; then
    echo "❌ Error: Video file not found: $VIDEO_PATH"
    echo ""
    echo "Usage: ./quick_test.sh /path/to/video.mp4"
    echo ""
    exit 1
fi

# Use venv python or fallback to python3
if [ -d "venv" ]; then
    source venv/bin/activate
    PYTHON_CMD="python"
else
    PYTHON_CMD="python3"
fi

echo "Processing first 150 frames (5 seconds @ 30fps)..."
echo ""

# Run without calibration for quick test
$PYTHON_CMD main_pipeline.py \
    --input "$VIDEO_PATH" \
    --output "outputs/videos/quick_test.mp4" \
    --start-frame 0 \
    --end-frame 150 \
    --export-json "outputs/data/quick_test.json"

echo ""
echo "✅ Quick test complete!"
echo "Output: outputs/videos/quick_test.mp4"
echo ""
echo "To run full analysis with calibration, use:"
echo "  ./run_analysis.sh $VIDEO_PATH"
