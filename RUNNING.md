# Running the Analysis

## Option 1: Quick Test (Recommended First)

Test with first 5 seconds (no calibration needed):

```bash
./quick_test.sh /path/to/annotated_1754930729.mp4
```

This will:
- Process first 150 frames (~5 seconds)
- Skip homography calibration
- Generate quick output for testing

## Option 2: Full Analysis with Calibration

For complete analysis with all features:

```bash
./run_analysis.sh /path/to/annotated_1754930729.mp4
```

This will:
1. Prompt you to click 4 pitch corners for calibration
2. Process entire video with all features
3. Generate annotated video + JSON/CSV data

## Option 3: Direct Python Command

Using the virtual environment:

```bash
source venv/bin/activate
python main_pipeline.py --input annotated_1754930729.mp4 --output analyzed.mp4
```

Or without venv:

```bash
python3 main_pipeline.py --input annotated_1754930729.mp4 --output analyzed.mp4
```

## Locating Your Video

If you need to find your video file:

```bash
# Search for the video
find ~ -name "annotated_1754930729.mp4" 2>/dev/null

# Copy it to this directory
cp /path/to/annotated_1754930729.mp4 .

# Then run:
./quick_test.sh annotated_1754930729.mp4
```

## Expected Output

After running, check:
- `outputs/videos/` - Annotated video files
- `outputs/data/` - JSON and CSV data files

## Troubleshooting

**"command not found: python"**
- Use `python3` instead or activate venv: `source venv/bin/activate`

**"Video file not found"**
- Provide full path: `./run_analysis.sh /full/path/to/video.mp4`
- Or copy video to this directory first

**CUDA not available**
- This is fine! System will use CPU (slower but works)
- To enable GPU, install CUDA toolkit matching your PyTorch version
