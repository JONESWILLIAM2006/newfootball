# Quick Reference - Football Tactical Analysis System

## Installation

```bash
./install.sh
```

## Basic Commands

### Full Analysis
```bash
python main_pipeline.py \
  --input match.mp4 \
  --output analyzed.mp4 \
  --calibrate
```

### Process Specific Frames
```bash
python main_pipeline.py \
  --input match.mp4 \
  --output output.mp4 \
  --start-frame 0 \
  --end-frame 900
```

### Custom Export Paths
```bash
python main_pipeline.py \
  --input match.mp4 \
  --output videos/analyzed.mp4 \
  --export-json data/match.json \
  --export-csv data/match.csv
```

## Python API

### Basic Usage
```python
from main_pipeline import TacticalAnalysisPipeline

pipeline = TacticalAnalysisPipeline("match.mp4")
pipeline.calibrate_homography()
results = pipeline.process("output.mp4")
pipeline.export_json("data.json")
```

### Process Specific Range
```python
pipeline.process(
    output_path="output.mp4",
    start_frame=0,
    end_frame=300,
    enable_all=True
)
```

## Configuration

Edit `config.yaml` for:
- Detection thresholds
- Tracking parameters  
- Visualization colors
- Tactical map position
- Advanced metrics options

## Common Settings

### Use CPU Instead of GPU
```yaml
detection:
  device: "cpu"
```

### Adjust Detection Sensitivity
```yaml
detection:
  confidence_threshold: 0.5  # Higher = fewer false positives
```

### Change Team Colors
```yaml
visualization:
  team_colors:
    team_0: [255, 0, 0]  # Red (BGR)
    team_1: [0, 255, 0]  # Green
```

### Disable Tactical Map
```yaml
visualization:
  tactical_map:
    enabled: false
```

## Outputs

- **Video**: Annotated MP4 with all overlays
- **JSON**: Complete event and metric data
- **CSV**: Frame-by-frame statistics

## Troubleshooting

### CUDA Not Available
Set `device: "cpu"` in config.yaml

### Slow Processing
- Enable frame skip: `frame_skip: 1`
- Reduce resolution in config
- Disable heavy features

### Poor Team Classification
- Adjust `confidence_threshold`
- Increase `min_samples_for_classification`

## Support

See README.md for full documentation
