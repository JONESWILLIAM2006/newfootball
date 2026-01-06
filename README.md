# Football Tactical Analysis System

A comprehensive AI-powered football tactical analysis system that provides professional-grade insights from match videos.

## 🚀 Features

### Core Features
- **Player Detection & Tracking** - YOLOv8/v11 with DeepSORT for stable player IDs
- **Team Classification** - Automatic jersey color clustering (KMeans)
- **Formation Analysis** - Automatic shape detection (4-4-2, 4-3-3, etc.)
- **Pass Detection** - Real-time pass tracking with success/failure analysis
- **Space Control** - Voronoi diagrams for tactical space dominance
- **Ball Tracking** - Kalman filtering for smooth trajectory prediction

### Advanced Features
- **Pressure Index** - Per-player defensive pressure calculation
- **Line-Breaking Passes** - Automatic detection of defensive line penetration
- **Player Role Assignment** - Auto-classify GK/DF/MF/FW based on position
- **Distance Covered** - Track player movement and workrate
- **Sprint Detection** - Identify high-intensity runs
- **PPDA** - Passes Per Defensive Action metrics
- **Numerical Overloads** - Zone-based advantage detection

### Visualization
- **Rich Video Overlays** - Player IDs, formations, passes, pressure zones
- **Mini Tactical Map** - Real-time 2D pitch view with player positions
- **Pass Arrows** - Visualize passing networks and sequences
- **Formation Lines** - Show defensive/midfield/attacking structure
- **Stats Panel** - Live statistics overlay

## 📋 Requirements

### Hardware
- **Recommended**: NVIDIA GPU with CUDA support (RTX 2060+)
- **Minimum RAM**: 8GB (16GB recommended)
- **CPU**: Multi-core processor for real-time processing

### Software
- Python 3.8+
- CUDA 11.0+ (for GPU acceleration)

## 🔧 Installation

```bash
# Clone repository
cd football_analysis_system

# Install dependencies
pip install -r requirements.txt

# Install package
pip install -e .
```

## 🎯 Quick Start

### 1. Basic Usage

```python
from main_pipeline import TacticalAnalysisPipeline

# Initialize
pipeline = TacticalAnalysisPipeline(
    video_path="match.mp4",
    config_path="config.yaml"
)

# Calibrate homography (one-time)
pipeline.calibrate_homography()

# Process video
results = pipeline.process(
    output_path="analyzed_match.mp4",
    enable_all=True
)

# Export data
pipeline.export_json("match_data.json")
pipeline.export_csv("match_data.csv")
```

### 2. Command Line

```bash
# Full analysis with calibration
python main_pipeline.py \
  --input match.mp4 \
  --output analyzed_match.mp4 \
  --calibrate \
  --export-json data.json \
  --export-csv data.csv

# Process specific frame range
python main_pipeline.py \
  --input match.mp4 \
  --output output.mp4 \
  --start-frame 0 \
  --end-frame 900
```

## 🎨 Homography Calibration

For accurate pitch coordinate transformation, you need to calibrate once per video:

1. Run with `--calibrate` flag or call `calibrate_homography()`
2. Click on **4 corners** of the pitch in this order:
   - Top-left corner
   - Top-right corner
   - Bottom-right corner
   - Bottom-left corner
3. Press **'c'** to confirm, **'q'** to skip
4. Calibration is saved to `homography_matrix.npy` for reuse

## ⚙️ Configuration

Edit `config.yaml` to customize:

- **Detection thresholds** - Confidence, IOU
- **Tracking parameters** - max_age, min_hits
- **Team colors** - Visualization colors
- **Tactical map** - Position, size, opacity
- **Advanced metrics** - Pressure radius, sprint threshold
- **Performance** - GPU/CPU, frame skip

## 📊 Output Formats

### Video Output
Annotated video with:
- Player bounding boxes (color-coded by team)
- Player IDs and roles (GK, DF, MF, FW)
- Formation lines
- Pass arrows
- Mini tactical map overlay
- Live statistics panel

### JSON Output
```json
{
  "video_info": {...},
  "summary": {
    "total_passes": 45,
    "frames_analyzed": 900
  },
  "events": [
    {
      "type": "pass",
      "from": 7,
      "to": 9,
      "distance": 12.5,
      "success": true,
      "pass_type": "short"
    }
  ],
  "frame_data": [...]
}
```

### CSV Output
Frame-by-frame data including:
- Player counts per team
- Formations detected
- Space control percentages
- Overload counts

## 🏗️ Architecture

```
Video Input
    ↓
┌─────────────────────────────────────┐
│  1. Detection (YOLOv8/v11)         │
│     - Players, Ball, Referees       │
└──────────────┬──────────────────────┘
               ↓
┌─────────────────────────────────────┐
│  2. Tracking (DeepSORT)            │
│     - Stable Player IDs             │
│     - Ball Trajectory (Kalman)      │
└──────────────┬──────────────────────┘
               ↓
┌─────────────────────────────────────┐
│  3. Team Classification            │
│     - Jersey Color Clustering       │
└──────────────┬──────────────────────┘
               ↓
┌─────────────────────────────────────┐
│  4. Homography Transform           │
│     - Image → Pitch Coordinates     │
└──────────────┬──────────────────────┘
               ↓
┌─────────────────────────────────────┐
│  5. Tactical Analysis (Parallel)   │
│     ├─ Formation Analysis           │
│     ├─ Pass Detection               │
│     ├─ Space Control (Voronoi)      │
│     ├─ Pressure Metrics             │
│     ├─ Line-Breaking Detection      │
│     └─ Player Role Assignment       │
└──────────────┬──────────────────────┘
               ↓
┌─────────────────────────────────────┐
│  6. Visualization                  │
│     ├─ Video Overlays               │
│     └─ Tactical Map                 │
└──────────────┬──────────────────────┘
               ↓
    Output (Video + Data)
```

## 📁 Project Structure

```
football_analysis_system/
├── core/
│   ├── detection.py          # YOLO object detection
│   ├── tracking.py            # DeepSORT multi-object tracking
│   └── team_classification.py # Jersey color clustering
├── tactical/
│   ├── homography.py          # Pitch coordinate transform
│   ├── formation_analysis.py  # Team shape detection
│   ├── pass_detection.py      # Pass event tracking
│   └── space_control.py       # Voronoi space analysis
├── advanced/
│   └── metrics.py             # Pressure, roles, PPDA
├── visualization/
│   ├── overlay_renderer.py    # Video annotations
│   ├── tactical_map.py        # Mini pitch overlay
│   └── pitch_template.py      # Pitch drawing
├── utils/
│   └── utils.py               # Helper functions
├── examples/
│   └── basic_analysis.py      # Usage examples
├── main_pipeline.py           # Main integration
├── config.yaml                # Configuration
├── requirements.txt           # Dependencies
└── README.md                  # This file
```

## 🎥 Example Results

After processing, you'll get:

✅ **Annotated Video** with all overlays
✅ **JSON Data** with all events and metrics
✅ **CSV Data** for frame-by-frame analysis
✅ **Pass Networks** showing team connectivity
✅ **Formation Recognition** (e.g., "4-3-3")
✅ **Space Control** percentages per team
✅ **Tactical Overloads** highlighted on pitch

## 🔍 Troubleshooting

### GPU Not Detected
```yaml
# In config.yaml, set:
detection:
  device: "cpu"
```

### Low FPS Processing
- Reduce input resolution in config
- Enable frame skipping: `frame_skip: 1` (process every 2nd frame)
- Disable heavy features: `show_pressure_heatmap: false`

### Homography Issues
- Ensure clear pitch markings visible
- Click corners precisely
- Use a frame with good pitch visibility

### Team Classification Errors
- Adjust `confidence_threshold` in detection config
- Increase `min_samples_for_classification`
- Check lighting conditions in video

## 📝 Citation

If you use this system in your research, please cite:

```
@software{football_tactical_analysis,
  title={AI-Powered Football Tactical Analysis System},
  year={2026},
  author={Football Analysis Team}
}
```

## 📄 License

MIT License - feel free to use and modify

## 🤝 Contributing

Contributions welcome! Please open issues or pull requests.

## 📧 Support

For questions or issues, please open a GitHub issue.

---

**Built with ❤️ for football analytics**
# newfootball
