"""Basic usage example for tactical analysis."""

from main_pipeline import TacticalAnalysisPipeline

# Initialize pipeline
pipeline = TacticalAnalysisPipeline(
    video_path="sample_match.mp4",
    config_path="config.yaml"
)

# Step 1: Calibrate homography (one-time setup)
print("=== Homography Calibration ===")
print("Click on 4 corners of the pitch in the order:")
print("1. Top-left corner")
print("2. Top-right corner")
print("3. Bottom-right corner")
print("4. Bottom-left corner")
print("Press 'c' when done, 'q' to skip")

pipeline.calibrate_homography(frame_number=0)

# Step 2: Process video with all features
print("\n=== Processing Video ===")

results = pipeline.process(
    output_path="output_analyzed.mp4",
    start_frame=0,
    end_frame=300,  # Process first 300 frames (~10 seconds)
    enable_all=True
)

# Step 3: Export results
print("\n=== Exporting Results ===")

pipeline.export_json("match_data.json")
pipeline.export_csv("match_data.csv")

# Step 4: Print summary
print("\n=== Analysis Summary ===")
print(f"Total frames processed: {results['summary']['frames_analyzed']}")
print(f"Total passes detected: {results['summary']['total_passes']}")
print(f"Output video: output_analyzed.mp4")
print(f"JSON data: match_data.json")
print(f"CSV data: match_data.csv")

print("\n✅ Analysis complete!")
