"""Streamlit Dashboard for Football Tactical Analysis."""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import json
from pathlib import Path

# Set page config
st.set_page_config(
    page_title="Football Tactical Analysis",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stProgress > div > div > div > div {
        background-color: #1E88E5;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<p class="main-header">⚽ Football Tactical Analysis System</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">AI-Powered Match Analysis with Player Tracking, Team Classification & Tactical Insights</p>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("⚙️ Settings")

# Video source selection
video_source = st.sidebar.radio(
    "Video Source",
    ["Upload Video", "Use Sample Video"]
)

video_path = None

if video_source == "Upload Video":
    uploaded_file = st.sidebar.file_uploader("Upload Match Video", type=['mp4', 'avi', 'mov'])
    if uploaded_file:
        # Save to temp file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_file.read())
        video_path = tfile.name
        st.sidebar.success(f"✅ Video uploaded: {uploaded_file.name}")
else:
    # Use the sample video
    sample_path = "/Users/a.joneswilliam/sri.html/outputs/annotated_1754930729.mp4"
    if os.path.exists(sample_path):
        video_path = sample_path
        st.sidebar.success("✅ Using sample video")
    else:
        st.sidebar.warning("⚠️ Sample video not found")

# Analysis settings
st.sidebar.markdown("---")
st.sidebar.subheader("🎛️ Analysis Options")

enable_tracking = st.sidebar.checkbox("Player Tracking", value=True)
enable_team_classification = st.sidebar.checkbox("Team Classification", value=True)
enable_ball_tracking = st.sidebar.checkbox("Ball Tracking", value=True)
enable_tactical_map = st.sidebar.checkbox("Show Tactical Map", value=True)

# Frame range
st.sidebar.markdown("---")
st.sidebar.subheader("📊 Processing Range")
start_frame = st.sidebar.number_input("Start Frame", min_value=0, value=0)
end_frame = st.sidebar.number_input("End Frame (0 = all)", min_value=0, value=0)

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 Video Preview")
    
    if video_path and os.path.exists(video_path):
        # Show video info
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        
        st.video(video_path)
        
        # Video info metrics
        info_cols = st.columns(4)
        info_cols[0].metric("Frames", total_frames)
        info_cols[1].metric("FPS", f"{fps:.1f}")
        info_cols[2].metric("Resolution", f"{width}x{height}")
        info_cols[3].metric("Duration", f"{total_frames/fps:.1f}s")
    else:
        st.info("👆 Select a video source from the sidebar")

with col2:
    st.subheader("📊 Quick Stats")
    
    # Check for existing analysis
    json_path = Path("analysis_data.json")
    if json_path.exists():
        with open(json_path) as f:
            data = json.load(f)
        
        summary = data.get('summary', {})
        video_info = data.get('video_info', {})
        
        st.metric("Frames Analyzed", summary.get('frames_analyzed', 0))
        st.metric("Passes Detected", summary.get('total_passes', 0))
        
        # Team distribution from last frame
        if data.get('frame_data'):
            last_frame = data['frame_data'][-1]
            st.metric("Team 0 Players", last_frame.get('team_0_count', 0))
            st.metric("Team 1 Players", last_frame.get('team_1_count', 0))
    else:
        st.info("Run analysis to see statistics")

# Analysis section
st.markdown("---")
st.subheader("🚀 Run Analysis")

analyze_col1, analyze_col2 = st.columns([3, 1])

with analyze_col1:
    if st.button("▶️ Start Tactical Analysis", type="primary", use_container_width=True):
        if video_path:
            st.markdown("### 🔄 Processing...")
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                # Import modules
                status_text.text("Loading AI models...")
                progress_bar.progress(10)
                
                from utils.utils import load_config
                from core.detection import ObjectDetector
                from core.tracking import MultiObjectTracker, BallTracker
                from core.team_classification import TeamClassifier
                from visualization.overlay_renderer import OverlayRenderer
                from visualization.tactical_map import TacticalMap
                
                # Load config
                config = load_config("config.yaml")
                
                status_text.text("Initializing detector...")
                progress_bar.progress(20)
                detector = ObjectDetector(config)
                
                status_text.text("Initializing tracker...")
                progress_bar.progress(30)
                tracker = MultiObjectTracker(config)
                ball_tracker = BallTracker(config)
                team_classifier = TeamClassifier(config)
                renderer = OverlayRenderer(config)
                tactical_map = TacticalMap(config)
                
                # Open video
                cap = cv2.VideoCapture(video_path)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                
                # Output video
                output_path = "outputs/videos/streamlit_analysis.mp4"
                os.makedirs("outputs/videos", exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                
                # Frame range
                actual_end = total_frames if end_frame == 0 else min(end_frame, total_frames)
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                
                frame_data = []
                all_events = []
                
                status_text.text("Processing frames...")
                
                # Process frames
                for frame_num in range(start_frame, actual_end):
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    # Update progress
                    progress = 30 + int(60 * (frame_num - start_frame) / (actual_end - start_frame))
                    progress_bar.progress(progress)
                    status_text.text(f"Processing frame {frame_num + 1}/{actual_end}...")
                    
                    # Detection
                    detections = detector.detect(frame)
                    
                    # Tracking
                    tracked_data = tracker.update_players_and_ball(detections, frame)
                    tracked_players = tracked_data.get('players', [])
                    
                    # Ball tracking
                    ball_det = detections['ball'][0] if detections['ball'] else None
                    ball_pos = ball_tracker.update(ball_det)
                    
                    # Team classification
                    if frame_num % 30 == 0:
                        team_classifier.classify_teams(frame, tracked_players)
                    else:
                        team_classifier.update_player_team(frame, tracked_players, smooth_updates=True)
                    
                    # Get team players
                    team_0 = team_classifier.get_team_players(tracked_players, 0)
                    team_1 = team_classifier.get_team_players(tracked_players, 1)
                    
                    # Visualization
                    vis_frame = frame.copy()
                    vis_frame = renderer.render_players(vis_frame, tracked_players, team_classifier)
                    
                    if ball_det:
                        vis_frame = renderer.render_ball(vis_frame, ball_det['bbox'], ball_tracker.get_trajectory())
                    
                    # Stats panel
                    stats = {
                        'Frame': frame_num,
                        'Players': len(tracked_players),
                        'Team 0': len(team_0),
                        'Team 1': len(team_1)
                    }
                    vis_frame = renderer.render_stats_panel(vis_frame, stats)
                    
                    # Write frame
                    out.write(vis_frame)
                    
                    # Store data
                    frame_data.append({
                        'frame': frame_num,
                        'players': len(tracked_players),
                        'team_0_count': len(team_0),
                        'team_1_count': len(team_1)
                    })
                
                cap.release()
                out.release()
                
                # Save JSON
                progress_bar.progress(95)
                status_text.text("Saving results...")
                
                results = {
                    'video_info': {
                        'path': video_path,
                        'fps': fps,
                        'total_frames': total_frames,
                        'resolution': [width, height]
                    },
                    'summary': {
                        'frames_analyzed': len(frame_data),
                        'total_passes': 0
                    },
                    'frame_data': frame_data
                }
                
                with open('analysis_data.json', 'w') as f:
                    json.dump(results, f, indent=2)
                
                progress_bar.progress(100)
                status_text.text("✅ Analysis complete!")
                
                st.success(f"✅ Analysis complete! Processed {len(frame_data)} frames.")
                st.balloons()
                
                # Show output
                st.markdown("### 📹 Analyzed Video")
                if os.path.exists(output_path):
                    st.video(output_path)
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
        else:
            st.warning("⚠️ Please select a video first")

with analyze_col2:
    st.markdown("""
    **What will be analyzed:**
    - 🎯 Player Detection (YOLO)
    - 🔢 Stable Player IDs (DeepSORT)
    - 👕 Team Classification
    - ⚽ Ball Tracking
    - 📊 Real-time Statistics
    """)

# Results section
st.markdown("---")
st.subheader("📈 Analysis Results")

results_tab1, results_tab2, results_tab3 = st.tabs(["📹 Output Video", "📊 Statistics", "📁 Export"])

with results_tab1:
    output_video = "outputs/videos/streamlit_analysis.mp4"
    if os.path.exists(output_video):
        st.video(output_video)
    else:
        st.info("Run analysis to generate output video")

with results_tab2:
    json_path = Path("analysis_data.json")
    if json_path.exists():
        with open(json_path) as f:
            data = json.load(f)
        
        if data.get('frame_data'):
            import pandas as pd
            df = pd.DataFrame(data['frame_data'])
            
            # Charts
            st.line_chart(df.set_index('frame')[['team_0_count', 'team_1_count']])
            
            st.markdown("### Player Count Summary")
            col1, col2, col3 = st.columns(3)
            col1.metric("Avg Players", f"{df['players'].mean():.1f}")
            col2.metric("Avg Team 0", f"{df['team_0_count'].mean():.1f}")
            col3.metric("Avg Team 1", f"{df['team_1_count'].mean():.1f}")
            
            st.dataframe(df, use_container_width=True)
    else:
        st.info("Run analysis to see statistics")

with results_tab3:
    col1, col2 = st.columns(2)
    
    with col1:
        if os.path.exists("analysis_data.json"):
            with open("analysis_data.json", "rb") as f:
                st.download_button(
                    "📥 Download JSON Data",
                    f,
                    file_name="analysis_data.json",
                    mime="application/json"
                )
    
    with col2:
        if os.path.exists("analysis_data.csv"):
            with open("analysis_data.csv", "rb") as f:
                st.download_button(
                    "📥 Download CSV Data",
                    f,
                    file_name="analysis_data.csv",
                    mime="text/csv"
                )

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666;">
    <p>⚽ Football Tactical Analysis System | Built with YOLOv8, DeepSORT, and Streamlit</p>
</div>
""", unsafe_allow_html=True)
