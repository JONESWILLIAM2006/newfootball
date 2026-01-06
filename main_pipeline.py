"""Main tactical analysis pipeline integrating all modules."""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from tqdm import tqdm
import json

from utils.utils import load_config, setup_logging, bbox_bottom_center
from core.detection import ObjectDetector
from core.tracking import MultiObjectTracker, BallTracker
from core.team_classification import TeamClassifier
from tactical.homography import HomographyTransform
from tactical.formation_analysis import FormationAnalyzer
from tactical.pass_detection import PassDetector
from tactical.space_control import SpaceControlAnalyzer
from advanced.metrics import AdvancedMetrics
from visualization.overlay_renderer import OverlayRenderer
from visualization.tactical_map import TacticalMap

logger = logging.getLogger(__name__)


class TacticalAnalysisPipeline:
    """
    Main pipeline for comprehensive football tactical analysis.
    """
    
    def __init__(self, video_path: str, config_path: str = "config.yaml"):
        """
        Initialize analysis pipeline.
        
        Args:
            video_path: Path to input video
            config_path: Path to configuration file
        """
        self.video_path = video_path
        self.config = load_config(config_path)
        
        # Setup logging
        global logger
        logger = setup_logging(self.config)
        
        logger.info(f"Initializing Tactical Analysis Pipeline for {video_path}")
        
        # Initialize all modules
        self.detector = ObjectDetector(self.config)
        self.tracker = MultiObjectTracker(self.config)
        self.ball_tracker = BallTracker(self.config)
        self.team_classifier = TeamClassifier(self.config)
        self.homography = HomographyTransform(self.config)
        self.formation_analyzer = FormationAnalyzer(self.config)
        self.pass_detector = PassDetector(self.config)
        self.space_analyzer = SpaceControlAnalyzer(self.config)
        self.metrics = AdvancedMetrics(self.config)
        self.renderer = OverlayRenderer(self.config)
        self.tactical_map = TacticalMap(self.config)
        
        # Video capture
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        logger.info(f"Video: {self.frame_width}x{self.frame_height} @ {self.fps} fps, "
                   f"{self.total_frames} frames")
        
        # Analysis data storage
        self.frame_data = []
        self.all_events = []
        self.player_stats = {}
        
        # Output writer
        self.output_writer = None
        
        logger.info("Pipeline initialization complete")
    
    def calibrate_homography(self, frame_number: int = 0):
        """Calibrate homography transformation interactively."""
        logger.info("Starting homography calibration")
        
        # Get frame for calibration
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = self.cap.read()
        
        if not ret:
            logger.error("Could not read calibration frame")
            return False
        
        success = self.homography.calibrate_interactive(frame)
        
        # Reset video to beginning
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        return success
    
    def process(
        self,
        output_path: str = "output_analysis.mp4",
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        enable_all: bool = True
    ) -> Dict:
        """
        Process video and perform tactical analysis.
        
        Args:
            output_path: Path for output video
            start_frame: Start frame number
            end_frame: End frame number (None = until end)
            enable_all: Enable all features
        
        Returns:
            Analysis results dictionary
        """
        logger.info("Starting video processing")
        
        # Check homography calibration
        if not self.homography.is_calibrated():
            logger.warning("Homography not calibrated - some features will be limited")
            logger.info("Run calibrate_homography() first for full functionality")
        
        # Setup output video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.output_writer = cv2.VideoWriter(
            output_path,
            fourcc,
            self.fps,
            (self.frame_width, self.frame_height)
        )
        
        # Set frame range
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        if end_frame is None:
            end_frame = self.total_frames
        
        frame_count = end_frame - start_frame
        
        # Process frames
        with tqdm(total=frame_count, desc="Processing") as pbar:
            for frame_num in range(start_frame, end_frame):
                ret, frame = self.cap.read()
                
                if not ret:
                    logger.warning(f"Could not read frame {frame_num}")
                    break
                
                # Process frame
                processed_frame, frame_data = self._process_frame(
                    frame,
                    frame_num,
                    enable_all
                )
                
                # Write output
                self.output_writer.write(processed_frame)
                
                # Store data
                self.frame_data.append(frame_data)
                
                pbar.update(1)
        
        # Cleanup
        self.output_writer.release()
        self.cap.release()
        
        logger.info(f"Processing complete. Output saved to {output_path}")
        
        # Compile results
        results = self._compile_results()
        
        return results
    
    def _process_frame(
        self,
        frame: np.ndarray,
        frame_num: int,
        enable_all: bool
    ) -> Tuple[np.ndarray, Dict]:
        """Process a single frame."""
        
        # 1. Detection
        detections = self.detector.detect(frame)
        
        # 2. Tracking
        tracked_data = self.tracker.update_players_and_ball(detections, frame)
        tracked_players = tracked_data.get('players', [])
        
        # Ball tracking
        ball_detection = detections['ball'][0] if detections['ball'] else None
        ball_position_img = self.ball_tracker.update(ball_detection)
        ball_trajectory_img = self.ball_tracker.get_trajectory()
        
        # 3. Team classification
        if frame_num % 30 == 0:  # Update every second
            self.team_classifier.classify_teams(frame, tracked_players)
        else:
            self.team_classifier.update_player_team(frame, tracked_players, smooth_updates=True)
        
        # Get team-separated players
        team_0_players = self.team_classifier.get_team_players(tracked_players, 0)
        team_1_players = self.team_classifier.get_team_players(tracked_players, 1)
        
        # 4. Homography transformation (if calibrated)
        ball_position_pitch = None
        team_0_positions_pitch = []
        team_1_positions_pitch = []
        all_positions_pitch = []
        
        if self.homography.is_calibrated():
            # Transform ball
            if ball_position_img:
                ball_position_pitch = self.homography.image_to_pitch(ball_position_img)
            
            # Transform players
            for player in team_0_players:
                pos_img = bbox_bottom_center(player['bbox'])
                pos_pitch = self.homography.image_to_pitch(pos_img)
                if pos_pitch:
                    team_0_positions_pitch.append(pos_pitch)
                    all_positions_pitch.append((*pos_pitch, 0))
            
            for player in team_1_players:
                pos_img = bbox_bottom_center(player['bbox'])
                pos_pitch = self.homography.image_to_pitch(pos_img)
                if pos_pitch:
                    team_1_positions_pitch.append(pos_pitch)
                    all_positions_pitch.append((*pos_pitch, 1))
        
        # 5. Formation analysis
        formation_team_0 = None
        formation_team_1 = None
        
        if enable_all and team_0_positions_pitch:
            formation_team_0, lines_0 = self.formation_analyzer.analyze_formation(
                team_0_positions_pitch, attacking_direction=1
            )
        
        if enable_all and team_1_positions_pitch:
            formation_team_1, lines_1 = self.formation_analyzer.analyze_formation(
                team_1_positions_pitch, attacking_direction=-1
            )
        
        # 6. Pass detection
        pass_event = None
        if enable_all and ball_position_pitch:
            # Create player positions dict
            players_positions = {}
            for player in tracked_players:
                pos_img = bbox_bottom_center(player['bbox'])
                pos_pitch = self.homography.image_to_pitch(pos_img)
                if pos_pitch:
                    players_positions[player['track_id']] = pos_pitch
            
            pass_event = self.pass_detector.update(
                ball_position_pitch,
                players_positions,
                frame_num
            )
            
            if pass_event:
                self.all_events.append(pass_event)
        
        # 7. Space control
        space_control = None
        overloads = []
        
        if enable_all and all_positions_pitch:
            vor, space_control = self.space_analyzer.calculate_voronoi(all_positions_pitch)
            overloads = self.space_analyzer.detect_overloads(
                team_0_positions_pitch,
                team_1_positions_pitch
            )
        
        # 8. Advanced metrics
        player_roles = {}
        
        if enable_all:
            for player in tracked_players:
                track_id = player['track_id']
                pos_img = bbox_bottom_center(player['bbox'])
                pos_pitch = self.homography.image_to_pitch(pos_img)
                
                if pos_pitch:
                    # Update trajectory
                    self.metrics.update_player_trajectory(track_id, pos_pitch, frame_num)
                    
                    # Assign role (every 10 seconds)
                    if frame_num % 300 == 0:
                        avg_pos = self.metrics.get_player_average_position(track_id, recent_frames=300)
                        if avg_pos:
                            team_id = self.team_classifier.get_player_team(track_id)
                            attacking_dir = 1 if team_id == 0 else -1
                            role = self.metrics.assign_player_role(track_id, avg_pos, attacking_direction=attacking_dir)
                            player_roles[track_id] = role
        
        # 9. Visualization
        vis_frame = frame.copy()
        
        # Render players
        vis_frame = self.renderer.render_players(
            vis_frame,
            tracked_players,
            self.team_classifier,
            player_roles
        )
        
        # Render ball
        if ball_detection:
            vis_frame = self.renderer.render_ball(
                vis_frame,
                ball_detection['bbox'],
                ball_trajectory_img
            )
        
        # Render pass arrow if recent
        if pass_event and frame_num - pass_event['frame'] < 30:
            start_img = self.homography.pitch_to_image(pass_event['start_pos'])
            end_img = self.homography.pitch_to_image(pass_event['end_pos'])
            
            if start_img and end_img:
                team_id = self.team_classifier.get_player_team(pass_event['from'])
                color = self.renderer.team_colors.get(team_id, (255, 255, 255))
                
                vis_frame = self.renderer.render_pass_arrow(
                    vis_frame,
                    (int(start_img[0]), int(start_img[1])),
                    (int(end_img[0]), int(end_img[1])),
                    color,
                    pass_event['success']
                )
        
        # Render overloads
        if overloads and self.homography.is_calibrated():
            vis_frame = self.renderer.render_overload_markers(
                vis_frame,
                overloads,
                self.homography
            )
        
        # Render tactical map
        if self.homography.is_calibrated():
            vis_frame = self.tactical_map.render(
                vis_frame,
                team_0_positions_pitch,
                team_1_positions_pitch,
                ball_position_pitch,
                self.renderer.team_colors[0],
                self.renderer.team_colors[1],
                self.renderer.ball_color
            )
        
        # Render stats panel
        stats = {
            'Frame': frame_num,
            'Players': len(tracked_players),
            'Team 0': len(team_0_players),
            'Team 1': len(team_1_players)
        }
        
        if formation_team_0:
            stats['Form. T0'] = formation_team_0
        if formation_team_1:
            stats['Form. T1'] = formation_team_1
        if space_control:
            stats['Space T0'] = f"{space_control[0]:.1f}%"
            stats['Space T1'] = f"{space_control[1]:.1f}%"
        
        vis_frame = self.renderer.render_stats_panel(vis_frame, stats, 'top_left')
        
        # Compile frame data
        frame_data = {
            'frame': frame_num,
            'players': len(tracked_players),
            'team_0_count': len(team_0_players),
            'team_1_count': len(team_1_players),
            'formation_team_0': formation_team_0,
            'formation_team_1': formation_team_1,
            'space_control': space_control,
            'overloads': len(overloads) if overloads else 0
        }
        
        return vis_frame, frame_data
    
    def _compile_results(self) -> Dict:
        """Compile final analysis results."""
        results = {
            'video_info': {
                'path': self.video_path,
                'fps': self.fps,
                'total_frames': self.total_frames,
                'resolution': (self.frame_width, self.frame_height)
            },
            'summary': {
                'total_passes': len(self.all_events),
                'frames_analyzed': len(self.frame_data)
            },
            'events': self.all_events,
            'frame_data': self.frame_data
        }
        
        return results
    
    def export_json(self, output_path: str = "analysis_data.json"):
        """Export analysis data to JSON."""
        results = self._compile_results()
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Data exported to {output_path}")
    
    def export_csv(self, output_path: str = "analysis_data.csv"):
        """Export frame-by-frame data to CSV."""
        import pandas as pd
        
        df = pd.DataFrame(self.frame_data)
        df.to_csv(output_path, index=False)
        
        logger.info(f"Data exported to {output_path}")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Football Tactical Analysis')
    parser.add_argument('--input', required=True, help='Input video path')
    parser.add_argument('--output', default='output_analysis.mp4', help='Output video path')
    parser.add_argument('--config', default='config.yaml', help='Config file path')
    parser.add_argument('--calibrate', action='store_true', help='Run homography calibration')
    parser.add_argument('--start-frame', type=int, default=0, help='Start frame')
    parser.add_argument('--end-frame', type=int, default=None, help='End frame')
    parser.add_argument('--export-json', default='analysis_data.json', help='JSON export path')
    parser.add_argument('--export-csv', default='analysis_data.csv', help='CSV export path')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = TacticalAnalysisPipeline(args.input, args.config)
    
    # Calibrate if requested
    if args.calibrate:
        pipeline.calibrate_homography()
    
    # Process video
    results = pipeline.process(
        output_path=args.output,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        enable_all=True
    )
    
    # Export data
    pipeline.export_json(args.export_json)
    pipeline.export_csv(args.export_csv)
    
    print("\n=== Analysis Complete ===")
    print(f"Output video: {args.output}")
    print(f"JSON data: {args.export_json}")
    print(f"CSV data: {args.export_csv}")
    print(f"Total passes detected: {results['summary']['total_passes']}")


if __name__ == "__main__":
    main()
