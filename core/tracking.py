"""Multi-object tracking using DeepSORT."""

import numpy as np
from typing import List, Dict, Tuple, Optional
from deep_sort_realtime.deepsort_tracker import DeepSort
import logging

logger = logging.getLogger(__name__)


class MultiObjectTracker:
    """
    Multi-object tracker using DeepSORT for stable ID tracking.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize tracker.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config['tracking']
        
        # Initialize DeepSORT
        self.tracker = DeepSort(
            max_age=self.config['max_age'],
            n_init=self.config['n_init'],
            nms_max_overlap=self.config['iou_threshold'],
            max_cosine_distance=self.config['max_dist'],
            nn_budget=100,
            override_track_class=None,
            embedder="mobilenet",
            half=True,
            bgr=True,
            embedder_gpu=False,
            embedder_model_name=None,
            embedder_wts=None,
            polygon=False,
            today=None
        )
        
        self.active_tracks = {}  # track_id -> track info
        self.next_global_id = 1
        
        logger.info("DeepSORT tracker initialized")
    
    def update(
        self,
        detections: List[Dict],
        frame: np.ndarray
    ) -> List[Dict]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of detection dicts with 'bbox' and 'confidence'
            frame: Current frame
        
        Returns:
            List of tracks with stable IDs:
            [{'track_id': int, 'bbox': tuple, 'confidence': float}, ...]
        """
        # Format detections for DeepSORT
        # DeepSORT expects: ([left, top, width, height], confidence, class)
        deepsort_detections = []
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            left = x1
            top = y1
            width = x2 - x1
            height = y2 - y1
            
            deepsort_detections.append((
                [left, top, width, height],
                det['confidence'],
                'player'  # class name
            ))
        
        # Update tracker
        tracks = self.tracker.update_tracks(
            deepsort_detections,
            frame=frame
        )
        
        # Format output
        output_tracks = []
        
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            ltrb = track.to_ltrb()
            
            bbox = (
                int(ltrb[0]),  # x1
                int(ltrb[1]),  # y1
                int(ltrb[2]),  # x2
                int(ltrb[3])   # y2
            )
            
            confidence = track.get_det_conf()
            if confidence is None:
                confidence = 0.5
            
            output_tracks.append({
                'track_id': track_id,
                'bbox': bbox,
                'confidence': float(confidence)
            })
        
        logger.debug(f"Active tracks: {len(output_tracks)}")
        
        return output_tracks
    
    def update_players_and_ball(
        self,
        detections: Dict[str, List[Dict]],
        frame: np.ndarray
    ) -> Dict[str, List[Dict]]:
        """
        Update tracking for players and ball separately.
        
        Args:
            detections: Dict with 'players', 'referees', 'ball' keys
            frame: Current frame
        
        Returns:
            Dictionary with tracked objects
        """
        tracked = {
            'players': [],
            'ball': []
        }
        
        # Track players
        if len(detections.get('players', [])) > 0:
            tracked['players'] = self.update(detections['players'], frame)
        
        # For ball, we use simple tracking (usually single detection)
        if len(detections.get('ball', [])) > 0:
            # Take the highest confidence ball detection
            ball_dets = sorted(
                detections['ball'],
                key=lambda x: x['confidence'],
                reverse=True
            )
            tracked['ball'] = [ball_dets[0]]  # No track_id for ball yet
        
        return tracked
    
    def get_track_history(self, track_id: int, max_length: int = 30) -> List[Tuple[int, int]]:
        """
        Get position history for a track.
        
        Args:
            track_id: Track ID
            max_length: Maximum history length
        
        Returns:
            List of (x, y) positions
        """
        if track_id not in self.active_tracks:
            return []
        
        history = self.active_tracks[track_id].get('history', [])
        return history[-max_length:]
    
    def reset(self):
        """Reset tracker state."""
        self.tracker = DeepSort(
            max_age=self.config['max_age'],
            n_init=self.config['n_init'],
            nms_max_overlap=self.config['iou_threshold'],
            max_cosine_distance=self.config['max_dist'],
            nn_budget=100,
            override_track_class=None,
            embedder="mobilenet",
            half=True,
            bgr=True,
            embedder_gpu=False,
            embedder_model_name=None,
            embedder_wts=None,
            polygon=False,
            today=None
        )
        self.active_tracks = {}
        logger.info("Tracker reset")


class BallTracker:
    """
    Specialized tracker for ball with Kalman filtering.
    """
    
    def __init__(self, config: Dict):
        """Initialize ball tracker."""
        self.config = config['ball_tracking']
        self.max_lost_frames = self.config['max_lost_frames']
        self.trajectory_length = self.config['trajectory_history_length']
        
        self.trajectory = []
        self.lost_frames = 0
        self.last_position = None
        
        # Simple Kalman filter
        from filterpy.kalman import KalmanFilter
        
        self.kf = KalmanFilter(dim_x=4, dim_z=2)
        # State: [x, y, vx, vy]
        # Measurement: [x, y]
        
        # State transition matrix
        dt = 1.0 / 30.0  # Assume 30 fps
        self.kf.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        # Measurement matrix
        self.kf.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        
        # Covariance matrices
        self.kf.R *= 10  # Measurement noise
        self.kf.P *= 1000  # Initial uncertainty
        self.kf.Q *= 0.1  # Process noise
        
        logger.info("Ball tracker initialized")
    
    def update(self, detection: Optional[Dict]) -> Optional[Tuple[int, int]]:
        """
        Update ball tracker.
        
        Args:
            detection: Ball detection dict or None
        
        Returns:
            Predicted/measured ball position or None
        """
        if detection is not None:
            # Ball detected
            x1, y1, x2, y2 = detection['bbox']
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            
            position = (int(cx), int(cy))
            
            # Update Kalman filter
            if self.config['use_kalman_filter']:
                self.kf.predict()
                self.kf.update(np.array([cx, cy]))
                state = self.kf.x
                position = (int(state[0]), int(state[1]))
            
            self.last_position = position
            self.lost_frames = 0
            self.trajectory.append(position)
            
            # Keep trajectory at max length
            if len(self.trajectory) > self.trajectory_length:
                self.trajectory.pop(0)
            
            return position
        
        else:
            # Ball not detected - use prediction
            self.lost_frames += 1
            
            if self.lost_frames > self.max_lost_frames:
                # Lost track
                self.trajectory = []
                self.last_position = None
                return None
            
            # Predict using Kalman filter
            if self.config['use_kalman_filter'] and self.last_position is not None:
                self.kf.predict()
                state = self.kf.x
                predicted_position = (int(state[0]), int(state[1]))
                return predicted_position
            
            return self.last_position
    
    def get_trajectory(self) -> List[Tuple[int, int]]:
        """Get ball trajectory."""
        return self.trajectory.copy()
    
    def reset(self):
        """Reset ball tracker."""
        self.trajectory = []
        self.lost_frames = 0
        self.last_position = None
        
        # Reset Kalman filter
        self.kf.x = np.zeros(4)
        self.kf.P *= 1000
        
        logger.info("Ball tracker reset")
