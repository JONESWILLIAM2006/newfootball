"""Video overlay renderer for all visual elements."""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from utils.utils import draw_text_with_background, bbox_center
import logging

logger = logging.getLogger(__name__)


class OverlayRenderer:
    """Render all visual overlays on video frames."""
    
    def __init__(self, config: Dict):
        """Initialize overlay renderer."""
        self.config = config['visualization']
        
        self.team_colors = {
            0: tuple(self.config['team_colors']['team_0']),
            1: tuple(self.config['team_colors']['team_1'])
        }
        self.referee_color = tuple(self.config['referee_color'])
        self.ball_color = tuple(self.config['ball_color'])
        
        self.show_player_ids = self.config['show_player_ids']
        self.show_player_roles = self.config['show_player_roles']
        self.show_formation_lines = self.config['show_formation_lines']
        self.show_pass_arrows = self.config['show_pass_arrows']
        self.show_space_control = self.config['show_space_control']
        
        self.bbox_thickness = self.config['bbox_thickness']
        self.text_scale = self.config['text_scale']
        self.text_thickness = self.config['text_thickness']
        
        logger.info("Overlay renderer initialized")
    
    def render_players(
        self,
        frame: np.ndarray,
        tracked_players: List[Dict],
        team_classifier,
        player_roles: Optional[Dict[int, str]] = None
    ) -> np.ndarray:
        """
        Render player bounding boxes and IDs.
        
        Args:
            frame: Input frame
            tracked_players: List of tracked players with 'track_id' and 'bbox'
            team_classifier: TeamClassifier instance
            player_roles: Optional dict of player_id -> role
        
        Returns:
            Frame with players rendered
        """
        for player in tracked_players:
            track_id = player['track_id']
            bbox = player['bbox']
            x1, y1, x2, y2 = bbox
            
            # Get team and color
            team_id = team_classifier.get_player_team(track_id)
            if team_id is not None:
                color = self.team_colors[team_id]
            else:
                color = (128, 128, 128)  # Gray for unclassified
            
            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                self.bbox_thickness
            )
            
            # Draw player ID
            if self.show_player_ids:
                label = f"#{track_id}"
                
                # Add role if available
                if self.show_player_roles and player_roles and track_id in player_roles:
                    label += f" ({player_roles[track_id]})"
                
                draw_text_with_background(
                    frame,
                    label,
                    (x1, y1 - 5),
                    self.text_scale,
                    self.text_thickness,
                    (255, 255, 255),
                    color,
                    padding=3
                )
        
        return frame
    
    def render_ball(
        self,
        frame: np.ndarray,
        ball_bbox: Optional[Tuple[int, int, int, int]] = None,
        ball_trajectory: Optional[List[Tuple[int, int]]] = None
    ) -> np.ndarray:
        """Render ball with optional trajectory."""
        if ball_bbox is not None:
            x1, y1, x2, y2 = ball_bbox
            cx, cy = bbox_center(ball_bbox)
            
            # Draw circle around ball
            cv2.circle(
                frame,
                (int(cx), int(cy)),
                15,
                self.ball_color,
                3
            )
        
        # Draw trajectory
        if ball_trajectory and len(ball_trajectory) > 1:
            for i in range(1, len(ball_trajectory)):
                cv2.line(
                    frame,
                    ball_trajectory[i-1],
                    ball_trajectory[i],
                    self.ball_color,
                    2
                )
        
        return frame
    
    def render_formation_lines(
        self,
        frame: np.ndarray,
        formation_lines: List[List[Tuple[int, int]]],  # Image coordinates
        team_color: Tuple[int, int, int]
    ) -> np.ndarray:
        """Render formation lines connecting players."""
        if not self.show_formation_lines:
            return frame
        
        for line in formation_lines:
            if len(line) < 2:
                continue
            
            # Sort by y-coordinate (left to right across pitch)
            sorted_line = sorted(line, key=lambda p: p[1])
            
            # Draw lines between adjacent players
            for i in range(len(sorted_line) - 1):
                cv2.line(
                    frame,
                    sorted_line[i],
                    sorted_line[i + 1],
                    team_color,
                    2,
                    cv2.LINE_AA
                )
        
        return frame
    
    def render_pass_arrow(
        self,
        frame: np.ndarray,
        start_pos: Tuple[int, int],
        end_pos: Tuple[int, int],
        team_color: Tuple[int, int, int],
        success: bool = True
    ) -> np.ndarray:
        """Render pass arrow."""
        if not self.show_pass_arrows:
            return frame
        
        arrow_color = team_color if success else (0, 0, 255)
        
        cv2.arrowedLine(
            frame,
            start_pos,
            end_pos,
            arrow_color,
            3,
            tipLength=0.3
        )
        
        return frame
    
    def render_pressure_heatmap(
        self,
        frame: np.ndarray,
        pressure_map: np.ndarray,
        alpha: float = 0.4
    ) -> np.ndarray:
        """Render pressure intensity heatmap."""
        # Resize pressure map to frame size
        h, w = frame.shape[:2]
        pressure_resized = cv2.resize(pressure_map, (w, h))
        
        # Normalize to 0-255
        pressure_norm = cv2.normalize(pressure_resized, None, 0, 255, cv2.NORM_MINMAX)
        pressure_norm = pressure_norm.astype(np.uint8)
        
        # Apply colormap
        heatmap = cv2.applyColorMap(pressure_norm, cv2.COLORMAP_JET)
        
        # Blend with frame
        cv2.addWeighted(frame, 1 - alpha, heatmap, alpha, 0, frame)
        
        return frame
    
    def render_overload_markers(
        self,
        frame: np.ndarray,
        overloads: List[Dict],
        homography
    ) -> np.ndarray:
        """Render numerical advantage markers."""
        for overload in overloads:
            # Convert zone center to image coordinates
            zone_center_pitch = overload['zone_center']
            zone_center_img = homography.pitch_to_image(zone_center_pitch)
            
            if zone_center_img is None:
                continue
            
            x, y = int(zone_center_img[0]), int(zone_center_img[1])
            
            team_color = self.team_colors[overload['team']]
            advantage = overload['advantage']
            
            # Draw marker
            cv2.circle(frame, (x, y), 30, team_color, 3)
            
            # Draw advantage number
            draw_text_with_background(
                frame,
                f"+{advantage}",
                (x - 10, y + 5),
                0.8,
                2,
                (255, 255, 255),
                team_color,
                padding=5
            )
        
        return frame
    
    def render_stats_panel(
        self,
        frame: np.ndarray,
        stats: Dict,
        position: str = 'top_left'
    ) -> np.ndarray:
        """Render statistics panel."""
        h, w = frame.shape[:2]
        
        # Create semi-transparent panel
        panel_height = 150
        panel_width = 300
        
        if position == 'top_left':
            x, y = 10, 10
        elif position == 'top_right':
            x, y = w - panel_width - 10, 10
        else:
            x, y = 10, 10
        
        # Draw panel background
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (x, y),
            (x + panel_width, y + panel_height),
            (0, 0, 0),
            -1
        )
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw stats text
        y_offset = y + 25
        for key, value in stats.items():
            text = f"{key}: {value}"
            cv2.putText(
                frame,
                text,
                (x + 10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )
            y_offset += 25
        
        return frame
