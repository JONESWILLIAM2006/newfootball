"""Tactical map overlay (mini pitch view)."""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from visualization.pitch_template import create_pitch_template, pitch_to_template_coords
import logging

logger = logging.getLogger(__name__)


class TacticalMap:
    """Mini tactical map overlay showing player positions."""
    
    def __init__(self, config: Dict):
        """Initialize tactical map."""
        self.config = config['visualization']['tactical_map']
        self.homography_config = config['homography']
        
        self.enabled = self.config['enabled']
        self.width = self.config['width']
        self.height = self.config['height']
        self.opacity = self.config['opacity']
        self.position = self.config['position']
        self.margin = self.config['margin']
        
        self.pitch_length = self.homography_config['pitch_length']
        self.pitch_width = self.homography_config['pitch_width']
        
        # Create pitch template
        self.pitch_template = create_pitch_template(self.width, self.height)
        
        logger.info("Tactical map initialized")
    
    def render(
        self,
        frame: np.ndarray,
        team_0_positions: List[Tuple[float, float]],
        team_1_positions: List[Tuple[float, float]],
        ball_position: Optional[Tuple[float, float]] = None,
        team_0_color: Tuple[int, int, int] = (255, 0, 0),
        team_1_color: Tuple[int, int, int] = (0, 0, 255),
        ball_color: Tuple[int, int, int] = (0, 255, 255)
    ) -> np.ndarray:
        """
        Render tactical map on frame.
        
        Args:
            frame: Input frame
            team_0_positions: List of (x, y) positions in pitch coordinates
            team_1_positions: List of (x, y) positions in pitch coordinates
            ball_position: Ball position in pitch coordinates
            team_0_color, team_1_color: Team colors (BGR)
            ball_color: Ball color (BGR)
        
        Returns:
            Frame with tactical map overlay
        """
        if not self.enabled:
            return frame
        
        # Create fresh pitch map
        pitch_map = self.pitch_template.copy()
        
        # Draw players
        self._draw_players(pitch_map, team_0_positions, team_0_color, 'T0')
        self._draw_players(pitch_map, team_1_positions, team_1_color, 'T1')
        
        # Draw ball
        if ball_position is not None:
            self._draw_ball(pitch_map, ball_position, ball_color)
        
        # Overlay on frame
        frame_with_map = self._overlay_map(frame, pitch_map)
        
        return frame_with_map
    
    def _draw_players(
        self,
        pitch_map: np.ndarray,
        positions: List[Tuple[float, float]],
        color: Tuple[int, int, int],
        team_label: str
    ):
        """Draw players on pitch map."""
        for i, pos in enumerate(positions):
            # Convert to template coordinates
            x, y = pitch_to_template_coords(
                pos[0], pos[1],
                self.pitch_length,
                self.pitch_width,
                self.width,
                self.height
            )
            
            # Draw player circle
            cv2.circle(pitch_map, (x, y), 6, color, -1)
            cv2.circle(pitch_map, (x, y), 6, (255, 255, 255), 1)
            
            # Optional: Draw player number/ID
            # cv2.putText(
            #     pitch_map,
            #     str(i + 1),
            #     (x - 3, y + 3),
            #     cv2.FONT_HERSHEY_SIMPLEX,
            #     0.3,
            #     (255, 255, 255),
            #     1
            # )
    
    def _draw_ball(
        self,
        pitch_map: np.ndarray,
        position: Tuple[float, float],
        color: Tuple[int, int, int]
    ):
        """Draw ball on pitch map."""
        x, y = pitch_to_template_coords(
            position[0], position[1],
            self.pitch_length,
            self.pitch_width,
            self.width,
            self.height
        )
        
        cv2.circle(pitch_map, (x, y), 5, color, -1)
        cv2.circle(pitch_map, (x, y), 5, (0, 0, 0), 1)
    
    def _overlay_map(
        self,
        frame: np.ndarray,
        pitch_map: np.ndarray
    ) -> np.ndarray:
        """Overlay pitch map on frame."""
        h, w = frame.shape[:2]
        map_h, map_w = pitch_map.shape[:2]
        
        # Calculate position
        if self.position == 'bottom_right':
            x = w - map_w - self.margin
            y = h - map_h - self.margin
        elif self.position == 'bottom_left':
            x = self.margin
            y = h - map_h - self.margin
        elif self.position == 'top_right':
            x = w - map_w - self.margin
            y = self.margin
        else:  # top_left
            x = self.margin
            y = self.margin
        
        # Ensure within bounds
        x = max(0, min(x, w - map_w))
        y = max(0, min(y, h - map_h))
        
        # Create overlay
        overlay = frame.copy()
        overlay[y:y+map_h, x:x+map_w] = pitch_map
        
        # Blend
        cv2.addWeighted(
            overlay, self.opacity,
            frame, 1 - self.opacity,
            0,
            frame
        )
        
        return frame
