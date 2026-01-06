"""Advanced tactical metrics: pressure, line-breaking, player roles."""

import numpy as np
from typing import List, Dict, Tuple, Optional
from utils.utils import pitch_distance, calculate_speed
import logging

logger = logging.getLogger(__name__)


class AdvancedMetrics:
    """Calculate advanced tactical metrics."""
    
    def __init__(self, config: Dict):
        """Initialize advanced metrics calculator."""
        self.config = config['advanced_metrics']
        self.pressure_radius = self.config['pressure_radius']
        self.sprint_threshold = self.config['sprint_speed_threshold']
        self.line_breaking_threshold = self.config['line_breaking_threshold']
        
        self.player_trajectories = {}  # player_id -> [(x, y, frame), ...]
        
        logger.info("Advanced metrics initialized")
    
    def calculate_pressure_index(
        self,
        player_position: Tuple[float, float],
        opponent_positions: List[Tuple[float, float]]
    ) -> float:
        """
        Calculate pressure index for a player.
        Formula: sum(1 / distance) for all opponents within radius
        
        Args:
            player_position: (x, y) position
            opponent_positions: List of opponent positions
        
        Returns:
            Pressure index (higher = more pressure)
        """
        pressure = 0.0
        
        for opp_pos in opponent_positions:
            dist = pitch_distance(player_position, opp_pos)
            
            if dist < self.pressure_radius:
                # Avoid division by zero
                pressure += 1.0 / (dist + 0.5)
        
        return pressure
    
    def calculate_team_pressing_intensity(
        self,
        defending_team_positions: List[Tuple[float, float]],
        attacking_team_positions: List[Tuple[float, float]]
    ) -> float:
        """Calculate overall team pressing intensity."""
        if not attacking_team_positions:
            return 0.0
        
        total_pressure = 0.0
        
        for att_pos in attacking_team_positions:
            pressure = self.calculate_pressure_index(att_pos, defending_team_positions)
            total_pressure += pressure
        
        avg_pressure = total_pressure / len(attacking_team_positions)
        
        return avg_pressure
    
    def detect_line_breaking_pass(
        self,
        pass_start: Tuple[float, float],
        pass_end: Tuple[float, float],
        defensive_line_y: float,
        attacking_direction: int = 1
    ) -> bool:
        """
        Detect if pass breaks defensive line.
        
        Args:
            pass_start, pass_end: Pass start and end positions
            defensive_line_y: Y-coordinate of defensive line
            attacking_direction: 1 for right, -1 for left
        
        Returns:
            True if pass breaks line
        """
        # Check if pass moves forward significantly
        forward_progress = (pass_end[0] - pass_start[0]) * attacking_direction
        
        if forward_progress < self.line_breaking_threshold:
            return False
        
        # Check if pass starts before line and ends after
        if attacking_direction > 0:
            return pass_start[0] < defensive_line_y and pass_end[0] > defensive_line_y
        else:
            return pass_start[0] > defensive_line_y and pass_end[0] < defensive_line_y
    
    def assign_player_role(
        self,
        player_id: int,
        avg_position: Tuple[float, float],
        pitch_length: float = 105.0,
        attacking_direction: int = 1
    ) -> str:
        """
        Assign player role based on average position.
        
        Returns:
            Role string: 'GK', 'DF', 'MF', 'FW'
        """
        x_pos = avg_position[0]
        
        # Adjust for attacking direction
        if attacking_direction < 0:
            x_pos = pitch_length - x_pos
        
        role_config = self.config.get('player_roles', {})
        zones = role_config.get('position_zones', {
            'goalkeeper': [0, 10],
            'defender': [10, 35],
            'midfielder': [35, 70],
            'attacker': [70, 105]
        })
        
        if x_pos < zones['goalkeeper'][1]:
            return 'GK'
        elif x_pos < zones['defender'][1]:
            return 'DF'
        elif x_pos < zones['midfielder'][1]:
            return 'MF'
        else:
            return 'FW'
    
    def update_player_trajectory(
        self,
        player_id: int,
        position: Tuple[float, float],
        frame: int
    ):
        """Update player trajectory history."""
        if player_id not in self.player_trajectories:
            self.player_trajectories[player_id] = []
        
        self.player_trajectories[player_id].append((*position, frame))
        
        # Keep last 300 frames (~10 seconds at 30fps)
        if len(self.player_trajectories[player_id]) > 300:
            self.player_trajectories[player_id].pop(0)
    
    def calculate_distance_covered(
        self,
        player_id: int,
        recent_frames: Optional[int] = None
    ) -> float:
        """
        Calculate distance covered by player.
        
        Args:
            player_id: Player ID
            recent_frames: Calculate for recent N frames (None = all)
        
        Returns:
            Distance in meters
        """
        if player_id not in self.player_trajectories:
            return 0.0
        
        trajectory = self.player_trajectories[player_id]
        
        if recent_frames:
            trajectory = trajectory[-recent_frames:]
        
        if len(trajectory) < 2:
            return 0.0
        
        total_distance = 0.0
        
        for i in range(1, len(trajectory)):
            pos1 = (trajectory[i-1][0], trajectory[i-1][1])
            pos2 = (trajectory[i][0], trajectory[i][1])
            total_distance += pitch_distance(pos1, pos2)
        
        return total_distance
    
    def detect_sprint(
        self,
        player_id: int,
        fps: float = 30.0
    ) -> bool:
        """Detect if player is sprinting."""
        if player_id not in self.player_trajectories:
            return False
        
        trajectory = self.player_trajectories[player_id]
        
        if len(trajectory) < 5:
            return False
        
        # Check last few positions
        recent = trajectory[-5:]
        
        speeds = []
        for i in range(1, len(recent)):
            pos1 = (recent[i-1][0], recent[i-1][1])
            pos2 = (recent[i][0], recent[i][1])
            frame_diff = recent[i][2] - recent[i-1][2]
            
            time_delta = frame_diff / fps
            if time_delta > 0:
                speed = calculate_speed(pos1, pos2, time_delta)
                speeds.append(speed)
        
        if speeds:
            avg_speed = np.mean(speeds)
            return avg_speed > self.sprint_threshold
        
        return False
    
    def calculate_ppda(
        self,
        defending_passes: int,
        defensive_actions: int
    ) -> float:
        """
        Calculate PPDA (Passes Per Defensive Action).
        Lower PPDA = more intense pressing
        
        Args:
            defending_passes: Number of passes while defending
            defensive_actions: Number of defensive actions (tackles, interceptions)
        
        Returns:
            PPDA value
        """
        if defensive_actions == 0:
            return float('inf')
        
        return defending_passes / defensive_actions
    
    def get_player_average_position(
        self,
        player_id: int,
        recent_frames: Optional[int] = None
    ) -> Optional[Tuple[float, float]]:
        """Get average position for player."""
        if player_id not in self.player_trajectories:
            return None
        
        trajectory = self.player_trajectories[player_id]
        
        if recent_frames:
            trajectory = trajectory[-recent_frames:]
        
        if not trajectory:
            return None
        
        avg_x = np.mean([p[0] for p in trajectory])
        avg_y = np.mean([p[1] for p in trajectory])
        
        return (avg_x, avg_y)
