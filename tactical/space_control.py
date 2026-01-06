"""Space control analysis using Voronoi diagrams."""

import numpy as np
from typing import List, Dict, Tuple, Optional
from scipy.spatial import Voronoi, voronoi_plot_2d
from utils.utils import point_in_polygon
import logging

logger = logging.getLogger(__name__)


class SpaceControlAnalyzer:
    """Analyze space control using Voronoi diagrams."""
    
    def __init__(self, config: Dict):
        """Initialize space control analyzer."""
        self.config = config['space_control']
        self.homography_config = config['homography']
        self.pitch_length = self.homography_config['pitch_length']
        self.pitch_width = self.homography_config['pitch_width']
        self.margin = self.config['pitch_margin']
        self.n_zones = self.config['zone_divisions']
        
        logger.info("Space control analyzer initialized")
    
    def calculate_voronoi(
        self,
        all_players_positions: List[Tuple[float, float, int]]  # (x, y, team_id)
    ) -> Tuple[Voronoi, Dict[int, float]]:
        """
        Calculate Voronoi diagram for all players.
        
        Args:
            all_players_positions: List of (x, y, team_id) tuples
        
        Returns:
            (voronoi_object, team_control_areas)
        """
        if len(all_players_positions) < 4:
            return None, {0: 0.0, 1: 0.0}
        
        points = np.array([(p[0], p[1]) for p in all_players_positions])
        team_ids = [p[2] for p in all_players_positions]
        
        # Add boundary points to limit Voronoi regions
        boundary_points = self._create_boundary_points()
        extended_points = np.vstack([points, boundary_points])
        
        # Calculate Voronoi
        try:
            vor = Voronoi(extended_points)
        except Exception as e:
            logger.error(f"Voronoi calculation failed: {e}")
            return None, {0: 0.0, 1: 0.0}
        
        # Calculate area controlled by each team
        team_areas = self._calculate_team_areas(vor, team_ids, len(points))
        
        return vor, team_areas
    
    def _create_boundary_points(self) -> np.ndarray:
        """Create boundary points around pitch."""
        margin = self.margin
        
        # Points around pitch perimeter
        boundary = []
        
        # Top side
        for x in np.linspace(-margin, self.pitch_length + margin, 10):
            boundary.append([x, -margin])
        
        # Bottom side
        for x in np.linspace(-margin, self.pitch_length + margin, 10):
            boundary.append([x, self.pitch_width + margin])
        
        # Left side
        for y in np.linspace(-margin, self.pitch_width + margin, 10):
            boundary.append([-margin, y])
        
        # Right side
        for y in np.linspace(-margin, self.pitch_width + margin, 10):
            boundary.append([self.pitch_length + margin, y])
        
        return np.array(boundary)
    
    def _calculate_team_areas(
        self,
        vor: Voronoi,
        team_ids: List[int],
        n_real_points: int
    ) -> Dict[int, float]:
        """Calculate area controlled by each team."""
        team_areas = {0: 0.0, 1: 0.0}
        total_area = self.pitch_length * self.pitch_width
        
        for i in range(n_real_points):
            region_index = vor.point_region[i]
            region = vor.regions[region_index]
            
            if -1 in region or len(region) == 0:
                continue
            
            # Get vertices of Voronoi region
            vertices = vor.vertices[region]
            
            # Clip to pitch boundaries and calculate area
            clipped_area = self._calculate_clipped_polygon_area(vertices)
            
            team_id = team_ids[i]
            team_areas[team_id] += clipped_area
        
        # Normalize to percentages
        total_controlled = team_areas[0] + team_areas[1]
        if total_controlled > 0:
            team_areas[0] = (team_areas[0] / total_controlled) * 100
            team_areas[1] = (team_areas[1] / total_controlled) * 100
        
        return team_areas
    
    def _calculate_clipped_polygon_area(self, vertices: np.ndarray) -> float:
        """Calculate area of polygon clipped to pitch boundaries."""
        # Simple approach: clip vertices to pitch bounds
        clipped = vertices.copy()
        clipped[:, 0] = np.clip(clipped[:, 0], 0, self.pitch_length)
        clipped[:, 1] = np.clip(clipped[:, 1], 0, self.pitch_width)
        
        # Shoelace formula for polygon area
        if len(clipped) < 3:
            return 0.0
        
        x = clipped[:, 0]
        y = clipped[:, 1]
        
        area = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        
        return area
    
    def detect_overloads(
        self,
        team_0_positions: List[Tuple[float, float]],
        team_1_positions: List[Tuple[float, float]]
    ) -> List[Dict]:
        """
        Detect zones where one team has numerical advantage.
        
        Returns:
            List of overload events
        """
        zones_x = np.linspace(0, self.pitch_length, self.n_zones + 1)
        zones_y = np.linspace(0, self.pitch_width, self.n_zones + 1)
        
        overloads = []
        
        for i in range(self.n_zones):
            for j in range(self.n_zones):
                x_min, x_max = zones_x[i], zones_x[i + 1]
                y_min, y_max = zones_y[j], zones_y[j + 1]
                
                # Count players in zone
                team_0_count = sum(
                    1 for pos in team_0_positions
                    if x_min <= pos[0] < x_max and y_min <= pos[1] < y_max
                )
                
                team_1_count = sum(
                    1 for pos in team_1_positions
                    if x_min <= pos[0] < x_max and y_min <= pos[1] < y_max
                )
                
                # Check for overload (2+ player advantage)
                if team_0_count - team_1_count >= 2:
                    overloads.append({
                        'zone': (i, j),
                        'zone_center': ((x_min + x_max) / 2, (y_min + y_max) / 2),
                        'team': 0,
                        'advantage': team_0_count - team_1_count,
                        'players': (team_0_count, team_1_count)
                    })
                elif team_1_count - team_0_count >= 2:
                    overloads.append({
                        'zone': (i, j),
                        'zone_center': ((x_min + x_max) / 2, (y_min + y_max) / 2),
                        'team': 1,
                        'advantage': team_1_count - team_0_count,
                        'players': (team_0_count, team_1_count)
                    })
        
        return overloads
    
    def get_pressure_zones(
        self,
        defending_team_positions: List[Tuple[float, float]],
        ball_position: Tuple[float, float],
        radius: float = 10.0
    ) -> List[Tuple[float, float]]:
        """Identify pressure zones (defenders close to ball)."""
        from utils.utils import pitch_distance
        
        pressure_players = []
        
        for pos in defending_team_positions:
            if pitch_distance(pos, ball_position) < radius:
                pressure_players.append(pos)
        
        return pressure_players
