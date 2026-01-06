"""Formation analysis and team shape detection."""

import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.cluster import KMeans
from utils.utils import pitch_distance
import logging

logger = logging.getLogger(__name__)


class FormationAnalyzer:
    """Analyze team formation and shape."""
    
    def __init__(self, config: Dict):
        """Initialize formation analyzer."""
        self.config = config['formation']
        self.n_lines = self.config['n_lines']
        self.known_formations = self.config['known_formations']
        
        self.team_formations = {0: None, 1: None}
        
        logger.info("Formation analyzer initialized")
    
    def analyze_formation(
        self,
        team_players_positions: List[Tuple[float, float]],
        attacking_direction: int = 1
    ) -> Tuple[str, List[List[Tuple[float, float]]]]:
        """
        Analyze team formation.
        
        Args:
            team_players_positions: List of (x, y) positions in pitch coordinates
            attacking_direction: 1 for right, -1 for left
        
        Returns:
            (formation_string, lines) e.g. ("4-3-3", [[def1, def2...], [mid1...], [att1...]])
        """
        if len(team_players_positions) < 7:  # Need reasonable number
            return ("Unknown", [])
        
        # Sort by x-coordinate (goal to goal)
        positions = sorted(team_players_positions, key=lambda p: p[0] * attacking_direction)
        
        # Remove goalkeeper (first player usually)
        if len(positions) > 7:
            field_players = positions[1:]
        else:
            field_players = positions
        
        # Cluster into lines
        x_coords = np.array([p[0] for p in field_players]).reshape(-1, 1)
        
        n_lines = min(self.n_lines, len(field_players))
        kmeans = KMeans(n_clusters=n_lines, random_state=42)
        line_labels = kmeans.fit_predict(x_coords)
        
        # Group players by line
        lines = [[] for _ in range(n_lines)]
        for pos, label in zip(field_players, line_labels):
            lines[label].append(pos)
        
        # Sort lines by average x (defensive to attacking)
        lines = sorted(lines, key=lambda line: np.mean([p[0] for p in line]) * attacking_direction)
        
        # Count players in each line
        line_counts = [len(line) for line in lines]
        
        # Format formation string
        formation_str = "-".join(map(str, line_counts))
        
        # Try to match known formations
        if formation_str not in self.known_formations:
            # Find closest known formation
            closest = self._find_closest_formation(line_counts)
            if closest:
                formation_str = closest
        
        return (formation_str, lines)
    
    def _find_closest_formation(self, line_counts: List[int]) -> Optional[str]:
        """Find closest known formation."""
        min_diff = float('inf')
        closest = None
        
        for formation in self.known_formations:
            known_counts = [int(x) for x in formation.split('-')]
            
            if len(known_counts) != len(line_counts):
                continue
            
            diff = sum(abs(a - b) for a, b in zip(line_counts, known_counts))
            
            if diff < min_diff:
                min_diff = diff
                closest = formation
        
        return closest if min_diff <= 2 else None
    
    def get_defensive_line(
        self,
        team_players_positions: List[Tuple[float, float]],
        attacking_direction: int = 1
    ) -> List[Tuple[float, float]]:
        """Get defensive line players."""
        formation_str, lines = self.analyze_formation(team_players_positions, attacking_direction)
        
        if lines:
            return lines[0]  # First line is defensive
        return []
    
    def get_attacking_line(
        self,
        team_players_positions: List[Tuple[float, float]],
        attacking_direction: int = 1
    ) -> List[Tuple[float, float]]:
        """Get attacking line players."""
        formation_str, lines = self.analyze_formation(team_players_positions, attacking_direction)
        
        if lines:
            return lines[-1]  # Last line is attacking
        return []
    
    def calculate_team_width(
        self,
        team_players_positions: List[Tuple[float, float]]
    ) -> float:
        """Calculate team width (spread across pitch)."""
        if not team_players_positions:
            return 0.0
        
        y_coords = [p[1] for p in team_players_positions]
        return max(y_coords) - min(y_coords)
    
    def calculate_team_compactness(
        self,
        team_players_positions: List[Tuple[float, float]]
    ) -> float:
        """Calculate team compactness (average distance between players)."""
        if len(team_players_positions) < 2:
            return 0.0
        
        total_dist = 0
        count = 0
        
        for i in range(len(team_players_positions)):
            for j in range(i + 1, len(team_players_positions)):
                dist = pitch_distance(team_players_positions[i], team_players_positions[j])
                total_dist += dist
                count += 1
        
        return total_dist / count if count > 0 else 0.0
