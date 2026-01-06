"""Team classification based on jersey colors."""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.cluster import KMeans
from utils.utils import crop_bbox
import logging

logger = logging.getLogger(__name__)


class TeamClassifier:
    """
    Classify players into teams based on jersey color clustering.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize team classifier.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config['team_classification']
        self.n_clusters = self.config['n_clusters']
        self.color_space = self.config['color_space']
        self.referee_filter = self.config['referee_filter']
        self.min_samples = self.config['min_samples_for_classification']
        
        self.team_colors = None  # Will store representative colors
        self.player_team_mapping = {}  # track_id -> team_id
        self.color_samples = {'team_0': [], 'team_1': []}
        
        logger.info("Team classifier initialized")
    
    def extract_jersey_color(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """
        Extract dominant jersey color from player bounding box.
        
        Args:
            frame: Input frame (BGR)
            bbox: Player bounding box (x1, y1, x2, y2)
        
        Returns:
            Dominant color in specified color space
        """
        # Crop player region
        player_crop = crop_bbox(frame, bbox)
        
        if player_crop.size == 0:
            return np.array([0, 0, 0])
        
        # Focus on upper body (jersey region) - top 60% of bbox
        h, w = player_crop.shape[:2]
        jersey_region = player_crop[:int(h * 0.6), :]
        
        if jersey_region.size == 0:
            jersey_region = player_crop
        
        # Convert to chosen color space
        if self.color_space == 'hsv':
            converted = cv2.cvtColor(jersey_region, cv2.COLOR_BGR2HSV)
        elif self.color_space == 'lab':
            converted = cv2.cvtColor(jersey_region, cv2.COLOR_BGR2LAB)
        else:  # rgb
            converted = cv2.cvtColor(jersey_region, cv2.COLOR_BGR2RGB)
        
        # Reshape and compute mean color
        pixels = converted.reshape(-1, 3)
        
        # Filter out very dark and very bright pixels (shadows/highlights)
        if self.color_space == 'hsv':
            mask = (pixels[:, 2] > 30) & (pixels[:, 2] < 220)  # V channel
        else:
            brightness = np.mean(pixels, axis=1)
            mask = (brightness > 30) & (brightness < 220)
        
        if np.sum(mask) > 0:
            filtered_pixels = pixels[mask]
            mean_color = np.mean(filtered_pixels, axis=0)
        else:
            mean_color = np.mean(pixels, axis=0)
        
        return mean_color
    
    def classify_teams(
        self,
        frame: np.ndarray,
        tracked_players: List[Dict]
    ) -> Dict[int, int]:
        """
        Classify players into teams using K-means clustering.
        
        Args:
            frame: Input frame
            tracked_players: List of tracked player dicts with 'track_id' and 'bbox'
        
        Returns:
            Dictionary mapping track_id -> team_id (0 or 1)
        """
        if len(tracked_players) < self.min_samples:
            logger.debug("Not enough players for team classification")
            return self.player_team_mapping
        
        # Extract colors for all players
        colors = []
        track_ids = []
        
        for player in tracked_players:
            color = self.extract_jersey_color(frame, player['bbox'])
            colors.append(color)
            track_ids.append(player['track_id'])
        
        colors = np.array(colors)
        
        # Perform K-means clustering
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(colors)
        
        # Update team colors
        self.team_colors = kmeans.cluster_centers_
        
        # Assign teams to track IDs
        for track_id, team_label in zip(track_ids, labels):
            self.player_team_mapping[track_id] = int(team_label)
        
        # Log team distribution
        team_0_count = np.sum(labels == 0)
        team_1_count = np.sum(labels == 1)
        logger.debug(f"Team distribution - Team 0: {team_0_count}, Team 1: {team_1_count}")
        
        return self.player_team_mapping
    
    def get_player_team(self, track_id: int) -> Optional[int]:
        """
        Get team assignment for a player.
        
        Args:
            track_id: Player track ID
        
        Returns:
            Team ID (0 or 1) or None if not classified
        """
        return self.player_team_mapping.get(track_id)
    
    def get_team_players(
        self,
        tracked_players: List[Dict],
        team_id: int
    ) -> List[Dict]:
        """
        Get all players belonging to a specific team.
        
        Args:
            tracked_players: List of tracked players
            team_id: Team ID (0 or 1)
        
        Returns:
            List of players in the team
        """
        team_players = []
        
        for player in tracked_players:
            player_team = self.get_player_team(player['track_id'])
            if player_team == team_id:
                team_players.append(player)
        
        return team_players
    
    def filter_referees(
        self,
        frame: np.ndarray,
        tracked_players: List[Dict]
    ) -> List[Dict]:
        """
        Filter out referees based on color (usually black).
        
        Args:
            frame: Input frame
            tracked_players: List of tracked players
        
        Returns:
            Filtered list without referees
        """
        if not self.referee_filter:
            return tracked_players
        
        filtered = []
        
        for player in tracked_players:
            color = self.extract_jersey_color(frame, player['bbox'])
            
            # Check if color is close to black (referee)
            if self.color_space == 'hsv':
                # Low V value indicates dark color
                if color[2] > 40:  # Not too dark
                    filtered.append(player)
            else:
                # Check brightness in RGB/LAB
                brightness = np.mean(color)
                if brightness > 40:
                    filtered.append(player)
        
        return filtered
    
    def assign_team_by_color_distance(
        self,
        color: np.ndarray
    ) -> int:
        """
        Assign team based on color distance to team colors.
        
        Args:
            color: Player jersey color
        
        Returns:
            Team ID (0 or 1)
        """
        if self.team_colors is None:
            return 0
        
        # Calculate distance to each team color
        distances = [
            np.linalg.norm(color - self.team_colors[0]),
            np.linalg.norm(color - self.team_colors[1])
        ]
        
        return np.argmin(distances)
    
    def update_player_team(
        self,
        frame: np.ndarray,
        tracked_players: List[Dict],
        smooth_updates: bool = True
    ):
        """
        Update team assignments for all players.
        
        Args:
            frame: Input frame
            tracked_players: List of tracked players
            smooth_updates: Use smoothing to avoid flickering
        """
        # First time - run full clustering
        if self.team_colors is None:
            self.classify_teams(frame, tracked_players)
            return
        
        # For existing players, use color distance
        if smooth_updates:
            for player in tracked_players:
                track_id = player['track_id']
                
                # New player - assign based on color
                if track_id not in self.player_team_mapping:
                    color = self.extract_jersey_color(frame, player['bbox'])
                    team_id = self.assign_team_by_color_distance(color)
                    self.player_team_mapping[track_id] = team_id
        else:
            # Re-cluster all players
            self.classify_teams(frame, tracked_players)
    
    def get_team_color_bgr(self, team_id: int) -> Tuple[int, int, int]:
        """
        Get team color in BGR format for visualization.
        
        Args:
            team_id: Team ID (0 or 1)
        
        Returns:
            Color in BGR format
        """
        if self.team_colors is None:
            # Default colors
            return (255, 0, 0) if team_id == 0 else (0, 0, 255)
        
        color = self.team_colors[team_id]
        
        # Convert from color space to BGR
        if self.color_space == 'hsv':
            color_img = color.reshape(1, 1, 3).astype(np.uint8)
            bgr = cv2.cvtColor(color_img, cv2.COLOR_HSV2BGR)
            return tuple(int(x) for x in bgr[0, 0])
        elif self.color_space == 'lab':
            color_img = color.reshape(1, 1, 3).astype(np.uint8)
            bgr = cv2.cvtColor(color_img, cv2.COLOR_LAB2BGR)
            return tuple(int(x) for x in bgr[0, 0])
        else:  # rgb
            return (int(color[2]), int(color[1]), int(color[0]))  # RGB to BGR
    
    def reset(self):
        """Reset team classifier."""
        self.team_colors = None
        self.player_team_mapping = {}
        self.color_samples = {'team_0': [], 'team_1': []}
        logger.info("Team classifier reset")
