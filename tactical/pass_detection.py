"""Pass detection and analysis."""

import numpy as np
from typing import List, Dict, Tuple, Optional
from utils.utils import pitch_distance
from collections import deque
import logging

logger = logging.getLogger(__name__)


class PassDetector:
    """Detect and analyze passes."""
    
    def __init__(self, config: Dict):
        """Initialize pass detector."""
        self.config = config['pass_detection']
        self.possession_radius = self.config['reception_radius']
        self.max_pass_distance = self.config['max_pass_distance']
        self.min_pass_distance = self.config['min_pass_distance']
        self.max_duration = self.config['max_pass_duration']
        
        self.pass_history = []
        self.current_pass = None  # {'from': player_id, 'start_pos': (x,y), 'frame_start': int}
        self.last_possessor = None
        
        logger.info("Pass detector initialized")
    
    def update(
        self,
        ball_position: Optional[Tuple[float, float]],
        players_positions: Dict[int, Tuple[float, float]],
        frame_number: int
    ) -> Optional[Dict]:
        """
        Update pass detection.
        
        Args:
            ball_position: Ball position in pitch coordinates or None
            players_positions: Dict of player_id -> (x, y) position
            frame_number: Current frame number
        
        Returns:
            Pass event dict if completed, None otherwise
        """
        if ball_position is None or not players_positions:
            return None
        
        # Find player in possession
        possessor = self._find_possessor(ball_position, players_positions)
        
        # Check for pass completion
        if self.current_pass is not None:
            # CASE 1: Pass completed (new player has possession)
            if possessor is not None and possessor != self.current_pass['from']:
                pass_event = self._complete_pass(
                    possessor,
                    ball_position,
                    frame_number
                )
                self.last_possessor = possessor
                return pass_event
            
            # CASE 2: Pass timeout (took too long)
            if frame_number - self.current_pass['frame_start'] > self.max_duration:
                self._cancel_pass()
                return None
        
        # Check for new pass start
        if possessor is not None:
            if self.last_possessor != possessor or self.current_pass is None:
                # Player has gained possession
                self.last_possessor = possessor
                self.current_pass = None
            elif self.last_possessor == possessor:
                # Same player - check if ball has left
                player_pos = players_positions[possessor]
                ball_dist = pitch_distance(ball_position, player_pos)
                
                if ball_dist > self.possession_radius * 1.5:
                    # Ball has left player - potential pass
                    self.current_pass = {
                        'from': possessor,
                        'from_player_id': possessor,
                        'start_pos': player_pos,
                        'frame_start': frame_number
                    }
                    self.last_possessor = None
        
        return None
    
    def _find_possessor(
        self,
        ball_position: Tuple[float, float],
        players_positions: Dict[int, Tuple[float, float]]
    ) -> Optional[int]:
        """Find player in possession of ball."""
        min_dist = float('inf')
        possessor = None
        
        for player_id, player_pos in players_positions.items():
            dist = pitch_distance(ball_position, player_pos)
            
            if dist < self.possession_radius and dist < min_dist:
                min_dist = dist
                possessor = player_id
        
        return possessor
    
    def _complete_pass(
        self,
        receiver_id: int,
        ball_position: Tuple[float, float],
        frame_number: int
    ) -> Dict:
        """Complete a pass event."""
        pass_event = {
            'type': 'pass',
            'from': self.current_pass['from'],
            'to': receiver_id,
            'start_pos': self.current_pass['start_pos'],
            'end_pos': ball_position,
            'distance': pitch_distance(self.current_pass['start_pos'], ball_position),
            'duration_frames': frame_number - self.current_pass['frame_start'],
            'frame': frame_number,
            'success': True
        }
        
        # Validate pass
        if pass_event['distance'] < self.min_pass_distance:
            self._cancel_pass()
            return None
        
        if pass_event['distance'] > self.max_pass_distance:
            pass_event['success'] = False
        
        # Classify pass type
        if pass_event['distance'] < 15:
            pass_event['pass_type'] = 'short'
        elif pass_event['distance'] < 30:
            pass_event['pass_type'] = 'medium'
        else:
            pass_event['pass_type'] = 'long'
        
        self.pass_history.append(pass_event)
        self.current_pass = None
        
        logger.debug(f"Pass detected: {pass_event['from']} -> {pass_event['to']}, "
                    f"distance: {pass_event['distance']:.1f}m")
        
        return pass_event
    
    def _cancel_pass(self):
        """Cancel current pass attempt."""
        self.current_pass = None
    
    def get_pass_network(
        self,
        team_player_ids: List[int],
        recent_frames: int = None
    ) -> Dict[Tuple[int, int], int]:
        """
        Get pass network (who passes to whom).
        
        Args:
            team_player_ids: List of player IDs in team
            recent_frames: Only consider recent N frames (None = all)
        
        Returns:
            Dict of (from_id, to_id) -> pass_count
        """
        network = {}
        
        passes = self.pass_history
        if recent_frames:
            passes = [p for p in passes if p['frame'] >= (max([p['frame'] for p in passes]) - recent_frames)]
        
        for pass_event in passes:
            if pass_event['from'] in team_player_ids and pass_event['to'] in team_player_ids:
                key = (pass_event['from'], pass_event['to'])
                network[key] = network.get(key, 0) + 1
        
        return network
    
    def get_player_pass_stats(self, player_id: int) -> Dict:
        """Get pass statistics for a player."""
        passes_made = [p for p in self.pass_history if p['from'] == player_id]
        passes_received = [p for p in self.pass_history if p['to'] == player_id]
        
        successful_passes = [p for p in passes_made if p['success']]
        
        return {
            'passes_made': len(passes_made),
            'passes_received': len(passes_received),
            'pass_accuracy': len(successful_passes) / len(passes_made) if passes_made else 0.0,
            'avg_pass_distance': np.mean([p['distance'] for p in passes_made]) if passes_made else 0.0
        }
