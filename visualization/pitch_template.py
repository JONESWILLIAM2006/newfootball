"""Pitch template drawing utilities."""

import cv2
import numpy as np
from typing import Tuple

def create_pitch_template(
    width: int = 680,
    height: int = 440,
    pitch_color: Tuple[int, int, int] = (34, 139, 34),
    line_color: Tuple[int, int, int] = (255, 255, 255),
    line_thickness: int = 2
) -> np.ndarray:
    """
    Create a standard football pitch template (top-down view).
    
    Args:
        width, height: Dimensions in pixels
        pitch_color: Background color (BGR)
        line_color: Line color (BGR)
        line_thickness: Line thickness
    
    Returns:
        Pitch image
    """
    # Create pitch background
    pitch = np.zeros((height, width, 3), dtype=np.uint8)
    pitch[:] = pitch_color
    
    # Pitch dimensions (relative to image size)
    margin = 20
    
    # Outer boundary
    cv2.rectangle(
        pitch,
        (margin, margin),
        (width - margin, height - margin),
        line_color,
        line_thickness
    )
    
    # Halfway line
    cv2.line(
        pitch,
        (width // 2, margin),
        (width // 2, height - margin),
        line_color,
        line_thickness
    )
    
    # Center circle
    center_x = width // 2
    center_y = height // 2
    center_radius = min(width, height) // 10
    cv2.circle(
        pitch,
        (center_x, center_y),
        center_radius,
        line_color,
        line_thickness
    )
    cv2.circle(
        pitch,
        (center_x, center_y),
        3,
        line_color,
        -1
    )
    
    # Penalty boxes
    penalty_box_width = int((width - 2 * margin) * 0.18)
    penalty_box_height = int((height - 2 * margin) * 0.5)
    penalty_y_start = (height - penalty_box_height) // 2
    
    # Left penalty box
    cv2.rectangle(
        pitch,
        (margin, penalty_y_start),
        (margin + penalty_box_width, penalty_y_start + penalty_box_height),
        line_color,
        line_thickness
    )
    
    # Right penalty box
    cv2.rectangle(
        pitch,
        (width - margin - penalty_box_width, penalty_y_start),
        (width - margin, penalty_y_start + penalty_box_height),
        line_color,
        line_thickness
    )
    
    # Goal areas (6-yard box)
    goal_box_width = int((width - 2 * margin) * 0.06)
    goal_box_height = int((height - 2 * margin) * 0.27)
    goal_y_start = (height - goal_box_height) // 2
    
    # Left goal area
    cv2.rectangle(
        pitch,
        (margin, goal_y_start),
        (margin + goal_box_width, goal_y_start + goal_box_height),
        line_color,
        line_thickness
    )
    
    # Right goal area
    cv2.rectangle(
        pitch,
        (width - margin - goal_box_width, goal_y_start),
        (width - margin, goal_y_start + goal_box_height),
        line_color,
        line_thickness
    )
    
    # Penalty spots
    penalty_spot_x_left = margin + int(penalty_box_width * 0.6)
    penalty_spot_x_right = width - margin - int(penalty_box_width * 0.6)
    penalty_spot_y = height // 2
    
    cv2.circle(pitch, (penalty_spot_x_left, penalty_spot_y), 3, line_color, -1)
    cv2.circle(pitch, (penalty_spot_x_right, penalty_spot_y), 3, line_color, -1)
    
    # Penalty arcs
    arc_radius = int(center_radius * 0.8)
    
    cv2.ellipse(
        pitch,
        (penalty_spot_x_left, penalty_spot_y),
        (arc_radius, arc_radius),
        0, -60, 60,
        line_color,
        line_thickness
    )
    
    cv2.ellipse(
        pitch,
        (penalty_spot_x_right, penalty_spot_y),
        (arc_radius, arc_radius),
        180, -60, 60,
        line_color,
        line_thickness
    )
    
    return pitch


def pitch_to_template_coords(
    pitch_x: float,
    pitch_y: float,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    template_width: int = 680,
    template_height: int = 440
) -> Tuple[int, int]:
    """
    Convert pitch coordinates to template image coordinates.
    
    Args:
        pitch_x, pitch_y: Position in pitch coordinates (meters)
        pitch_length, pitch_width: Pitch dimensions
        template_width, template_height: Template dimensions
    
    Returns:
        (x, y) in template coordinates
    """
    margin = 20
    
    usable_width = template_width - 2 * margin
    usable_height = template_height - 2 * margin
    
    # Scale to template
    x = int(margin + (pitch_x / pitch_length) * usable_width)
    y = int(margin + (pitch_y / pitch_width) * usable_height)
    
    return (x, y)
