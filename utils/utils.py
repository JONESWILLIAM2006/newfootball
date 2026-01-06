"""Utility functions for football tactical analysis."""

import numpy as np
import cv2
import logging
from typing import Tuple, List, Optional, Dict
import yaml


def load_config(config_path: str = "config.yaml") -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_logging(config: Dict) -> logging.Logger:
    """Setup logging configuration."""
    log_config = config.get('logging', {})
    level = getattr(logging, log_config.get('level', 'INFO'))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_config.get('log_file', 'analysis.log'))
        ] if log_config.get('save_to_file', True) else [logging.StreamHandler()]
    )
    
    return logging.getLogger(__name__)


def euclidean_distance(point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
    """Calculate Euclidean distance between two points."""
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)


def pitch_distance(point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
    """
    Calculate distance between two points on the pitch (in meters).
    Points should be in pitch coordinates.
    """
    return euclidean_distance(point1, point2)


def bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    """
    Get center point of bounding box.
    
    Args:
        bbox: (x1, y1, x2, y2)
    
    Returns:
        (cx, cy): Center coordinates
    """
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def bbox_bottom_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    """
    Get bottom center point of bounding box (feet position for players).
    
    Args:
        bbox: (x1, y1, x2, y2)
    
    Returns:
        (cx, y2): Bottom center coordinates
    """
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, y2)


def bbox_area(bbox: Tuple[int, int, int, int]) -> float:
    """Calculate area of bounding box."""
    x1, y1, x2, y2 = bbox
    return (x2 - x1) * (y2 - y1)


def bbox_iou(bbox1: Tuple[int, int, int, int], bbox2: Tuple[int, int, int, int]) -> float:
    """
    Calculate Intersection over Union (IoU) of two bounding boxes.
    
    Args:
        bbox1, bbox2: (x1, y1, x2, y2)
    
    Returns:
        IoU value [0, 1]
    """
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # Intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i < x1_i or y2_i < y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Union
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def crop_bbox(image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    """
    Crop image region defined by bounding box.
    
    Args:
        image: Input image
        bbox: (x1, y1, x2, y2)
    
    Returns:
        Cropped image region
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w = image.shape[:2]
    
    # Clip to image boundaries
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)
    
    return image[y1:y2, x1:x2]


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB color to HSV."""
    rgb_normalized = rgb.reshape(1, 1, 3).astype(np.uint8)
    hsv = cv2.cvtColor(rgb_normalized, cv2.COLOR_RGB2HSV)
    return hsv.reshape(3)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """Convert HSV color to RGB."""
    hsv_normalized = hsv.reshape(1, 1, 3).astype(np.uint8)
    rgb = cv2.cvtColor(hsv_normalized, cv2.COLOR_HSV2RGB)
    return rgb.reshape(3)


def draw_text_with_background(
    image: np.ndarray,
    text: str,
    position: Tuple[int, int],
    font_scale: float = 0.6,
    font_thickness: int = 2,
    text_color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (0, 0, 0),
    padding: int = 5
) -> np.ndarray:
    """
    Draw text with background rectangle for better visibility.
    
    Args:
        image: Input image
        text: Text to draw
        position: (x, y) top-left position
        font_scale: Font scale
        font_thickness: Font thickness
        text_color: Text color (BGR)
        bg_color: Background color (BGR)
        padding: Padding around text
    
    Returns:
        Image with text drawn
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, font_thickness
    )
    
    x, y = position
    
    # Draw background rectangle
    cv2.rectangle(
        image,
        (x - padding, y - text_height - padding),
        (x + text_width + padding, y + baseline + padding),
        bg_color,
        -1
    )
    
    # Draw text
    cv2.putText(
        image,
        text,
        (x, y),
        font,
        font_scale,
        text_color,
        font_thickness,
        cv2.LINE_AA
    )
    
    return image


def angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Calculate angle between two vectors in degrees.
    
    Args:
        v1, v2: 2D vectors
    
    Returns:
        Angle in degrees [0, 180]
    """
    unit_v1 = v1 / (np.linalg.norm(v1) + 1e-8)
    unit_v2 = v2 / (np.linalg.norm(v2) + 1e-8)
    
    dot_product = np.clip(np.dot(unit_v1, unit_v2), -1.0, 1.0)
    angle = np.arccos(dot_product)
    
    return np.degrees(angle)


def calculate_speed(
    position1: Tuple[float, float],
    position2: Tuple[float, float],
    time_delta: float
) -> float:
    """
    Calculate speed between two positions.
    
    Args:
        position1, position2: Positions in meters
        time_delta: Time difference in seconds
    
    Returns:
        Speed in m/s
    """
    if time_delta <= 0:
        return 0.0
    
    distance = pitch_distance(position1, position2)
    return distance / time_delta


def smooth_trajectory(
    positions: List[Tuple[float, float]],
    window_size: int = 5
) -> List[Tuple[float, float]]:
    """
    Smooth trajectory using moving average.
    
    Args:
        positions: List of (x, y) positions
        window_size: Window size for moving average
    
    Returns:
        Smoothed positions
    """
    if len(positions) < window_size:
        return positions
    
    positions_array = np.array(positions)
    smoothed = np.convolve(
        positions_array[:, 0],
        np.ones(window_size) / window_size,
        mode='valid'
    )
    smoothed_y = np.convolve(
        positions_array[:, 1],
        np.ones(window_size) / window_size,
        mode='valid'
    )
    
    return list(zip(smoothed, smoothed_y))


def point_in_polygon(point: Tuple[float, float], polygon: np.ndarray) -> bool:
    """
    Check if point is inside polygon using ray casting algorithm.
    
    Args:
        point: (x, y) point
        polygon: Array of polygon vertices [[x1,y1], [x2,y2], ...]
    
    Returns:
        True if point is inside polygon
    """
    result = cv2.pointPolygonTest(polygon.astype(np.float32), point, False)
    return result >= 0


def rotate_point(
    point: Tuple[float, float],
    center: Tuple[float, float],
    angle_degrees: float
) -> Tuple[float, float]:
    """
    Rotate point around center by given angle.
    
    Args:
        point: Point to rotate
        center: Center of rotation
        angle_degrees: Rotation angle in degrees
    
    Returns:
        Rotated point
    """
    angle_rad = np.radians(angle_degrees)
    cos_angle = np.cos(angle_rad)
    sin_angle = np.sin(angle_rad)
    
    # Translate to origin
    x = point[0] - center[0]
    y = point[1] - center[1]
    
    # Rotate
    x_new = x * cos_angle - y * sin_angle
    y_new = x * sin_angle + y * cos_angle
    
    # Translate back
    return (x_new + center[0], y_new + center[1])


def clip_to_pitch(
    point: Tuple[float, float],
    pitch_length: float = 105.0,
    pitch_width: float = 68.0
) -> Tuple[float, float]:
    """
    Clip point coordinates to pitch boundaries.
    
    Args:
        point: (x, y) point in pitch coordinates
        pitch_length: Pitch length in meters
        pitch_width: Pitch width in meters
    
    Returns:
        Clipped point
    """
    x = np.clip(point[0], 0, pitch_length)
    y = np.clip(point[1], 0, pitch_width)
    return (x, y)


def get_pitch_zone(
    position: Tuple[float, float],
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    n_zones_x: int = 3,
    n_zones_y: int = 3
) -> Tuple[int, int]:
    """
    Get pitch zone (grid cell) for a position.
    
    Args:
        position: (x, y) in pitch coordinates
        pitch_length, pitch_width: Pitch dimensions
        n_zones_x, n_zones_y: Number of zones in each direction
    
    Returns:
        (zone_x, zone_y) indices
    """
    x, y = position
    
    zone_x = int(x / pitch_length * n_zones_x)
    zone_y = int(y / pitch_width * n_zones_y)
    
    zone_x = np.clip(zone_x, 0, n_zones_x - 1)
    zone_y = np.clip(zone_y, 0, n_zones_y - 1)
    
    return (zone_x, zone_y)
