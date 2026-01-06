"""Homography transformation for pitch coordinates."""

import cv2
import numpy as np
from typing import List, Tuple, Optional
import logging
import os

logger = logging.getLogger(__name__)


class HomographyTransform:
    """
    Homography transformation to convert image coordinates to pitch coordinates.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize homography transformer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config['homography']
        self.pitch_length = self.config['pitch_length']
        self.pitch_width = self.config['pitch_width']
        self.calibration_file = self.config['calibration_file']
        
        self.H_matrix = None  # Homography matrix
        self.H_inverse = None  # Inverse homography
        
        # Try to load saved calibration
        if self.config['save_calibration'] and os.path.exists(self.calibration_file):
            self.load_calibration()
        
        logger.info("Homography transformer initialized")
    
    def calibrate_interactive(self, frame: np.ndarray) -> bool:
        """
        Interactive calibration - user clicks corresponding points.
        
        Args:
            frame: Reference frame for calibration
        
        Returns:
            True if successful
        """
        logger.info("Starting interactive calibration")
        logger.info("Click on the following pitch points in order:")
        logger.info("1. Top-left corner")
        logger.info("2. Top-right corner")
        logger.info("3. Bottom-right corner")
        logger.info("4. Bottom-left corner")
        logger.info("(Optional: Add more points for better accuracy)")
        
        image_points = []
        
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                image_points.append([x, y])
                cv2.circle(frame_copy, (x, y), 5, (0, 255, 0), -1)
                cv2.putText(
                    frame_copy,
                    str(len(image_points)),
                    (x + 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )
                cv2.imshow('Calibration', frame_copy)
        
        frame_copy = frame.copy()
        cv2.namedWindow('Calibration')
        cv2.setMouseCallback('Calibration', mouse_callback)
        cv2.imshow('Calibration', frame_copy)
        
        print("Click points on the image. Press 'c' when done (min 4 points), 'q' to cancel")
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('c') and len(image_points) >= 4:
                break
            elif key == ord('q'):
                cv2.destroyAllWindows()
                return False
        
        cv2.destroyAllWindows()
        
        # Define corresponding pitch points (standard pitch)
        pitch_points = [
            [0, 0],  # Top-left
            [self.pitch_length, 0],  # Top-right
            [self.pitch_length, self.pitch_width],  # Bottom-right
            [0, self.pitch_width]  # Bottom-left
        ]
        
        # Use only the first 4 points for now
        image_points = image_points[:4]
        
        return self.calculate_homography(image_points, pitch_points)
    
    def calculate_homography(
        self,
        image_points: List[List[float]],
        pitch_points: List[List[float]]
    ) -> bool:
        """
        Calculate homography matrix from point correspondences.
        
        Args:
            image_points: Points in image coordinates
            pitch_points: Corresponding points in pitch coordinates
        
        Returns:
            True if successful
        """
        if len(image_points) < 4:
            logger.error("Need at least 4 point correspondences")
            return False
        
        image_pts = np.array(image_points, dtype=np.float32)
        pitch_pts = np.array(pitch_points, dtype=np.float32)
        
        # Calculate homography
        self.H_matrix, status = cv2.findHomography(image_pts, pitch_pts, cv2.RANSAC, 5.0)
        
        if self.H_matrix is None:
            logger.error("Failed to calculate homography")
            return False
        
        # Calculate inverse
        self.H_inverse = np.linalg.inv(self.H_matrix)
        
        # Save if configured
        if self.config['save_calibration']:
            self.save_calibration()
        
        logger.info("Homography calibration successful")
        return True
    
    def image_to_pitch(
        self,
        point: Tuple[float, float]
    ) -> Optional[Tuple[float, float]]:
        """
        Transform image coordinates to pitch coordinates.
        
        Args:
            point: (x, y) in image coordinates
        
        Returns:
            (x, y) in pitch coordinates (meters) or None if not calibrated
        """
        if self.H_matrix is None:
            return None
        
        point_array = np.array([[point]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(point_array, self.H_matrix)
        
        x, y = transformed[0][0]
        
        # Clip to pitch boundaries
        x = np.clip(x, 0, self.pitch_length)
        y = np.clip(y, 0, self.pitch_width)
        
        return (float(x), float(y))
    
    def pitch_to_image(
        self,
        point: Tuple[float, float]
    ) -> Optional[Tuple[float, float]]:
        """
        Transform pitch coordinates to image coordinates.
        
        Args:
            point: (x, y) in pitch coordinates
        
        Returns:
            (x, y) in image coordinates or None if not calibrated
        """
        if self.H_inverse is None:
            return None
        
        point_array = np.array([[point]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(point_array, self.H_inverse)
        
        return tuple(transformed[0][0])
    
    def is_calibrated(self) -> bool:
        """Check if homography is calibrated."""
        return self.H_matrix is not None
    
    def save_calibration(self):
        """Save homography matrix to file."""
        try:
            np.save(self.calibration_file, self.H_matrix)
            logger.info(f"Calibration saved to {self.calibration_file}")
        except Exception as e:
            logger.error(f"Failed to save calibration: {e}")
    
    def load_calibration(self):
        """Load homography matrix from file."""
        try:
            self.H_matrix = np.load(self.calibration_file)
            self.H_inverse = np.linalg.inv(self.H_matrix)
            logger.info(f"Calibration loaded from {self.calibration_file}")
        except Exception as e:
            logger.error(f"Failed to load calibration: {e}")
    
    def get_pitch_dimensions(self) -> Tuple[float, float]:
        """Get pitch dimensions."""
        return (self.pitch_length, self.pitch_width)
