"""Object detection module using YOLOv8/YOLOv11."""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from ultralytics import YOLO
import torch
import logging

logger = logging.getLogger(__name__)


class ObjectDetector:
    """
    Object detector using YOLO for detecting players, referees, and ball.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize detector.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config['detection']
        self.model_name = self.config['model_name']
        self.device = self.config['device']
        self.confidence_threshold = self.config['confidence_threshold']
        self.iou_threshold = self.config['iou_threshold']
        self.class_mapping = self.config['classes']
        
        # Check device availability
        if self.device == 'cuda' and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            self.device = 'cpu'
        
        logger.info(f"Loading YOLO model: {self.model_name} on {self.device}")
        self.model = YOLO(self.model_name)
        self.model.to(self.device)
        
        logger.info("YOLO model loaded successfully")
    
    def detect(self, frame: np.ndarray) -> Dict[str, List[Dict]]:
        """
        Detect objects in frame.
        
        Args:
            frame: Input frame (BGR)
        
        Returns:
            Dictionary with detections:
            {
                'players': [{'bbox': (x1,y1,x2,y2), 'confidence': float}, ...],
                'referees': [...],
                'ball': [...]
            }
        """
        # Run detection
        results = self.model.predict(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )[0]
        
        detections = {
            'players': [],
            'referees': [],
            'ball': []
        }
        
        # Parse results
        boxes = results.boxes
        if boxes is None or len(boxes) == 0:
            return detections
        
        for box in boxes:
            # Get box data
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            cls = int(box.cls[0].cpu().numpy())
            
            bbox = tuple(xyxy.astype(int))
            
            # Classify detection
            if cls == self.class_mapping.get('player', 0):
                detections['players'].append({
                    'bbox': bbox,
                    'confidence': conf
                })
            elif cls == self.class_mapping.get('referee', 1):
                detections['referees'].append({
                    'bbox': bbox,
                    'confidence': conf
                })
            elif cls == self.class_mapping.get('ball', 32):
                detections['ball'].append({
                    'bbox': bbox,
                    'confidence': conf
                })
        
        logger.debug(
            f"Detected - Players: {len(detections['players'])}, "
            f"Referees: {len(detections['referees'])}, "
            f"Ball: {len(detections['ball'])}"
        )
        
        return detections
    
    def detect_batch(self, frames: List[np.ndarray]) -> List[Dict[str, List[Dict]]]:
        """
        Detect objects in multiple frames (batch processing).
        
        Args:
            frames: List of input frames
        
        Returns:
            List of detection dictionaries
        """
        # Run batch detection
        results = self.model.predict(
            frames,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )
        
        batch_detections = []
        
        for result in results:
            detections = {
                'players': [],
                'referees': [],
                'ball': []
            }
            
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                batch_detections.append(detections)
                continue
            
            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())
                
                bbox = tuple(xyxy.astype(int))
                
                if cls == self.class_mapping.get('player', 0):
                    detections['players'].append({
                        'bbox': bbox,
                        'confidence': conf
                    })
                elif cls == self.class_mapping.get('referee', 1):
                    detections['referees'].append({
                        'bbox': bbox,
                        'confidence': conf
                    })
                elif cls == self.class_mapping.get('ball', 32):
                    detections['ball'].append({
                        'bbox': bbox,
                        'confidence': conf
                    })
            
            batch_detections.append(detections)
        
        return batch_detections
    
    def filter_by_area(
        self,
        detections: List[Dict],
        min_area: int = 100,
        max_area: Optional[int] = None
    ) -> List[Dict]:
        """
        Filter detections by bounding box area.
        
        Args:
            detections: List of detection dictionaries
            min_area: Minimum area threshold
            max_area: Maximum area threshold (optional)
        
        Returns:
            Filtered detections
        """
        filtered = []
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            area = (x2 - x1) * (y2 - y1)
            
            if area < min_area:
                continue
            if max_area is not None and area > max_area:
                continue
            
            filtered.append(det)
        
        return filtered
    
    def non_max_suppression(
        self,
        detections: List[Dict],
        iou_threshold: float = 0.5
    ) -> List[Dict]:
        """
        Apply Non-Maximum Suppression to remove duplicate detections.
        
        Args:
            detections: List of detection dictionaries
            iou_threshold: IoU threshold for suppression
        
        Returns:
            Filtered detections
        """
        if len(detections) == 0:
            return detections
        
        # Sort by confidence
        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        keep = []
        
        while len(detections) > 0:
            current = detections[0]
            keep.append(current)
            detections = detections[1:]
            
            if len(detections) == 0:
                break
            
            # Calculate IoU with remaining boxes
            detections = self._filter_overlapping(
                current['bbox'],
                detections,
                iou_threshold
            )
        
        return keep
    
    def _filter_overlapping(
        self,
        bbox: Tuple[int, int, int, int],
        detections: List[Dict],
        iou_threshold: float
    ) -> List[Dict]:
        """Filter detections that overlap with given bbox."""
        from utils.utils import bbox_iou
        
        filtered = []
        for det in detections:
            iou = bbox_iou(bbox, det['bbox'])
            if iou < iou_threshold:
                filtered.append(det)
        
        return filtered
