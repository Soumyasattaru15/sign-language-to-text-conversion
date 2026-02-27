"""
MediaPipe Hand Detection wrapper for real-time hand landmark extraction.
Uses the new MediaPipe Tasks Vision API (compatible with mediapipe >= 0.10.30).
"""

import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)


# Path to the hand landmarker model
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'model', 'hand_landmarker.task'
)


class HandDetector:
    """Detects hands and extracts normalized landmarks using MediaPipe Tasks API."""

    def __init__(self, max_hands=1, detection_confidence=0.7, tracking_confidence=0.5):
        self.landmarker = None
        self.num_hands = max_hands

        if not os.path.exists(MODEL_PATH):
            print(f"[HandDetector] ERROR: Model file not found at {MODEL_PATH}")
            print("[HandDetector] Download it by running:")
            print("  python -c \"import urllib.request; urllib.request.urlretrieve("
                  "'https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task', "
                  "'model/hand_landmarker.task')\"")
            return

        try:
            options = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=RunningMode.IMAGE,
                num_hands=max_hands,
                min_hand_detection_confidence=detection_confidence,
                min_hand_presence_confidence=detection_confidence,
                min_tracking_confidence=tracking_confidence,
            )
            self.landmarker = HandLandmarker.create_from_options(options)
            print("[HandDetector] MediaPipe HandLandmarker initialized successfully.")
        except Exception as e:
            print(f"[HandDetector] ERROR initializing HandLandmarker: {e}")
            self.landmarker = None

    def find_landmarks(self, frame):
        """
        Extract hand landmarks from a video frame.

        Args:
            frame: BGR image from OpenCV

        Returns:
            landmarks: numpy array of shape (63,) with normalized coordinates,
                        or None if no hand detected
            annotated_frame: frame with hand landmarks drawn
        """
        if self.landmarker is None:
            return None, frame.copy()

        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Detect hand landmarks
        result = self.landmarker.detect(mp_image)

        annotated_frame = frame.copy()
        landmarks = None

        if result.hand_landmarks and len(result.hand_landmarks) > 0:
            hand_lms = result.hand_landmarks[0]  # First hand

            # Draw landmarks on frame
            h, w, _ = annotated_frame.shape
            landmark_points = []
            for lm in hand_lms:
                px, py = int(lm.x * w), int(lm.y * h)
                landmark_points.append((px, py))
                cv2.circle(annotated_frame, (px, py), 5, (0, 255, 0), -1)

            # Draw connections
            connections = [
                (0,1),(1,2),(2,3),(3,4),        # Thumb
                (0,5),(5,6),(6,7),(7,8),        # Index
                (0,9),(9,10),(10,11),(11,12),   # Middle  (fixed: 0->9)
                (0,13),(13,14),(14,15),(15,16), # Ring    (fixed: 0->13)
                (0,17),(17,18),(18,19),(19,20), # Pinky
                (5,9),(9,13),(13,17),           # Palm
            ]
            for start_idx, end_idx in connections:
                if start_idx < len(landmark_points) and end_idx < len(landmark_points):
                    cv2.line(annotated_frame, landmark_points[start_idx],
                             landmark_points[end_idx], (0, 200, 0), 2)

            # Extract and normalize landmarks
            x_coords = [lm.x for lm in hand_lms]
            y_coords = [lm.y for lm in hand_lms]

            min_x, max_x = min(x_coords), max(x_coords)
            min_y, max_y = min(y_coords), max(y_coords)

            range_x = max_x - min_x if max_x - min_x > 0 else 1
            range_y = max_y - min_y if max_y - min_y > 0 else 1

            landmark_list = []
            for lm in hand_lms:
                landmark_list.extend([
                    (lm.x - min_x) / range_x,
                    (lm.y - min_y) / range_y,
                    lm.z
                ])

            landmarks = np.array(landmark_list, dtype=np.float32)

        return landmarks, annotated_frame

    def close(self):
        """Release MediaPipe resources."""
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:
                pass
            self.landmarker = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
