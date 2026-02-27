"""
ASL Gesture Recognizer - loads trained model and predicts ASL letters
from hand landmark data. Includes sentence building logic.
Uses scikit-learn instead of TensorFlow.
"""

import os
import numpy as np
import joblib


# ASL labels matching training data
LABELS = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z', 'del', 'nothing', 'space'
]


class GestureRecognizer:
    """Recognizes ASL gestures from hand landmarks and builds text."""

    def __init__(self, model_path=None, confidence_threshold=0.7):
        if model_path is None:
            model_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                'model'
            )
            model_path = os.path.join(model_dir, 'asl_model.pkl')
            scaler_path = os.path.join(model_dir, 'scaler.pkl')
        else:
            scaler_path = os.path.join(os.path.dirname(model_path), 'scaler.pkl')

        self.confidence_threshold = confidence_threshold
        self.model = None
        self.scaler = None
        self.current_text = ""
        self.current_letter = ""
        self.current_confidence = 0.0

        # Stability tracking - require same letter for N consecutive frames
        self._letter_buffer = []
        self._buffer_size = 10  # frames to confirm a letter
        self._last_added_letter = ""
        self._frames_since_last_add = 0
        self._add_cooldown = 20  # frames between adding letters

        # Load model and scaler
        if os.path.exists(model_path):
            print(f"[GestureRecognizer] Loading model from {model_path}")
            self.model = joblib.load(model_path)
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
            print("[GestureRecognizer] Model loaded successfully!")
        else:
            print(f"[GestureRecognizer] WARNING: Model not found at {model_path}")
            print("[GestureRecognizer] Run training first: python model/train_model.py")

    def predict(self, landmarks):
        """
        Predict ASL letter from hand landmarks.

        Args:
            landmarks: numpy array of shape (63,)

        Returns:
            letter: predicted ASL letter
            confidence: prediction confidence (0-1)
        """
        if self.model is None:
            return "?", 0.0

        # Reshape for model input
        input_data = landmarks.reshape(1, -1)

        # Scale features if scaler is available
        if self.scaler is not None:
            input_data = self.scaler.transform(input_data)

        # Predict with probability
        probabilities = self.model.predict_proba(input_data)
        class_idx = np.argmax(probabilities[0])
        confidence = float(probabilities[0][class_idx])

        if confidence >= self.confidence_threshold and class_idx < len(LABELS):
            letter = LABELS[class_idx]
        else:
            letter = ""
            confidence = 0.0

        self.current_letter = letter
        self.current_confidence = confidence

        return letter, confidence

    def update_text(self, letter, confidence):
        """
        Update the accumulated text based on detected letter.
        Uses a stability buffer to prevent accidental additions.
        """
        self._frames_since_last_add += 1

        if not letter or confidence < self.confidence_threshold:
            self._letter_buffer = []
            return

        # Add to stability buffer
        self._letter_buffer.append(letter)
        if len(self._letter_buffer) > self._buffer_size:
            self._letter_buffer.pop(0)

        # Check if buffer is stable (all same letter)
        if len(self._letter_buffer) == self._buffer_size:
            if all(l == self._letter_buffer[0] for l in self._letter_buffer):
                stable_letter = self._letter_buffer[0]

                # Apply cooldown to avoid rapid-fire additions
                if self._frames_since_last_add >= self._add_cooldown:
                    if stable_letter == 'space':
                        self.current_text += ' '
                    elif stable_letter == 'del':
                        self.current_text = self.current_text[:-1]
                    elif stable_letter == 'nothing':
                        pass
                    else:
                        self.current_text += stable_letter

                    self._last_added_letter = stable_letter
                    self._frames_since_last_add = 0
                    self._letter_buffer = []

    def clear_text(self):
        """Clear accumulated text."""
        self.current_text = ""
        self._letter_buffer = []
        self._last_added_letter = ""
        self._frames_since_last_add = 0

    def backspace(self):
        """Remove last character from text."""
        if self.current_text:
            self.current_text = self.current_text[:-1]

    def get_state(self):
        """Get current recognizer state for the UI."""
        return {
            'current_letter': self.current_letter,
            'confidence': round(self.current_confidence * 100, 1),
            'text': self.current_text,
            'model_loaded': self.model is not None
        }
