"""
Flask web application for real-time ASL sign language to text conversion.
Provides camera streaming and gesture recognition API endpoints.
"""

import os
import sys
import cv2
import time
import threading
import atexit
from flask import Flask, render_template, Response, jsonify, request

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.hand_detector import HandDetector
from app.gesture_recognizer import GestureRecognizer

# Initialize Flask app
app = Flask(__name__,
            template_folder=os.path.join(os.path.dirname(__file__), 'templates'),
            static_folder=os.path.join(os.path.dirname(__file__), 'static'))

# Global instances
hand_detector = None
gesture_recognizer = None
camera = None
lock = threading.Lock()


def get_camera():
    """Get or initialize camera."""
    global camera
    if camera is None or not camera.isOpened():
        print("[Camera] Opening camera...")
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            print("[Camera] ERROR: Could not open camera 0, trying camera 1...")
            camera = cv2.VideoCapture(1)
        if camera.isOpened():
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_FPS, 30)
            time.sleep(1)  # Let camera warm up
            print("[Camera] Camera opened successfully.")
        else:
            print("[Camera] ERROR: No camera available!")
    return camera


def init_components():
    """Initialize hand detector and gesture recognizer."""
    global hand_detector, gesture_recognizer
    print("[Init] Initializing components...")
    hand_detector = HandDetector(
        max_hands=1,
        detection_confidence=0.7,
        tracking_confidence=0.5
    )
    gesture_recognizer = GestureRecognizer(confidence_threshold=0.7)
    print("[Init] Components initialized successfully.")


def generate_frames():
    """Generator function for video streaming with gesture recognition."""
    global hand_detector, gesture_recognizer

    cam = get_camera()

    # If camera failed to open, yield a placeholder frame
    if cam is None or not cam.isOpened():
        # Create a black frame with error text
        blank = create_error_frame("Camera not available. Check webcam connection.")
        ret, buffer = cv2.imencode('.jpg', blank)
        if ret:
            frame_bytes = buffer.tobytes()
            while True:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                time.sleep(1)
        return

    while True:
        success, frame = cam.read()
        if not success:
            time.sleep(0.1)
            continue

        # Flip frame horizontally (mirror effect)
        frame = cv2.flip(frame, 1)

        with lock:
            # Detect hands and extract landmarks
            landmarks, annotated_frame = hand_detector.find_landmarks(frame)

            if landmarks is not None:
                # Predict gesture
                letter, confidence = gesture_recognizer.predict(landmarks)
                gesture_recognizer.update_text(letter, confidence)

                # Draw prediction info on frame
                if letter:
                    # Letter display
                    cv2.putText(
                        annotated_frame,
                        f"{letter} ({confidence*100:.0f}%)",
                        (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (0, 255, 0), 3
                    )

                    # Confidence bar
                    bar_width = int(confidence * 200)
                    cv2.rectangle(annotated_frame, (10, 55), (10 + bar_width, 70),
                                  (0, 255, 0), -1)
                    cv2.rectangle(annotated_frame, (10, 55), (210, 70),
                                  (255, 255, 255), 1)
            else:
                annotated_frame = frame
                gesture_recognizer.current_letter = ""
                gesture_recognizer.current_confidence = 0.0

            # Draw accumulated text at bottom
            text = gesture_recognizer.current_text
            if text:
                h = annotated_frame.shape[0]
                cv2.rectangle(annotated_frame, (0, h - 40), (640, h),
                              (40, 40, 40), -1)
                cv2.putText(
                    annotated_frame,
                    text[-50:],  # Show last 50 chars
                    (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2
                )

        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', annotated_frame,
                                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ret:
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        time.sleep(0.033)  # ~30 FPS


def create_error_frame(message):
    """Create a black frame with an error message."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(frame, message, (30, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return frame


# We need numpy for create_error_frame
import numpy as np


# ============ Routes ============

@app.route('/')
def index():
    """Serve the main UI page."""
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    """Video streaming endpoint."""
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/api/state')
def get_state():
    """Get current recognizer state."""
    if gesture_recognizer:
        return jsonify(gesture_recognizer.get_state())
    return jsonify({
        'current_letter': '',
        'confidence': 0,
        'text': '',
        'model_loaded': False
    })


@app.route('/api/clear', methods=['POST'])
def clear_text():
    """Clear accumulated text."""
    if gesture_recognizer:
        gesture_recognizer.clear_text()
    return jsonify({'status': 'ok'})


@app.route('/api/backspace', methods=['POST'])
def backspace():
    """Remove last character."""
    if gesture_recognizer:
        gesture_recognizer.backspace()
    return jsonify({'status': 'ok'})


@app.route('/api/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'running',
        'model_loaded': gesture_recognizer.model is not None if gesture_recognizer else False,
        'camera_active': camera is not None and camera.isOpened() if camera else False
    })


def cleanup():
    """Cleanup resources on shutdown."""
    global camera, hand_detector
    print("\n[Cleanup] Releasing resources...")
    if camera is not None:
        try:
            camera.release()
        except Exception:
            pass
    if hand_detector is not None:
        try:
            hand_detector.close()
        except Exception:
            pass
    print("[Cleanup] Done.")


# Register cleanup on exit
atexit.register(cleanup)


def start_app(host='0.0.0.0', port=5000, debug=False):
    """Start the Flask application."""
    init_components()
    try:
        app.run(host=host, port=port, debug=debug, threaded=True)
    except KeyboardInterrupt:
        print("\n[Server] Shutting down...")
    finally:
        cleanup()


if __name__ == '__main__':
    start_app(debug=True)
