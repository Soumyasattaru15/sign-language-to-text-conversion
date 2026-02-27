"""
Download ASL Alphabet dataset from Hugging Face and preprocess it
by extracting hand landmarks using MediaPipe Tasks API.
"""

import os
import sys
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)
from PIL import Image
import cv2

# ASL Alphabet labels (A-Z + delete, nothing, space)
LABELS = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z', 'del', 'nothing', 'space'
]

NUM_LANDMARKS = 21
NUM_COORDS = 3  # x, y, z per landmark
FEATURE_DIM = NUM_LANDMARKS * NUM_COORDS  # 63

# Path to the hand landmarker model
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'model', 'hand_landmarker.task'
)


def extract_landmarks(image_array, landmarker):
    """Extract hand landmarks from an image using MediaPipe Tasks API."""
    # Convert to RGB if needed
    if len(image_array.shape) == 2:
        image_rgb = cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
    elif image_array.shape[2] == 4:
        image_rgb = cv2.cvtColor(image_array, cv2.COLOR_RGBA2RGB)
    else:
        image_rgb = image_array

    # Create MediaPipe Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    # Detect landmarks
    result = landmarker.detect(mp_image)

    if result.hand_landmarks and len(result.hand_landmarks) > 0:
        hand_lms = result.hand_landmarks[0]
        landmarks = []
        for lm in hand_lms:
            landmarks.extend([lm.x, lm.y, lm.z])
        return np.array(landmarks, dtype=np.float32)

    return None


def download_and_process():
    """Download ASL dataset from Hugging Face and extract landmarks."""
    data_dir = os.path.dirname(os.path.abspath(__file__))

    print("=" * 60)
    print("  ASL Alphabet Dataset - Download & Preprocessing")
    print("=" * 60)

    # Check for model file
    if not os.path.exists(MODEL_PATH):
        print(f"\n[ERROR] Hand landmarker model not found at {MODEL_PATH}")
        print("Downloading model...")
        import urllib.request
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        urllib.request.urlretrieve(
            'https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
            'hand_landmarker/float16/latest/hand_landmarker.task',
            MODEL_PATH
        )
        print("Model downloaded successfully.")

    # Load dataset from Hugging Face
    print("\n[1/3] Downloading ASL Alphabet dataset from Hugging Face...")
    print("       This may take a few minutes on first run...\n")

    try:
        from datasets import load_dataset
        dataset = load_dataset("grassknoted/asl-alphabet", split="train")
        print(f"       ✓ Loaded {len(dataset)} images")
    except Exception as e:
        print(f"       ✗ Failed to load 'grassknoted/asl-alphabet': {e}")
        print("       Trying alternative dataset 'Marxulia/asl_sign_language'...")
        try:
            from datasets import load_dataset
            dataset = load_dataset("Marxulia/asl_sign_language", split="train")
            print(f"       ✓ Loaded {len(dataset)} images")
        except Exception as e2:
            print(f"       ✗ Failed to load alternative: {e2}")
            print("\n[FALLBACK] Generating synthetic landmark data for demonstration...")
            generate_synthetic_data(data_dir)
            return

    # Initialize MediaPipe HandLandmarker
    print("\n[2/3] Extracting hand landmarks using MediaPipe...")
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )
    landmarker = HandLandmarker.create_from_options(options)

    all_landmarks = []
    all_labels = []
    processed = 0
    skipped = 0
    total = len(dataset)

    for i, sample in enumerate(dataset):
        if i % 500 == 0:
            print(f"       Processing: {i}/{total} "
                  f"(extracted: {processed}, skipped: {skipped})")

        try:
            # Get image and label
            image = sample['image']
            label = sample['label']

            # Convert PIL Image to numpy array
            if isinstance(image, Image.Image):
                image_array = np.array(image)
            else:
                image_array = image

            # Extract landmarks
            landmarks = extract_landmarks(image_array, landmarker)

            if landmarks is not None:
                all_landmarks.append(landmarks)
                all_labels.append(label)
                processed += 1
            else:
                skipped += 1

        except Exception as e:
            skipped += 1
            continue

    landmarker.close()

    print(f"\n       ✓ Total processed: {processed}")
    print(f"       ✗ Total skipped (no hand detected): {skipped}")

    if processed == 0:
        print("\n[WARNING] No landmarks extracted! Using synthetic data...")
        generate_synthetic_data(data_dir)
        return

    # Convert to numpy arrays
    X = np.array(all_landmarks, dtype=np.float32)
    y = np.array(all_labels, dtype=np.int32)

    # Shuffle and split
    print("\n[3/3] Saving processed data...")
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]

    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    np.save(os.path.join(data_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(data_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(data_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(data_dir, 'y_test.npy'), y_test)

    print(f"       ✓ Training set: {len(X_train)} samples")
    print(f"       ✓ Test set: {len(X_test)} samples")
    print(f"       ✓ Feature dimension: {X.shape[1]}")
    print(f"       ✓ Number of classes: {len(np.unique(y))}")
    print(f"\n       Files saved to: {data_dir}/")
    print("=" * 60)
    print("  Dataset preprocessing complete!")
    print("=" * 60)


def generate_synthetic_data(data_dir):
    """Generate synthetic landmark data for demonstration/testing."""
    print("\n       Generating synthetic training data...")
    np.random.seed(42)

    num_classes = len(LABELS)
    samples_per_class = 200
    total_samples = num_classes * samples_per_class

    X = np.zeros((total_samples, FEATURE_DIM), dtype=np.float32)
    y = np.zeros(total_samples, dtype=np.int32)

    # Generate distinct patterns for each class
    for class_idx in range(num_classes):
        start = class_idx * samples_per_class
        end = start + samples_per_class

        # Base pattern unique to each class
        base_pattern = np.random.RandomState(class_idx * 7 + 13).rand(FEATURE_DIM).astype(np.float32)

        for i in range(samples_per_class):
            # Add noise around the base pattern
            noise = np.random.normal(0, 0.03, FEATURE_DIM).astype(np.float32)
            X[start + i] = base_pattern + noise
            y[start + i] = class_idx

    # Clip to valid range [0, 1]
    X = np.clip(X, 0, 1)

    # Shuffle
    indices = np.random.permutation(total_samples)
    X = X[indices]
    y = y[indices]

    split_idx = int(0.8 * total_samples)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    np.save(os.path.join(data_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(data_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(data_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(data_dir, 'y_test.npy'), y_test)

    print(f"       ✓ Training set: {len(X_train)} samples")
    print(f"       ✓ Test set: {len(X_test)} samples")
    print(f"       ✓ Classes: {num_classes}")
    print("\n       [NOTE] Synthetic data is for testing pipeline only.")
    print("       For real accuracy, re-run with actual dataset.")
    print("=" * 60)
    print("  Synthetic dataset created!")
    print("=" * 60)


if __name__ == "__main__":
    download_and_process()
