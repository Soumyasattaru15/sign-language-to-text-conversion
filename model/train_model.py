"""
Train an MLP (Multi-Layer Perceptron) model for ASL hand gesture classification
using preprocessed hand landmark data.
Uses scikit-learn instead of TensorFlow for Python 3.14 compatibility.
"""

import os
import sys
import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.download_dataset import LABELS, FEATURE_DIM


def build_model():
    """
    Build an MLP neural network for landmark classification.

    Architecture:
        Input (63) → 512 → 256 → 128 → 64 → Output (29 classes)
    """
    model = MLPClassifier(
        hidden_layer_sizes=(512, 256, 128, 64),
        activation='relu',
        solver='adam',
        learning_rate='adaptive',
        learning_rate_init=0.001,
        max_iter=300,
        batch_size=32,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        verbose=True,
        random_state=42
    )
    return model


def train():
    """Train the ASL gesture classification model."""
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    model_dir = os.path.dirname(os.path.abspath(__file__))

    print("=" * 60)
    print("  ASL Gesture Recognition - Model Training")
    print("  (Using scikit-learn MLPClassifier)")
    print("=" * 60)

    # Check if preprocessed data exists
    train_x_path = os.path.join(data_dir, 'X_train.npy')
    train_y_path = os.path.join(data_dir, 'y_train.npy')
    test_x_path = os.path.join(data_dir, 'X_test.npy')
    test_y_path = os.path.join(data_dir, 'y_test.npy')

    if not os.path.exists(train_x_path):
        print("\n[ERROR] Preprocessed data not found!")
        print("        Run 'python data/download_dataset.py' first.")
        sys.exit(1)

    # Load data
    print("\n[1/4] Loading preprocessed data...")
    X_train = np.load(train_x_path)
    y_train = np.load(train_y_path)
    X_test = np.load(test_x_path)
    y_test = np.load(test_y_path)

    print(f"       Training samples: {X_train.shape[0]}")
    print(f"       Test samples: {X_test.shape[0]}")
    print(f"       Feature dimension: {X_train.shape[1]}")
    print(f"       Number of classes: {len(LABELS)}")

    # Scale features
    print("\n[2/4] Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Build and train model
    print("\n[3/4] Training MLP model...")
    print("       Architecture: 63 → 512 → 256 → 128 → 64 → 29")
    print("       This may take a few minutes...\n")

    model = build_model()
    model.fit(X_train_scaled, y_train)

    # Evaluate
    print("\n[4/4] Evaluating model...")
    train_accuracy = model.score(X_train_scaled, y_train)
    test_accuracy = model.score(X_test_scaled, y_test)

    print(f"\n       Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.1f}%)")
    print(f"       Test Accuracy:     {test_accuracy:.4f} ({test_accuracy*100:.1f}%)")
    print(f"       Iterations:        {model.n_iter_}")

    # Save model and scaler
    model_path = os.path.join(model_dir, 'asl_model.pkl')
    scaler_path = os.path.join(model_dir, 'scaler.pkl')

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    print(f"\n       ✓ Model saved to: {model_path}")
    print(f"       ✓ Scaler saved to: {scaler_path}")

    print("\n" + "=" * 60)
    print("  Training complete!")
    print("=" * 60)

    return model, scaler


if __name__ == "__main__":
    train()
