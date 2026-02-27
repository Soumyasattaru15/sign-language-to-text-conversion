"""
Evaluate the trained ASL model on the test set.
Prints accuracy, classification report, and confusion matrix.
"""

import os
import sys
import numpy as np
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.download_dataset import LABELS


def evaluate():
    """Evaluate the trained model on test data."""
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    model_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(model_dir, 'asl_model.pkl')
    scaler_path = os.path.join(model_dir, 'scaler.pkl')

    print("=" * 60)
    print("  ASL Gesture Recognition - Model Evaluation")
    print("=" * 60)

    # Check files
    if not os.path.exists(model_path):
        print("\n[ERROR] Trained model not found!")
        print("        Run 'python model/train_model.py' first.")
        sys.exit(1)

    # Load data and model
    print("\n[1/3] Loading test data and model...")
    X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
    y_test = np.load(os.path.join(data_dir, 'y_test.npy'))
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    print(f"       Test samples: {X_test.shape[0]}")
    print(f"       Model loaded: {model_path}")

    # Scale and predict
    print("\n[2/3] Running predictions...")
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)

    # Overall accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n       Overall Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")

    # Classification report
    print("\n[3/3] Classification Report:")
    print("-" * 60)

    unique_labels = sorted(np.unique(np.concatenate([y_test, y_pred])))
    target_names = [LABELS[i] for i in unique_labels if i < len(LABELS)]

    report = classification_report(
        y_test, y_pred,
        labels=unique_labels,
        target_names=target_names,
        zero_division=0
    )
    print(report)

    # Confusion matrix summary
    cm = confusion_matrix(y_test, y_pred, labels=unique_labels)
    print("\nTop Misclassifications:")
    print("-" * 40)

    misclassifications = []
    for i in range(len(unique_labels)):
        for j in range(len(unique_labels)):
            if i != j and cm[i][j] > 0:
                misclassifications.append((
                    LABELS[unique_labels[i]],
                    LABELS[unique_labels[j]],
                    cm[i][j]
                ))

    misclassifications.sort(key=lambda x: x[2], reverse=True)
    for true_label, pred_label, count in misclassifications[:10]:
        print(f"  {true_label} → {pred_label}: {count} times")

    print("\n" + "=" * 60)
    print("  Evaluation complete!")
    print("=" * 60)


if __name__ == "__main__":
    evaluate()
