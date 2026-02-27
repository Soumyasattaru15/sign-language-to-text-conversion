"""
SignSpeak AI - ASL Sign Language to Text Converter
Main entry point for the application.
"""

import os
import sys
import webbrowser
import threading
import time


def check_model_exists():
    """Check if the trained model exists."""
    model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'model', 'asl_model.pkl'
    )
    return os.path.exists(model_path)


def check_data_exists():
    """Check if preprocessed data exists."""
    data_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'data'
    )
    return os.path.exists(os.path.join(data_dir, 'X_train.npy'))


def main():
    """Main entry point."""
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║          🤟 SignSpeak AI - ASL to Text Converter        ║")
    print("║      Real-time Sign Language Recognition System         ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    # Step 1: Check for preprocessed data
    if not check_data_exists():
        print("📦 Step 1: Dataset not found. Downloading & preprocessing...")
        print("   This may take several minutes on first run.\n")

        from data.download_dataset import download_and_process
        download_and_process()
        print()
    else:
        print("✅ Step 1: Preprocessed dataset found.\n")

    # Step 2: Check for trained model
    if not check_model_exists():
        print("🧠 Step 2: Trained model not found. Training now...")
        print("   This may take a few minutes.\n")

        from model.train_model import train
        train()
        print()
    else:
        print("✅ Step 2: Trained model found.\n")

    # Step 3: Start web server
    print("🚀 Step 3: Starting web server...")
    print()
    print("   ┌─────────────────────────────────────────────┐")
    print("   │  Open your browser and go to:               │")
    print("   │                                             │")
    print("   │    👉  http://localhost:5000                 │")
    print("   │                                             │")
    print("   │  Show ASL hand signs to your camera!        │")
    print("   │  Press Ctrl+C to stop the server.           │")
    print("   └─────────────────────────────────────────────┘")
    print()

    # Open browser after a short delay
    def open_browser():
        time.sleep(2)
        webbrowser.open('http://localhost:5000')

    threading.Thread(target=open_browser, daemon=True).start()

    # Start Flask app
    from app.app import start_app
    start_app(host='0.0.0.0', port=5000, debug=False)


if __name__ == '__main__':
    main()
