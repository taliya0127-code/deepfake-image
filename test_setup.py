"""
Test script to verify Phase 3 setup without full TensorFlow training.
This checks if the data structure and imports work correctly.
"""

import os
import sys

def test_setup():
    """Test if the Phase 3 setup is correct."""

    print("🔍 Testing Phase 3 Setup")
    print("=" * 40)

    # Check if required directories exist
    required_dirs = [
        "data/train/real",
        "data/train/fake",
        "data/val/real",
        "data/val/fake"
    ]

    print("📁 Checking directories:")
    all_dirs_exist = True
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            file_count = len([f for f in os.listdir(dir_path) if f.endswith(('.jpg', '.png', '.jpeg'))])
            print(f"   ✅ {dir_path}: {file_count} images")
        else:
            print(f"   ❌ {dir_path}: MISSING")
            all_dirs_exist = False

    # Check if required files exist
    required_files = [
        "model_phase3.py",
        "requirements.txt",
        "README.md"
    ]

    print("\n📄 Checking files:")
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"   ✅ {file_path}")
        else:
            print(f"   ❌ {file_path}")

    # Test TensorFlow import
    print("\n🐍 Testing TensorFlow import:")
    try:
        import tensorflow as tf
        print(f"   ✅ TensorFlow {tf.__version__} installed")

        # Test Keras import
        from tensorflow import keras
        print("   ✅ Keras available")

        # Test EfficientNet import
        from tensorflow.keras.applications import EfficientNetB0
        print("   ✅ EfficientNetB0 available")

    except ImportError as e:
        print(f"   ❌ TensorFlow import failed: {e}")
        print("   💡 Try: pip install tensorflow-cpu")
        return False

    # Summary
    print("\n" + "=" * 40)
    if all_dirs_exist:
        print("🎉 Setup looks good! Ready to train.")
        print("Run: python model_phase3.py")
    else:
        print("⚠️  Data directories missing. Run:")
        print("   python create_sample_data.py")
        print("   OR download the full dataset from Kaggle")

    return all_dirs_exist

if __name__ == "__main__":
    test_setup()