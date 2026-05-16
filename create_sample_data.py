"""
Create sample data structure for testing the Phase 3 model.
This creates placeholder directories and sample images for testing.
"""

import os
import numpy as np
from PIL import Image
import tensorflow as tf

def create_sample_data():
    """
    Create sample data structure with placeholder images for testing.
    """

    # Create directories
    dirs = [
        "data/train/real",
        "data/train/fake",
        "data/val/real",
        "data/val/fake"
    ]

    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"✅ Created: {dir_path}")

    # Create sample images (128x128 RGB)
    def create_sample_image(color, save_path):
        """Create a simple colored square image"""
        img = Image.new('RGB', (128, 128), color=color)
        img.save(save_path)

    # Create sample real images (blue tones)
    for i in range(10):
        create_sample_image((100, 150, 200), f"data/train/real/real_{i:03d}.jpg")
        create_sample_image((120, 170, 220), f"data/val/real/real_{i:03d}.jpg")

    # Create sample fake images (red tones)
    for i in range(10):
        create_sample_image((200, 100, 100), f"data/train/fake/fake_{i:03d}.jpg")
        create_sample_image((220, 120, 120), f"data/val/fake/fake_{i:03d}.jpg")

    print("✅ Created sample images:")
    print("   - 10 real training images")
    print("   - 10 fake training images")
    print("   - 10 real validation images")
    print("   - 10 fake validation images")

    print("\n📊 Data Summary:")
    print(f"   Train real: {len(os.listdir('data/train/real'))} images")
    print(f"   Train fake: {len(os.listdir('data/train/fake'))} images")
    print(f"   Val real: {len(os.listdir('data/val/real'))} images")
    print(f"   Val fake: {len(os.listdir('data/val/fake'))} images")

    print("\n🚀 Ready to test Phase 3 model!")
    print("Run: python model_phase3.py")

if __name__ == "__main__":
    create_sample_data()