"""
Download script for 140k Real and Fake Faces dataset
Since Kaggle API requires authentication, this script provides instructions
for manual download and setup.
"""

import os
import zipfile
import shutil

def setup_dataset():
    """
    Setup the dataset structure for training.
    Assumes you have manually downloaded the dataset from Kaggle.
    """

    print("Dataset Setup Instructions:")
    print("=" * 50)
    print("1. Go to: https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces")
    print("2. Click 'Download' button")
    print("3. Save the zip file to this CNN folder")
    print("4. Rename it to '140k-real-and-fake-faces.zip'")
    print("5. Run this script again")
    print()

    zip_path = "140k-real-and-fake-faces.zip"

    if not os.path.exists(zip_path):
        print(f"❌ Zip file '{zip_path}' not found!")
        print("Please download it first from Kaggle.")
        return False

    print("✅ Found zip file. Extracting...")

    # Extract the zip file
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(".")

    print("✅ Extraction complete!")

    # Check if real_vs_fake folder exists
    if os.path.exists("real_vs_fake"):
        print("✅ Found real_vs_fake folder")

        # Create data directory structure
        os.makedirs("data/train/real", exist_ok=True)
        os.makedirs("data/train/fake", exist_ok=True)
        os.makedirs("data/val/real", exist_ok=True)
        os.makedirs("data/val/fake", exist_ok=True)

        # Move files to proper structure
        # Note: The actual structure depends on the dataset organization
        # This is a placeholder - you'll need to adjust based on actual file structure

        print("📁 Created data directory structure:")
        print("   data/")
        print("   ├── train/")
        print("   │   ├── real/")
        print("   │   └── fake/")
        print("   └── val/")
        print("       ├── real/")
        print("       └── fake/")

        print("\n⚠️  MANUAL STEP REQUIRED:")
        print("Please manually organize the images from 'real_vs_fake' folder into:")
        print("   - data/train/real/ (real training images)")
        print("   - data/train/fake/ (fake training images)")
        print("   - data/val/real/ (real validation images)")
        print("   - data/val/fake/ (fake validation images)")

        return True
    else:
        print("❌ 'real_vs_fake' folder not found after extraction!")
        return False

if __name__ == "__main__":
    setup_dataset()