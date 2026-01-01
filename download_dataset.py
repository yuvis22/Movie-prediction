#!/usr/bin/env python3
"""
Download MovieLens dataset script.
This script downloads the ml-latest-small dataset for the recommendation system.
"""

import urllib.request
import zipfile
import os
from pathlib import Path

def download_dataset():
    """Download and extract the MovieLens dataset."""
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    zip_path = data_dir / "ml-latest-small.zip"
    extract_path = data_dir / "ml-latest-small"
    
    url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
    
    print("📥 Downloading MovieLens dataset (ml-latest-small)...")
    print(f"   URL: {url}")
    print(f"   Destination: {zip_path}")
    print("   This may take a few minutes...\n")
    
    try:
        # Download with progress
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(downloaded * 100 / total_size, 100)
            bar_length = 40
            filled = int(bar_length * downloaded / total_size)
            bar = '=' * filled + '-' * (bar_length - filled)
            print(f'\r   [{bar}] {percent:.1f}%', end='', flush=True)
        
        urllib.request.urlretrieve(url, zip_path, show_progress)
        print("\n✅ Download complete!")
        
        # Extract
        print(f"\n📦 Extracting to {extract_path}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        
        print("✅ Extraction complete!")
        
        # Verify files
        required_files = ['movies.csv', 'ratings.csv']
        for file in required_files:
            file_path = extract_path / file
            if file_path.exists():
                print(f"✅ Found {file}")
            else:
                print(f"⚠️  Warning: {file} not found")
        
        # Clean up zip file
        if zip_path.exists():
            zip_path.unlink()
            print(f"\n🗑️  Removed {zip_path}")
        
        print("\n🎉 Dataset ready! You can now run the application.")
        
    except urllib.error.URLError as e:
        print(f"\n❌ Download failed: {e}")
        print("\n💡 Alternative: Download manually from:")
        print("   https://grouplens.org/datasets/movielens/")
        print("   Then extract ml-latest-small.zip to data/ml-latest-small/")
        return False
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return False
    
    return True

if __name__ == "__main__":
    download_dataset()

