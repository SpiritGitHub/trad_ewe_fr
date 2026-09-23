"""
Quick script to check what paths are in the dataset
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets import load_from_disk, Audio
import os

DATASET_PATH = "data/processed_dataset_stt"

print("Loading dataset...")
dataset = load_from_disk(DATASET_PATH)

# Disable audio decoding to check raw paths
dataset = dataset.cast_column("audio", Audio(decode=False))

print(f"\nDataset structure: {dataset}")
print(f"Train samples: {len(dataset['train'])}")

# Check first 5 samples
print("\n=== First 5 audio paths ===")
for i in range(min(5, len(dataset['train']))):
    sample = dataset['train'][i]
    audio = sample['audio']
    print(f"\nSample {i}:")
    print(f"  Type: {type(audio)}")
    if isinstance(audio, dict):
        path = audio.get('path', 'NO PATH KEY')
        print(f"  Path: {path}")
        print(f"  Exists: {os.path.exists(path) if isinstance(path, str) else 'N/A'}")
        print(f"  Is absolute: {os.path.isabs(path) if isinstance(path, str) else 'N/A'}")
    else:
        print(f"  Value: {audio}")
