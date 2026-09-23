"""
Debug script to inspect the STT dataset structure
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

print(f"\nDataset structure: {dataset}")
print(f"\nTrain set size: {len(dataset['train'])}")
print(f"Dev set size: {len(dataset['dev'])}")
print(f"Test set size: {len(dataset['test'])}")

print("\n=== Inspecting first 3 samples ===")
for i in range(min(3, len(dataset['train']))):
    sample = dataset['train'][i]
    print(f"\nSample {i}:")
    print(f"  Audio: {sample['audio']}")
    print(f"  Sentence: {sample['sentence'][:50]}..." if len(sample['sentence']) > 50 else f"  Sentence: {sample['sentence']}")
    
    # Check if file exists
    if isinstance(sample['audio'], dict) and 'path' in sample['audio']:
        path = sample['audio']['path']
        exists = os.path.exists(path)
        print(f"  File exists: {exists}")
        if exists:
            size = os.path.getsize(path)
            print(f"  File size: {size} bytes")
        else:
            print(f"  Expected path: {path}")

print("\n=== Checking for corrupted files (first 100) ===")
corrupted = 0
valid = 0
for i in range(min(100, len(dataset['train']))):
    sample = dataset['train'][i]
    if isinstance(sample['audio'], dict) and 'path' in sample['audio']:
        path = sample['audio']['path']
        if not os.path.exists(path):
            corrupted += 1
            if corrupted <= 5:  # Only print first 5
                print(f"  Missing: {path}")
        else:
            valid += 1

print(f"\nIn first 100 samples: {valid} valid, {corrupted} missing")
