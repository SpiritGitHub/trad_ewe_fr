import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from datasets import load_from_disk
import pyarrow as pa

print("Loading dataset...")
dataset = load_from_disk("data/processed_dataset_stt")

print("\n=== Dataset Structure ===")
print(f"Splits: {list(dataset.keys())}")
print(f"Train size: {len(dataset['train'])}")
print(f"Features: {dataset['train'].features}")

print("\n=== First 3 samples (direct arrow access) ===")
# Access Arrow table directly to avoid decoding
train_table = dataset['train'].data
for i in range(min(3, len(train_table))):
    audio_path = train_table['audio_path'][i].as_py()
    sentence = train_table['sentence'][i].as_py()
    
    print(f"\n--- Sample {i} ---")
    print(f"Audio path type: {type(audio_path)}")
    print(f"Audio path: {audio_path}")
    import os
    print(f"File exists: {os.path.exists(audio_path)}")
    print(f"Sentence: {sentence[:80]}...")
