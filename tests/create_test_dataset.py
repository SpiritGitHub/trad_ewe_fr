"""
Create a small test dataset with just 100 samples to validate the training pipeline
"""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets import Dataset, Audio, DatasetDict
import glob

def create_test_dataset():
    print("Creating small test dataset...")
    
    audio_paths = []
    transcriptions = []
    
    # Get just first 150 files from ewe2 to have enough for train/dev/test splits
    ewe2_dir = "data/ewe2"
    count = 0
    max_files = 150
    
    if os.path.exists(ewe2_dir):
        for root, dirs, files in os.walk(ewe2_dir):
            for file in files:
                if count >= max_files:
                    break
                    
                if file.endswith(".flac"):
                    base_name = os.path.splitext(file)[0]
                    txt_path = os.path.join(root, base_name + ".txt")
                    
                    if os.path.exists(txt_path):
                        try:
                            with open(txt_path, "r", encoding="utf-8") as f:
                                text = f.read().strip()
                                if text:
                                    # Use ABSOLUTE path
                                    audio_full_path = os.path.abspath(os.path.join(root, file))
                                    audio_paths.append(audio_full_path)
                                    transcriptions.append(text)
                                    count += 1
                        except Exception as e:
                            print(f"Error reading {txt_path}: {e}")
            
            if count >= max_files:
                break
    
    print(f"Found {len(audio_paths)} valid samples")
    
    if audio_paths:
        # Create dataset
        import pandas as pd
        df_stt = pd.DataFrame({"audio": audio_paths, "sentence": transcriptions})
        dataset_stt = Dataset.from_pandas(df_stt)
        dataset_stt = dataset_stt.cast_column("audio", Audio(sampling_rate=16000))
        
        # Split: 60% train, 20% dev, 20% test
        train_testvalid = dataset_stt.train_test_split(test_size=0.4, seed=42)
        test_valid = train_testvalid['test'].train_test_split(test_size=0.5, seed=42)
        
        final_dataset_stt = DatasetDict({
            'train': train_testvalid['train'],
            'dev': test_valid['train'],
            'test': test_valid['test']
        })
        
        save_path_stt = "data/processed_dataset_stt_test"
        print(f"Saving test dataset to {save_path_stt}...")
        print(f"  Train: {len(final_dataset_stt['train'])} samples")
        print(f"  Dev: {len(final_dataset_stt['dev'])} samples")
        print(f"  Test: {len(final_dataset_stt['test'])} samples")
        
        final_dataset_stt.save_to_disk(save_path_stt)
        print("Done!")
    else:
        print("ERROR: No valid samples found!")

if __name__ == "__main__":
    create_test_dataset()
