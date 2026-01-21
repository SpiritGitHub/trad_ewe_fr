import os
import pandas as pd
from datasets import Dataset, Audio, DatasetDict
import glob

def prepare_dataset():
    # --- 1. STT Dataset Preparation (Ewe Audio -> Text) ---
    print("--- Processing STT Data ---")
    audio_paths = []
    transcriptions = []

    # 1.1 Process data/Ewe (Excel + Audio)
    excel_path = "data/Ewe/selected transcribed audios.xlsx"
    audio_dir_ewe = "data/Ewe/audios"
    
    if os.path.exists(excel_path):
        print(f"Processing {excel_path}...")
        try:
            df = pd.read_excel(excel_path)
            if 'Full Filename' in df.columns and 'Transcription' in df.columns:
                for index, row in df.iterrows():
                    filename = row['Full Filename']
                    text = row['Transcription']
                    
                    if pd.isna(filename) or pd.isna(text):
                        continue
                        
                    file_path = os.path.join(audio_dir_ewe, str(filename))
                    if os.path.exists(file_path):
                        audio_paths.append(file_path)
                        transcriptions.append(str(text))
            else:
                print("Warning: Required columns not found in Excel.")
        except Exception as e:
            print(f"Error processing Excel: {e}")

    # 1.2 Process data/ewe2 (Recursive folders)
    ewe2_dir = "data/ewe2"
    if os.path.exists(ewe2_dir):
        print(f"Processing {ewe2_dir}...")
        for root, dirs, files in os.walk(ewe2_dir):
            for file in files:
                if file.endswith(".flac") or file.endswith(".mp3"):
                    base_name = os.path.splitext(file)[0]
                    txt_path = os.path.join(root, base_name + ".txt")
                    
                    if os.path.exists(txt_path):
                        try:
                            with open(txt_path, "r", encoding="utf-8") as f:
                                text = f.read().strip()
                                if text:
                                    audio_paths.append(os.path.join(root, file))
                                    transcriptions.append(text)
                        except Exception as e:
                            print(f"Error reading {txt_path}: {e}")

    print(f"Total STT samples found: {len(audio_paths)}")

    if audio_paths:
        df_stt = pd.DataFrame({"audio": audio_paths, "sentence": transcriptions})
        dataset_stt = Dataset.from_pandas(df_stt)
        dataset_stt = dataset_stt.cast_column("audio", Audio(sampling_rate=16000))
        
        # Split STT
        train_testvalid = dataset_stt.train_test_split(test_size=0.2, seed=42)
        test_valid = train_testvalid['test'].train_test_split(test_size=0.5, seed=42)
        
        final_dataset_stt = DatasetDict({
            'train': train_testvalid['train'],
            'dev': test_valid['train'],
            'test': test_valid['test']
        })

        save_path_stt = "data/processed_dataset_stt"
        print(f"Saving STT dataset to {save_path_stt}...")
        final_dataset_stt.save_to_disk(save_path_stt)
    else:
        print("No STT data found.")

    # --- 2. Translation Dataset Preparation (Ewe Text <-> French Text) ---
    print("\n--- Processing Translation Data ---")
    manifest_path = "data/manifest_ewe_fr_bitext.tsv"
    
    if os.path.exists(manifest_path):
        print(f"Processing {manifest_path}...")
        try:
            # Read TSV. Assuming columns: split, source, ee, fr based on inspection
            # Inspection showed: split, source, ee, fr
            df_trans = pd.read_csv(manifest_path, sep='\t', on_bad_lines='skip')
            
            # Filter for relevant columns
            if 'ee' in df_trans.columns and 'fr' in df_trans.columns:
                # Rename for clarity if needed, or keep as is.
                # HuggingFace translation models usually expect 'translation' column with {'src': ..., 'tgt': ...}
                # But for now let's just save it as a dataset with 'ewe' and 'french' columns
                
                # We can also respect the 'split' column if it exists
                if 'split' in df_trans.columns:
                    # Create DatasetDict based on split column
                    unique_splits = df_trans['split'].unique()
                    datasets = {}
                    for split in unique_splits:
                        # Map manifest splits to standard names if needed (e.g., 'dev' -> 'validation')
                        split_name = split
                        if split == 'dev': split_name = 'validation'
                        
                        df_split = df_trans[df_trans['split'] == split]
                        datasets[split_name] = Dataset.from_pandas(df_split[['ee', 'fr']])
                    
                    final_dataset_trans = DatasetDict(datasets)
                else:
                    # No split column, do manual split
                    dataset_trans = Dataset.from_pandas(df_trans[['ee', 'fr']])
                    train_testvalid = dataset_trans.train_test_split(test_size=0.2, seed=42)
                    test_valid = train_testvalid['test'].train_test_split(test_size=0.5, seed=42)
                    final_dataset_trans = DatasetDict({
                        'train': train_testvalid['train'],
                        'validation': test_valid['train'],
                        'test': test_valid['test']
                    })
                
                save_path_trans = "data/processed_dataset_translation"
                print(f"Saving Translation dataset to {save_path_trans}...")
                final_dataset_trans.save_to_disk(save_path_trans)
                
            else:
                print("Warning: Required columns 'ee' and 'fr' not found in manifest.")
                
        except Exception as e:
            print(f"Error processing Translation manifest: {e}")
    else:
        print(f"Warning: {manifest_path} not found.")

    print("Done.")

if __name__ == "__main__":
    prepare_dataset()
