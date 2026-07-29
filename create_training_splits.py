import pandas as pd
import random
import argparse
from target_generation import FEATURE_GROUPS

def set_seed(seed=42):
    random.seed(seed)

def check_columns(dfs, dataset_names, required_features):
    """Verify that all datasets contain the required phonological feature columns."""
    for df, name in zip(dfs, dataset_names):
        missing = [f for f in required_features if f not in df.columns]
        if missing:
            raise ValueError(f"Dataset {name} is missing required feature columns: {missing}")

def split_by_speaker(df, val_ratio=0.1):
    """Splits a dataframe by speaker_id."""
    speakers = sorted(df['speaker_id'].unique().tolist())
    random.shuffle(speakers)
    num_val = max(1, int(len(speakers) * val_ratio))
    val_speakers = set(speakers[:num_val])
    train_speakers = set(speakers[num_val:])
    
    val_df = df[df['speaker_id'].isin(val_speakers)].copy()
    train_df = df[df['speaker_id'].isin(train_speakers)].copy()
    
    return train_df, val_df, train_speakers, val_speakers

def main():
    set_seed(42)
    
    # Paths
    timit_path = 'timit_features.csv'
    libri_path = 'librispeech_dev_clean_features.csv'
    l2arctic_path = 'l2arctic_features.csv'
    
    print("Loading datasets...")
    try:
        timit_df = pd.read_csv(timit_path)
        libri_df = pd.read_csv(libri_path)
        l2arctic_df = pd.read_csv(l2arctic_path)
    except FileNotFoundError as e:
        print(f"Error loading dataset: {e}")
        print("Please ensure all feature CSVs are available before running the split.")
        return
        
    timit_df['source_dataset'] = 'timit'
    libri_df['source_dataset'] = 'librispeech'
    l2arctic_df['source_dataset'] = 'l2arctic'
    
    # Verify exact 35 feature columns exist across all datasets
    check_columns([timit_df, libri_df, l2arctic_df], ['timit', 'librispeech', 'l2arctic'], FEATURE_GROUPS)
    
    print("Splitting TIMIT...")
    timit_train_full = timit_df[timit_df['split'] == 'TRAIN'].copy()
    timit_test = timit_df[timit_df['split'] == 'TEST'].copy()
    
    timit_train, timit_val, timit_train_spk, timit_val_spk = split_by_speaker(timit_train_full, val_ratio=0.1)
    timit_test_spk = set(timit_test['speaker_id'].unique())
    
    print("Splitting LibriSpeech...")
    libri_train, libri_val, libri_train_spk, libri_val_spk = split_by_speaker(libri_df, val_ratio=0.1)
    
    print("Splitting L2-ARCTIC...")
    l2arctic_train, l2arctic_val, l2arctic_train_spk, l2arctic_val_spk = split_by_speaker(l2arctic_df, val_ratio=0.1)
    
    # Required columns for the final manifest
    base_cols = ['utterance_id', 'audio_path', 'speaker_id', 'source_dataset']
    final_cols = base_cols + FEATURE_GROUPS
    
    print("Concatenating partitions...")
    combined_train = pd.concat([
        timit_train[final_cols],
        libri_train[final_cols],
        l2arctic_train[final_cols]
    ], ignore_index=True)
    
    combined_val = pd.concat([
        timit_val[final_cols],
        libri_val[final_cols],
        l2arctic_val[final_cols]
    ], ignore_index=True)
    
    timit_test_final = timit_test[final_cols].copy()
    
    # ==================================================
    # STRICT LEAKAGE VALIDATION
    # ==================================================
    print("Running strict leakage validation...")
    
    # 1. No TIMIT training speaker occurs in TIMIT validation
    assert len(timit_train_spk.intersection(timit_val_spk)) == 0, "Leakage: TIMIT train/val speakers overlap!"
    
    # 2. No TIMIT official TEST speaker occurs in TIMIT train or validation
    assert len(timit_test_spk.intersection(timit_train_spk)) == 0, "Leakage: TIMIT test speaker in train!"
    assert len(timit_test_spk.intersection(timit_val_spk)) == 0, "Leakage: TIMIT test speaker in val!"
    
    # 3. No LibriSpeech training speaker occurs in validation
    assert len(libri_train_spk.intersection(libri_val_spk)) == 0, "Leakage: LibriSpeech train/val speakers overlap!"
    
    # 4. No L2-ARCTIC training speaker occurs in validation
    assert len(l2arctic_train_spk.intersection(l2arctic_val_spk)) == 0, "Leakage: L2-ARCTIC train/val speakers overlap!"
    
    # 5. No utterance_id collision globally using (source_dataset, utterance_id)
    train_uids = set(zip(combined_train['source_dataset'], combined_train['utterance_id']))
    val_uids = set(zip(combined_val['source_dataset'], combined_val['utterance_id']))
    assert len(train_uids.intersection(val_uids)) == 0, "Leakage: Utterance overlaps between combined train and val!"
    
    print("Writing output CSVs...")
    combined_train.to_csv('combined_train.csv', index=False)
    combined_val.to_csv('combined_val.csv', index=False)
    timit_test_final.to_csv('timit_test.csv', index=False)
    
    # ==================================================
    # FINAL REPORT
    # ==================================================
    print("\n===== TRAINING SPLIT REPORT =====")
    
    print("\nTIMIT:")
    print(f"Train utterances: {len(timit_train)}")
    print(f"Validation utterances: {len(timit_val)}")
    print(f"Test utterances: {len(timit_test)}")
    print(f"Train speakers: {len(timit_train_spk)}")
    print(f"Validation speakers: {len(timit_val_spk)}")
    print(f"Test speakers: {len(timit_test_spk)}")
    
    print("\nLibriSpeech:")
    print(f"Train utterances: {len(libri_train)}")
    print(f"Validation utterances: {len(libri_val)}")
    print(f"Train speakers: {len(libri_train_spk)}")
    print(f"Validation speakers: {len(libri_val_spk)}")
    
    print("\nL2-ARCTIC:")
    print(f"Train utterances: {len(l2arctic_train)}")
    print(f"Validation utterances: {len(l2arctic_val)}")
    print(f"Train speakers: {len(l2arctic_train_spk)}")
    print(f"Validation speakers: {len(l2arctic_val_spk)}")
    
    print("\nCombined:")
    print(f"Training utterances: {len(combined_train)}")
    print(f"Validation utterances: {len(combined_val)}")
    
    print("\nSpeaker leakage checks: PASSED")
    print("Utterance leakage checks: PASSED")
    print("TIMIT TEST isolation: PASSED")
    
    print("\n===== VALIDATION SPEAKERS SELECTED =====")
    print(f"TIMIT Validation Speakers ({len(timit_val_spk)}):\n{sorted(list(timit_val_spk))}")
    print(f"\nLibriSpeech Validation Speakers ({len(libri_val_spk)}):\n{sorted(list(libri_val_spk))}")
    print(f"\nL2-ARCTIC Validation Speakers ({len(l2arctic_val_spk)}):\n{sorted(list(l2arctic_val_spk))}")

if __name__ == "__main__":
    main()
