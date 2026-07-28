import os
import soundfile as sf
import numpy as np
import torch
from torch.utils.data import Dataset
import librosa

# Import existing target generation logic
from target_generation import generate_feature_targets, load_phoneme_mapping

# Standard mapping from TIMIT 61-phoneme set to ARPAbet 39-phoneme set.
# Excludes silence, closures, and pauses (e.g., h#, pau, epi, pcl, etc.) 
# because CTC alignment natively handles shared blank predictions during silent regions.
TIMIT_TO_ARPABET = {
    'iy': 'iy', 'ih': 'ih', 'eh': 'eh', 'ey': 'ey', 'ae': 'ae',
    'aa': 'aa', 'aw': 'aw', 'ay': 'ay', 'ah': 'ah', 'ao': 'ao',
    'oy': 'oy', 'ow': 'ow', 'uh': 'uh', 'uw': 'uw', 'ux': 'uw', 
    'er': 'er', 'ax': 'ah', 'ix': 'ih', 'axr': 'er', 'ax-h': 'ah',
    'p': 'p', 'b': 'b', 't': 't', 'd': 'd', 'k': 'k', 'g': 'g',
    'ch': 'ch', 'jh': 'jh', 'f': 'f', 'v': 'v', 'th': 'th', 'dh': 'dh',
    's': 's', 'z': 'z', 'sh': 'sh', 'zh': 'zh', 'hh': 'hh', 'hv': 'hh',
    'm': 'm', 'n': 'n', 'ng': 'ng', 'em': 'm', 'en': 'n', 'eng': 'ng',
    'nx': 'n', 'l': 'l', 'el': 'l', 'r': 'r', 'w': 'w', 'y': 'y',
    'dx': 'dx'
}

def detect_audio_format(file_path):
    """
    Reads the first 4 bytes of a file to determine if it is a NIST SPHERE file or a standard RIFF WAV.
    """
    try:
        with open(file_path, 'rb') as f:
            header = f.read(4)
        if header == b'NIST':
            return 'SPHERE'
        elif header == b'RIFF':
            return 'WAV'
        else:
            return 'UNKNOWN'
    except Exception as e:
        return 'ERROR'

class TimitDataset(Dataset):
    def __init__(self, root_dir, mapping, target_sample_rate=16000, max_items=None):
        """
        Initializes the TIMIT dataset.
        
        Args:
            root_dir (str): Path to the TIMIT split directory (e.g., /path/to/TIMIT/TRAIN).
            mapping (dict): The phonological feature mapping dictionary.
            target_sample_rate (int): Desired audio sampling rate (TIMIT is natively 16kHz).
            max_items (int): Optional limit for debugging/dry-runs.
        """
        self.root_dir = root_dir
        self.mapping = mapping
        self.target_sample_rate = target_sample_rate
        self.samples = self._gather_files()
        total_found = len(self.samples)
        
        if max_items is not None:
            self.samples = self.samples[:max_items]
            
        print(f"Initialized TimitDataset with {total_found} valid samples (limited to {len(self.samples)} for this run).")

    def _gather_files(self):
        """
        Recursively finds all pairs of .WAV and .PHN files in the TIMIT directory.
        """
        samples = []
        for dirpath, _, filenames in os.walk(self.root_dir):
            for file in filenames:
                if file.lower().endswith('.wav'):
                    wav_path = os.path.join(dirpath, file)
                    # TIMIT .PHN files usually have the exact same base name
                    phn_path = wav_path[:-4] + '.PHN'
                    # Handle lowercase extension just in case
                    if not os.path.exists(phn_path):
                        phn_path = wav_path[:-4] + '.phn'
                        
                    if os.path.exists(phn_path):
                        samples.append({
                            'wav': wav_path,
                            'phn': phn_path
                        })
        return samples

    def _parse_phn_file(self, phn_path):
        """
        Parses a TIMIT .PHN file, extracts the phonemes, drops silence tokens, 
        and maps them to the ARPAbet 39-phone set.
        """
        converted_phones = []
        with open(phn_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    phone = parts[2].lower()
                    # Map to ARPAbet if it's a valid speech phone.
                    # Silence tokens (h#, pau, epi, q, closures) will naturally be skipped
                    # because they are not in the TIMIT_TO_ARPABET dict.
                    if phone in TIMIT_TO_ARPABET:
                        converted_phones.append(TIMIT_TO_ARPABET[phone])
        return converted_phones

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 1. Parse and Map Phonemes
        converted_phones = self._parse_phn_file(sample['phn'])
        
        # 2. Generate 35 target feature arrays (using existing logic)
        # This yields a dict like {'alveolar': ['+', '-', ...], ...}
        targets_dict = generate_feature_targets(converted_phones, self.mapping)
        
        # 3. Load and Preprocess Audio
        wav_path = sample['wav']
        # Use soundfile, which natively handles both SPHERE and RIFF WAV headers.
        # Specify dtype='float32' to ensure PyTorch compatibility.
        audio_array, sr = sf.read(wav_path, dtype='float32')
        
        # Resample if necessary (TIMIT is usually 16000Hz, but just in case)
        if sr != self.target_sample_rate:
            audio_array = librosa.resample(audio_array, orig_sr=sr, target_sr=self.target_sample_rate)
            
        # Ensure single channel (mono)
        if len(audio_array.shape) > 1:
            audio_array = audio_array.mean(axis=1)
            
        # Return exact same dictionary structure expected by PhonologicalCollate
        return {
            "raw_audio": audio_array,
            "targets_dict": targets_dict,
            "target_len": len(converted_phones)
        }

# ==========================================
# VALIDATION / TEST BLOCK
# ==========================================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Test TIMIT Preprocessing")
    parser.add_argument("--timit_path", type=str, required=True, help="Path to a directory containing TIMIT .WAV and .PHN files")
    args = parser.parse_args()
    
    print("--- 1. Loading Mapping ---")
    mapping = load_phoneme_mapping("phonological_attributes_v12.csv")
    
    print(f"--- 2. Scanning TIMIT Directory: {args.timit_path} ---")
    dataset = TimitDataset(root_dir=args.timit_path, mapping=mapping, max_items=1)
    
    if len(dataset) == 0:
        print("No valid WAV/PHN pairs found in the specified directory.")
        exit(1)
        
    print("\n--- 3. Testing Single Sample ---")
    sample_file = dataset.samples[0]['wav']
    format_type = detect_audio_format(sample_file)
    print(f"File Path: {sample_file}")
    print(f"Detected Format: {format_type}")
    
    # Run through dataset getter
    data = dataset[0]
    audio_array = data["raw_audio"]
    targets_dict = data["targets_dict"]
    
    print(f"\n[Waveform]")
    print(f"Shape: {audio_array.shape}, Dtype: {audio_array.dtype}")
    
    print(f"\n[Phonemes]")
    # Read the original PHN to show what was dropped
    original_phn = []
    with open(dataset.samples[0]['phn'], 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                original_phn.append(parts[2])
    
    print(f"Original TIMIT: {original_phn}")
    print(f"Mapped ARPAbet: {dataset._parse_phn_file(dataset.samples[0]['phn'])}")
    print(f"Total active phonemes: {data['target_len']} (silences removed)")
    
    print(f"\n[Generated Targets (First 5 Features)]")
    features_to_print = list(targets_dict.keys())[:5]
    for feat in features_to_print:
        seq_str = " ".join(targets_dict[feat])
        print(f"  {feat:10s}: {seq_str}")
