import csv
import torch
import torchaudio.functional as F
from torch.utils.data import Dataset
import soundfile as sf
import os
from target_generation import FEATURE_GROUPS

class SpeechDataset(Dataset):
    """
    A PyTorch Dataset for loading audio and phonological feature targets.
    Reads from a preprocessed manifest CSV.
    """
    def __init__(self, manifest_path):
        super().__init__()
        self.manifest_path = manifest_path
        self.samples = []
        
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
            
        with open(manifest_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            # Verify required columns exist
            required_cols = ['audio_path', 'utterance_id'] + FEATURE_GROUPS
            for col in required_cols:
                if col not in reader.fieldnames:
                    raise ValueError(f"Manifest missing required column: {col}")
                    
            for row in reader:
                # Validation checks before adding to dataset
                if not os.path.exists(row['audio_path']):
                    print(f"Warning: Audio file missing: {row['audio_path']}. Skipping.")
                    continue
                    
                # Collect targets
                targets = {}
                is_valid = True
                expected_len = None
                
                for feat in FEATURE_GROUPS:
                    seq_str = row[feat].strip()
                    if not seq_str:
                        print(f"Warning: Empty target sequence for {feat} in {row['utterance_id']}. Skipping.")
                        is_valid = False
                        break
                        
                    seq = seq_str.split()
                    
                    if expected_len is None:
                        expected_len = len(seq)
                    elif len(seq) != expected_len:
                        print(f"Warning: Mismatched target lengths in {row['utterance_id']}. Skipping.")
                        is_valid = False
                        break
                        
                    if '0' in seq:
                        print(f"Warning: Unsupported neutral state '0' in {feat} for {row['utterance_id']}. Skipping.")
                        is_valid = False
                        break
                        
                    targets[feat] = seq
                    
                if is_valid:
                    self.samples.append({
                        'utterance_id': row['utterance_id'],
                        'audio_path': row['audio_path'],
                        'targets': targets
                    })
                    
        print(f"Loaded {len(self.samples)} valid samples from {manifest_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        audio_path = sample['audio_path']
        
        # Load audio using soundfile (returns float64 by default, cast to float32)
        waveform, sample_rate = sf.read(audio_path, dtype='float32')
        
        # If stereo, take first channel
        if len(waveform.shape) > 1:
            waveform = waveform[:, 0]
            
        if sample_rate != 16000:
            waveform_tensor = torch.from_numpy(waveform)
            waveform_tensor = F.resample(waveform_tensor, orig_freq=sample_rate, new_freq=16000)
            waveform = waveform_tensor.numpy()
            
        return {
            'utterance_id': sample['utterance_id'],
            'audio': waveform,
            'targets': sample['targets']
        }

class SpeechCollateFn:
    """
    Collate function to handle variable-length audio and format target dictionary.
    """
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        audios = [item['audio'] for item in batch]
        utterance_ids = [item['utterance_id'] for item in batch]
        
        # Use Wav2Vec2Processor for padding audio
        processed = self.processor(
            audios, 
            sampling_rate=16000, 
            return_tensors="pt", 
            padding=True
        )
        
        input_values = processed.input_values
        attention_mask = processed.attention_mask if 'attention_mask' in processed else None
        
        # Build batched target dictionary
        batched_targets = {}
        for feat in FEATURE_GROUPS:
            batched_targets[feat] = [item['targets'][feat] for item in batch]
            assert len(batched_targets[feat]) == len(batch), f"Target batch size mismatch for feature {feat}"
            
        return {
            'input_values': input_values,
            'attention_mask': attention_mask,
            'target_dict': batched_targets,
            'utterance_ids': utterance_ids
        }
