import os
import csv
import argparse
from pathlib import Path

try:
    import soundfile as sf
except ImportError:
    sf = None
    print("Warning: 'soundfile' package is not installed. Audio inspection will fail. Please run: pip install soundfile")

from timit_phone_mapping import load_valid_csv_phones, normalize_timit_phone, TIMIT_SILENCE

def find_timit_data(data_dir):
    """
    Recursively finds all TIMIT audio and annotation files.
    Matches them by base name.
    """
    root_path = Path(data_dir)
    audio_files = list(root_path.rglob("*.[wW][aA][vV]"))
    
    # We will key everything by the stem of the file (e.g. 'sa1') and its parent directory
    # to avoid collisions across different speakers who might have the same utterance ID (like sa1).
    # Key = (parent_dir_path, stem)
    utterances = {}
    
    for audio_path in audio_files:
        unique_id, _, _ = extract_metadata_from_path(str(audio_path))
        utterances[unique_id] = {
            'audio_path': str(audio_path),
            'phn_path': None,
            'txt_path': None,
            'wrd_path': None
        }
        
    # Find PHN files
    phn_files = list(root_path.rglob("*.[pP][hH][nN]"))
    for phn_path in phn_files:
        unique_id, _, _ = extract_metadata_from_path(str(phn_path))
        if unique_id in utterances:
            utterances[unique_id]['phn_path'] = str(phn_path)
        else:
            # PHN without audio
            utterances[unique_id] = {
                'audio_path': None,
                'phn_path': str(phn_path),
                'txt_path': None,
                'wrd_path': None
            }
            
    # Find TXT files
    txt_files = list(root_path.rglob("*.[tT][xX][tT]"))
    for txt_path in txt_files:
        unique_id, _, _ = extract_metadata_from_path(str(txt_path))
        if unique_id in utterances:
            utterances[unique_id]['txt_path'] = str(txt_path)
            
    # Find WRD files
    wrd_files = list(root_path.rglob("*.[wW][rR][dD]"))
    for wrd_path in wrd_files:
        unique_id, _, _ = extract_metadata_from_path(str(wrd_path))
        if unique_id in utterances:
            utterances[unique_id]['wrd_path'] = str(wrd_path)
            
    return utterances

def parse_phn_file(phn_path):
    """
    Reads a TIMIT .PHN file.
    Returns a list of dicts: [{'start': int, 'end': int, 'phone': str}]
    And a simple list of original phones.
    """
    entries = []
    original_phones = []
    with open(phn_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                start = int(parts[0])
                end = int(parts[1])
                phone = parts[2].lower()
                entries.append({'start': start, 'end': end, 'phone': phone})
                original_phones.append(phone)
    return entries, original_phones

def parse_txt_file(txt_path):
    """Reads a TIMIT .TXT file and returns the transcript string."""
    if not txt_path or not os.path.exists(txt_path):
        return ""
    with open(txt_path, 'r', encoding='utf-8') as f:
        # Usually format: start_sample end_sample text...
        line = f.readline().strip()
        parts = line.split(maxsplit=2)
        if len(parts) >= 3:
            return parts[2]
        return line
        
def inspect_audio(audio_path):
    """Loads audio to determine sample rate and duration."""
    if sf is None:
        raise RuntimeError("soundfile is required for TIMIT audio inspection.\nInstall it using: pip install soundfile")
        
    info = sf.info(audio_path)
    sample_rate = info.samplerate
    num_samples = info.frames
    duration = info.duration
    return sample_rate, num_samples, duration

def extract_metadata_from_path(file_path):
    """
    Extracts speaker ID, split (TRAIN/TEST), and utterance ID from a standard TIMIT path.
    Example: .../TIMIT/TRAIN/DR1/FCJF0/SA1.WAV
    """
    path_obj = Path(file_path)
    parts = path_obj.parts
    
    # Try to find TRAIN or TEST in path
    split = "UNKNOWN"
    for p in parts:
        if p.upper() in ["TRAIN", "TEST"]:
            split = p.upper()
            break
            
    # Typically, parent dir is speaker ID (e.g. FCJF0)
    speaker_id = path_obj.parent.name
    utterance_id = path_obj.stem.lower()
    
    # Construct a unique ID: split_speaker_utterance
    unique_id = f"{split}_{speaker_id}_{utterance_id}"
    return unique_id, speaker_id, split

def main():
    parser = argparse.ArgumentParser(description="Preprocess TIMIT dataset")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the TIMIT dataset")
    parser.add_argument("--output_manifest", type=str, default="timit_manifest.csv", help="Path to output manifest")
    parser.add_argument("--csv_path", type=str, default="phonological_attributes_v12.csv", help="Path to phonological mapping CSV")
    args = parser.parse_args()
    
    print(f"Scanning for TIMIT data in: {args.data_dir}...")
    utterances = find_timit_data(args.data_dir)
    print(f"Found {len(utterances)} potential utterance groupings.")
    
    print("Loading valid CSV phones...")
    try:
        valid_csv_phones = load_valid_csv_phones(args.csv_path)
    except FileNotFoundError:
        print(f"Error: {args.csv_path} not found.")
        return
        
    processed_samples = []
    
    # Metrics
    metrics = {
        'total_audio': 0,
        'matched': 0,
        'missing_phn': 0,
        'train_count': 0,
        'test_count': 0,
        'q_occurrences': 0,
        'q_removed': 0,
        'silence_removed': 0,
        'valid_utterances': 0,
        'invalid_utterances': 0,
        'unresolved_phones': set()
    }
    
    for key, paths in utterances.items():
        if paths['audio_path']:
            metrics['total_audio'] += 1
            
        if not paths['audio_path'] or not paths['phn_path']:
            if paths['audio_path'] and not paths['phn_path']:
                metrics['missing_phn'] += 1
            continue
            
        metrics['matched'] += 1
        
        # Audio Metadata
        try:
            sample_rate, num_samples, duration = inspect_audio(paths['audio_path'])
        except Exception as e:
            print(f"Error reading audio {paths['audio_path']}: {e}")
            continue
            
        # Text
        text = parse_txt_file(paths['txt_path'])
        
        # Paths metadata
        unique_id, speaker_id, split = extract_metadata_from_path(paths['audio_path'])
        if split == "TRAIN":
            metrics['train_count'] += 1
        elif split == "TEST":
            metrics['test_count'] += 1
            
        # Phones
        phn_entries, original_phones = parse_phn_file(paths['phn_path'])
        
        normalized_phones = []
        removed_phones = []
        mapping_valid = True
        
        for p in original_phones:
            if p == 'q':
                metrics['q_occurrences'] += 1
                
            action, result = normalize_timit_phone(p, valid_csv_phones)
            
            if action == 'UNRESOLVED':
                mapping_valid = False
                metrics['unresolved_phones'].add(p)
            elif action == 'REMOVED':
                removed_phones.append(p)
                if p == 'q':
                    metrics['q_removed'] += 1
                elif p in TIMIT_SILENCE:
                    metrics['silence_removed'] += 1
            elif action in ['DIRECT', 'REDUCED', 'SILENCE']:
                normalized_phones.append(result)
                # Final validation against CSV just to be strictly safe
                if result not in valid_csv_phones:
                    mapping_valid = False
                    
        if mapping_valid:
            metrics['valid_utterances'] += 1
        else:
            metrics['invalid_utterances'] += 1
            
        sample = {
            'utterance_id': unique_id,
            'speaker_id': speaker_id,
            'split': split,
            'audio_path': paths['audio_path'],
            'text': text,
            'sample_rate': sample_rate,
            'duration': f"{duration:.3f}",
            'original_timit_phones': " ".join(original_phones),
            'normalized_phones': " ".join(normalized_phones),
            'original_phone_count': len(original_phones),
            'normalized_phone_count': len(normalized_phones),
            'mapping_valid': mapping_valid,
            'removed_phones': " ".join(removed_phones),
            'unresolved_phones': " ".join(list(metrics['unresolved_phones'])) if not mapping_valid else ""
        }
        processed_samples.append(sample)
        
    # Save manifest
    if len(processed_samples) > 0:
        fieldnames = [
            'utterance_id', 'speaker_id', 'split', 'audio_path', 'text',
            'sample_rate', 'duration', 'original_timit_phones', 'normalized_phones',
            'original_phone_count', 'normalized_phone_count', 'mapping_valid',
            'removed_phones', 'unresolved_phones'
        ]
        with open(args.output_manifest, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(processed_samples)
            
    print("\n===== TIMIT PREPROCESSING REPORT =====")
    print(f"Audio files: {metrics['total_audio']}")
    print(f"Matched utterances: {metrics['matched']}")
    print(f"Missing PHN files: {metrics['missing_phn']}")
    print(f"TRAIN utterances: {metrics['train_count']}")
    print(f"TEST utterances: {metrics['test_count']}")
    print(f"q occurrences: {metrics['q_occurrences']}")
    print(f"removed q occurrences: {metrics['q_removed']}")
    print(f"removed silence occurrences: {metrics['silence_removed']}")
    print(f"Valid normalized utterances: {metrics['valid_utterances']}")
    print(f"Invalid utterances: {metrics['invalid_utterances']}")
    
    if len(metrics['unresolved_phones']) > 0:
        print(f"UNRESOLVED PHONES DETECTED: {', '.join(list(metrics['unresolved_phones']))}")
        
    print(f"Saved manifest to: {args.output_manifest}")

if __name__ == "__main__":
    main()
