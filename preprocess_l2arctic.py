import os
import csv
import argparse
import re
from pathlib import Path

try:
    import soundfile as sf
except ImportError:
    sf = None
    print("Warning: 'soundfile' package is not installed. Audio inspection will fail. Please run: pip install soundfile")

from textgrid_utils import parse_textgrid_tier
from analyze_l2arctic_phones import L2ARCTIC_SILENCE

def extract_metadata_from_path(file_path):
    """
    Extracts speaker ID and file stem.
    Example path: .../YDCK/wav/arctic_b0323.wav
    stem = arctic_b0323
    speaker = YDCK
    """
    path_obj = Path(file_path)
    stem = path_obj.stem
    # The parent is usually 'wav' or 'textgrid'. The parent of that is the speaker ID.
    speaker_id = path_obj.parent.parent.name
    unique_id = f"{speaker_id}_{stem}"
    return unique_id, speaker_id, stem

def find_and_pair_data(data_dir):
    root_path = Path(data_dir)
    wav_files = list(root_path.rglob("*.wav"))
    all_tg_files = list(root_path.rglob("*.TextGrid"))
    
    tg_files = []
    annotation_textgrids = 0
    for tg in all_tg_files:
        if tg.parent.name == 'textgrid':
            tg_files.append(tg)
        elif tg.parent.name == 'annotation':
            annotation_textgrids += 1
    
    utterances = {}
    
    for wav_path in wav_files:
        uid, speaker_id, stem = extract_metadata_from_path(wav_path)
        utterances[uid] = {
            'speaker_id': speaker_id,
            'stem': stem,
            'wav_path': str(wav_path),
            'tg_path': None
        }
        
    for tg_path in tg_files:
        uid, speaker_id, stem = extract_metadata_from_path(tg_path)
        if uid in utterances:
            utterances[uid]['tg_path'] = str(tg_path)
        else:
            utterances[uid] = {
                'speaker_id': speaker_id,
                'stem': stem,
                'wav_path': None,
                'tg_path': str(tg_path)
            }
            
    return utterances, annotation_textgrids

def load_valid_csv_phones(csv_path):
    valid_phones = set()
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            valid_phones.add(row['Phone'])
    return valid_phones

def main():
    parser = argparse.ArgumentParser(description="Preprocess L2-ARCTIC dataset")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the L2-ARCTIC dataset root")
    parser.add_argument("--output_manifest", type=str, default="l2arctic_manifest.csv", help="Output manifest CSV path")
    parser.add_argument("--csv_path", type=str, default="phonological_attributes_v12.csv", help="Path to mapping CSV")
    args = parser.parse_args()
    
    print(f"Scanning for L2-ARCTIC data in: {args.data_dir}...")
    utterances, annotation_textgrids = find_and_pair_data(args.data_dir)
    print(f"Found {len(utterances)} total potential utterances.")
    
    try:
        valid_csv_phones = load_valid_csv_phones(args.csv_path)
    except FileNotFoundError:
        print(f"Error: {args.csv_path} not found.")
        return
        
    processed_samples = []
    
    metrics = {
        'total_audio': 0,
        'total_textgrids': 0,
        'annotation_textgrids_ignored': annotation_textgrids,
        'matched': 0,
        'missing_tg': 0,
        'missing_wav': 0,
        'missing_phones_tier': 0,
        'total_phones': 0,
        'silence_removed': 0,
        'unknown_phones': 0,
        'valid_utterances': 0,
        'invalid_utterances': 0,
        'unexpected_sr': 0,
        'speakers': set()
    }
    
    for uid, paths in utterances.items():
        if paths['wav_path']: metrics['total_audio'] += 1
        if paths['tg_path']: metrics['total_textgrids'] += 1
        
        if not paths['wav_path']:
            metrics['missing_wav'] += 1
            continue
        if not paths['tg_path']:
            metrics['missing_tg'] += 1
            continue
            
        metrics['matched'] += 1
        metrics['speakers'].add(paths['speaker_id'])
        
        # Check audio metadata
        try:
            if sf is None:
                raise RuntimeError("soundfile missing")
            info = sf.info(paths['wav_path'])
            sample_rate = info.samplerate
            duration = info.duration
            if sample_rate != 16000:
                metrics['unexpected_sr'] += 1
        except Exception as e:
            print(f"Error reading audio {paths['wav_path']}: {e}")
            continue
            
        # Parse TextGrid
        intervals = parse_textgrid_tier(paths['tg_path'], target_tier="phones")
        if not intervals:
            metrics['missing_phones_tier'] += 1
            continue
            
        raw_phones = []
        normalized_phones = []
        mapping_valid = True
        has_unknown = False
        
        for interval in intervals:
            metrics['total_phones'] += 1
            raw_p = interval['text']
            raw_phones.append(raw_p)
            
            norm_p = re.sub(r'\d+', '', raw_p).lower()
            
            if norm_p in L2ARCTIC_SILENCE:
                metrics['silence_removed'] += 1
            elif norm_p in valid_csv_phones:
                normalized_phones.append(norm_p)
            else:
                metrics['unknown_phones'] += 1
                mapping_valid = False
                has_unknown = True
                
        if mapping_valid:
            metrics['valid_utterances'] += 1
        else:
            metrics['invalid_utterances'] += 1
            
        sample = {
            'utterance_id': uid,
            'speaker_id': paths['speaker_id'],
            'audio_path': paths['wav_path'],
            'textgrid_path': paths['tg_path'],
            'sample_rate': sample_rate,
            'duration': f"{duration:.3f}",
            'raw_phones': " ".join(raw_phones),
            'normalized_phones': " ".join(normalized_phones),
            'mapping_valid': mapping_valid,
            'removed_silence_count': metrics['silence_removed'],
            'unknown_phones': "Yes" if has_unknown else "No"
        }
        processed_samples.append(sample)
        
    # Save manifest
    if processed_samples:
        fieldnames = [
            'utterance_id', 'speaker_id', 'audio_path', 'textgrid_path',
            'sample_rate', 'duration', 'raw_phones', 'normalized_phones',
            'mapping_valid', 'removed_silence_count', 'unknown_phones'
        ]
        with open(args.output_manifest, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(processed_samples)
            
    print("\n===== L2-ARCTIC PREPROCESSING REPORT =====")
    print(f"Audio files found: {metrics['total_audio']}")
    print(f"Canonical TextGrid files: {metrics['total_textgrids']}")
    print(f"Annotation TextGrid files ignored for target generation: {metrics['annotation_textgrids_ignored']}")
    print(f"Matched WAV/TextGrid pairs: {metrics['matched']}")
    print(f"Missing TextGrids: {metrics['missing_tg']}")
    print(f"Missing WAV files: {metrics['missing_wav']}")
    print(f"TextGrids missing phones tier: {metrics['missing_phones_tier']}")
    print(f"Total phone labels: {metrics['total_phones']}")
    print(f"Removed silence/non-speech labels: {metrics['silence_removed']}")
    print(f"Unknown phone occurrences: {metrics['unknown_phones']}")
    print(f"Valid normalized utterances: {metrics['valid_utterances']}")
    print(f"Invalid utterances: {metrics['invalid_utterances']}")
    print(f"Unexpected sample rates: {metrics['unexpected_sr']}")
    print(f"Total distinct speakers: {len(metrics['speakers'])}")
    print(f"Output manifest: {args.output_manifest}")

if __name__ == "__main__":
    main()
