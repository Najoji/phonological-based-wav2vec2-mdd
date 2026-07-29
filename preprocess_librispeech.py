import os
import glob
import csv
import argparse
from pathlib import Path

try:
    import soundfile as sf
except ImportError:
    sf = None
    print("Warning: 'soundfile' package is not installed. Audio inspection will be mocked or fail if required. Please run: pip install soundfile")

def find_librispeech_data(root_dir):
    """
    Recursively finds all .flac and .wav files in the given directory.
    Finds transcripts from either standard .trans.txt files or a single parent-level split transcript.
    """
    root_path = Path(root_dir)
    audio_files = list(root_path.rglob("*.flac")) + list(root_path.rglob("*.wav"))
    
    transcript_files = list(root_path.rglob("*.trans.txt"))
    transcript_msg = ""
    
    if len(transcript_files) > 0:
        transcript_msg = "Detected standard LibriSpeech .trans.txt files"
    else:
        # Check for IIITH server layout (e.g. dev-clean_transcript.txt in parent dir)
        split_name = root_path.name
        parent_transcript = root_path.parent / f"{split_name}_transcript.txt"
        if parent_transcript.exists():
            transcript_files.append(parent_transcript)
            transcript_msg = f"Detected IIITH split transcript:\n{parent_transcript}"
        else:
            transcript_msg = "No transcript files found."
            
    return audio_files, transcript_files, transcript_msg

def parse_transcripts(transcript_files):
    """
    Reads all transcript files and extracts the utterance ID and text.
    Returns a dictionary mapping utterance_id to text.
    """
    transcripts = {}
    malformed_lines = 0
    
    for t_file in transcript_files:
        with open(t_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split(maxsplit=1)
                if len(parts) == 2:
                    utt_id, text = parts
                    transcripts[utt_id] = text
                elif len(parts) > 0: # Check for non-empty lines without text
                    malformed_lines += 1
    return transcripts, malformed_lines

def inspect_audio(audio_path):
    """
    Loads the audio file to determine sample rate, number of samples, and duration.
    """
    if sf is None:
        raise RuntimeError("soundfile is required for LibriSpeech audio inspection.\nInstall it using: pip install soundfile")
        
    info = sf.info(audio_path)
    sample_rate = info.samplerate
    num_samples = info.frames
    duration = info.duration
    return sample_rate, num_samples, duration

def match_and_validate(audio_files, transcripts):
    """
    Matches audio files to transcripts based on the utterance ID.
    Performs validation checks for missing files and unexpected sample rates.
    """
    matched_samples = []
    missing_transcripts = 0
    unexpected_sample_rates = 0
    
    # Track which transcripts were matched
    matched_utt_ids = set()
    
    for audio_path in audio_files:
        utt_id = audio_path.stem  # e.g. 2277-149896-0000
        
        if utt_id in transcripts:
            text = transcripts[utt_id]
            matched_utt_ids.add(utt_id)
            
            # Extract speaker and chapter IDs from utterance ID
            parts = utt_id.split('-')
            if len(parts) >= 2:
                speaker_id = parts[0]
                chapter_id = parts[1]
            else:
                speaker_id = "unknown"
                chapter_id = "unknown"
                
            sample_rate, num_samples, duration = inspect_audio(audio_path)
            
            if sample_rate != 16000:
                unexpected_sample_rates += 1
                
            matched_samples.append({
                "utterance_id": utt_id,
                "speaker_id": speaker_id,
                "chapter_id": chapter_id,
                "audio_path": str(audio_path),
                "text": text,
                "sample_rate": sample_rate,
                "duration": duration
            })
        else:
            missing_transcripts += 1
            
    # Calculate missing audio files (transcripts that have no corresponding audio)
    missing_audio = len(transcripts) - len(matched_utt_ids)
    
    return matched_samples, missing_transcripts, missing_audio, unexpected_sample_rates

def save_manifest(samples, output_path="librispeech_dev_clean_manifest.csv"):
    """
    Saves the matched samples metadata to a CSV file.
    """
    fieldnames = ["utterance_id", "speaker_id", "chapter_id", "audio_path", "text", "sample_rate", "duration"]
    
    with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            writer.writerow(sample)

def main():
    parser = argparse.ArgumentParser(description="Preprocess LibriSpeech dev-clean dataset")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the LibriSpeech/dev-clean/ folder")
    parser.add_argument("--output_manifest", type=str, default="librispeech_dev_clean_manifest.csv", help="Path to save the output CSV manifest")
    
    args = parser.parse_args()
    
    print(f"Searching for data in: {args.data_dir}...")
    audio_files, transcript_files, transcript_msg = find_librispeech_data(args.data_dir)
    print(transcript_msg)
    print(f"Found {len(audio_files)} audio files and {len(transcript_files)} transcript files.")
    
    print("Parsing transcripts...")
    transcripts, malformed_lines = parse_transcripts(transcript_files)
    print(f"Parsed {len(transcripts)} transcript entries (Malformed lines: {malformed_lines}).")
    
    print("Matching audio with transcripts and inspecting audio files...")
    matched_samples, missing_transcripts, missing_audio, unexpected_sr = match_and_validate(audio_files, transcripts)
    
    print("\n--- VALIDATION SUMMARY ---")
    print(transcript_msg)
    print(f"Total audio files: {len(audio_files)}")
    print(f"Total transcript entries: {len(transcripts)}")
    print(f"Successfully matched samples: {len(matched_samples)}")
    print(f"Missing transcripts: {missing_transcripts}")
    print(f"Missing audio: {missing_audio}")
    print(f"Unexpected sample rates: {unexpected_sr}")
    print("--------------------------\n")
    
    if len(matched_samples) > 0:
        print("--- FIRST 5 EXAMPLES ---")
        for i, sample in enumerate(matched_samples[:5]):
            print(f"--------------------------------")
            print(f"Utterance ID: {sample['utterance_id']}")
            print(f"Speaker ID: {sample['speaker_id']}")
            print(f"Chapter ID: {sample['chapter_id']}")
            print(f"Audio path: {sample['audio_path']}")
            print(f"Transcript: {sample['text']}")
            print(f"Sample rate: {sample['sample_rate']}")
            print(f"Duration: {sample['duration']:.2f} seconds")
        print(f"--------------------------------\n")
        
        print(f"Saving manifest to {args.output_manifest}...")
        save_manifest(matched_samples, args.output_manifest)
        print("Done.")
    else:
        print("No samples matched, skipping manifest generation.")

if __name__ == "__main__":
    main()
