import os
import argparse
from pathlib import Path
from collections import defaultdict

def scan_directory(root_dir):
    root_path = Path(root_dir)
    if not root_path.exists():
        print(f"Error: Directory {root_dir} does not exist.")
        return
        
    print(f"Scanning directory: {root_dir} ...\n")
    
    stats = {
        'audio_files': 0,
        'phn_files': 0,
        'trans_txt_files': 0,
        'textgrid_files': 0,
        'csv_manifests': 0,
        'extensions': defaultdict(int)
    }
    
    # Safe read-only recursive scan
    for p in root_path.rglob("*"):
        if p.is_file():
            ext = p.suffix.lower()
            stats['extensions'][ext] += 1
            
            if ext in ['.wav', '.flac', '.mp3']:
                stats['audio_files'] += 1
            elif ext == '.phn':
                stats['phn_files'] += 1
            elif p.name.lower().endswith('.trans.txt'):
                stats['trans_txt_files'] += 1
            elif ext == '.textgrid':
                stats['textgrid_files'] += 1
            elif ext == '.csv':
                stats['csv_manifests'] += 1
                
    print("===== DATASET DISCOVERY REPORT =====")
    print(f"Total audio files found   : {stats['audio_files']}")
    print(f"TIMIT .PHN files found    : {stats['phn_files']}")
    print(f"LibriSpeech .trans.txt    : {stats['trans_txt_files']}")
    print(f"TextGrid files (L2-ARCTIC): {stats['textgrid_files']}")
    print(f"CSV files / Manifests     : {stats['csv_manifests']}")
    
    print("\n--- File Extensions Found ---")
    for ext, count in sorted(stats['extensions'].items(), key=lambda x: x[1], reverse=True):
        if ext:  # Skip empty extensions
            print(f"  {ext:10s} : {count}")
            
    print("\n--- Diagnostic Conclusion ---")
    if stats['phn_files'] > 0:
        print("[+] This directory likely contains the TIMIT dataset.")
    if stats['trans_txt_files'] > 0:
        print("[+] This directory likely contains the LibriSpeech dataset.")
    if stats['audio_files'] > 0 and (stats['phn_files'] == 0 and stats['trans_txt_files'] == 0):
        print("[?] This directory contains audio but lacks clear TIMIT/LibriSpeech annotations.")
        if stats['textgrid_files'] > 0:
            print("[+] TextGrid files found. This could be L2-ARCTIC.")
            
    print("====================================")

def main():
    parser = argparse.ArgumentParser(description="Safely inspect IIITH server directories for datasets.")
    parser.add_argument("--root", type=str, required=True, help="Root directory to scan (e.g. /home/datasets/)")
    args = parser.parse_args()
    
    scan_directory(args.root)

if __name__ == "__main__":
    main()
