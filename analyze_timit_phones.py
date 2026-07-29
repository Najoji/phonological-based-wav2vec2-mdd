import os
import argparse
from pathlib import Path
from collections import defaultdict
from timit_phone_mapping import load_valid_csv_phones, normalize_timit_phone

def find_phn_files(data_dir):
    """Recursively finds all .phn files (case-insensitive) in the given directory."""
    root_path = Path(data_dir)
    phn_files = []
    # Using glob with recursive=True, checking extensions case-insensitively
    for p in root_path.rglob("*"):
        if p.is_file() and p.suffix.lower() == '.phn':
            phn_files.append(p)
    return phn_files

def parse_phn_file(phn_path):
    """Parses a TIMIT .PHN file and returns a list of phones."""
    phones = []
    with open(phn_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                # Format: start_sample end_sample phone
                phone = parts[2].lower()
                phones.append(phone)
    return phones

def main():
    parser = argparse.ArgumentParser(description="Analyze the real TIMIT dataset phone inventory")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the TIMIT dataset")
    parser.add_argument("--csv_path", type=str, default="phonological_attributes_v12.csv", help="Path to phonological mapping CSV")
    args = parser.parse_args()
    
    print(f"Scanning for .PHN files in: {args.data_dir}...")
    phn_files = find_phn_files(args.data_dir)
    print(f"Found {len(phn_files)} PHN files.")
    
    if len(phn_files) == 0:
        print("No PHN files found. Cannot perform analysis.")
        return
        
    print("Loading valid CSV phones...")
    try:
        valid_csv_phones = load_valid_csv_phones(args.csv_path)
    except FileNotFoundError:
        print(f"Error: {args.csv_path} not found.")
        return
        
    print("Extracting phone occurrences...")
    phone_counts = defaultdict(int)
    for phn_file in phn_files:
        phones = parse_phn_file(phn_file)
        for p in phones:
            phone_counts[p] += 1
            
    unique_timit_phones = set(phone_counts.keys())
    
    # Calculate overlaps
    direct_matches = unique_timit_phones.intersection(valid_csv_phones)
    timit_only_phones = unique_timit_phones - valid_csv_phones
    csv_only_phones = valid_csv_phones - unique_timit_phones
    
    print("\n===== TIMIT PHONE INVENTORY =====")
    print("Original unique phones:")
    print(sorted(list(unique_timit_phones)))
    print(f"Original inventory size: {len(unique_timit_phones)}\n")
    
    print("Phone occurrence counts (Top 20):")
    sorted_counts = sorted(phone_counts.items(), key=lambda item: item[1], reverse=True)
    for p, count in sorted_counts[:20]:
        print(f"  {p:6s}: {count}")
    print("  ...\n")
        
    print("CSV phones:")
    print(sorted(list(valid_csv_phones)))
    print(f"CSV inventory size: {len(valid_csv_phones)}\n")
    
    print(f"Direct matches: {len(direct_matches)}")
    print(f"TIMIT-only phones (needs reduction/removal): {len(timit_only_phones)}")
    print(f"CSV-only phones (unused directly): {len(csv_only_phones)}\n")
    
    print("===== TIMIT -> COMMON MAPPING =====")
    print(f"{'phone':<10s} {'action':<12s} {'result':<10s}")
    print("-" * 35)
    
    has_unresolved = False
    
    for phone in sorted(list(unique_timit_phones)):
        action, result = normalize_timit_phone(phone, valid_csv_phones)
        print(f"{phone:<10s} {action:<12s} {result:<10s}")
        if action == 'UNRESOLVED':
            has_unresolved = True
            
    if has_unresolved:
        print("\n" + "!" * 50)
        print("WARNING: UNKNOWN TIMIT PHONES DETECTED.")
        print("The above mapping contains UNRESOLVED phones.")
        print("These must be added to timit_phone_mapping.py before proceeding.")
        print("!" * 50)
    else:
        print("\nAll observed TIMIT phones successfully mapped!")

if __name__ == "__main__":
    main()
