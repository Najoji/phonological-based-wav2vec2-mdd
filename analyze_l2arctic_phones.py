import argparse
from pathlib import Path
import csv
import re
from textgrid_utils import parse_textgrid_tier

# Standard silence / non-speech labels seen in various datasets
L2ARCTIC_SILENCE = {'sil', 'sp', 'spn', 'pau'}

def analyze_phones(data_dir, csv_path):
    root_path = Path(data_dir)
    all_textgrid_files = list(root_path.rglob("*.TextGrid"))
    textgrid_files = []
    annotation_textgrids = 0
    for tg in all_textgrid_files:
        if tg.parent.name == 'textgrid':
            textgrid_files.append(tg)
        elif tg.parent.name == 'annotation':
            annotation_textgrids += 1
    
    # 1. Parse CSV Inventory
    valid_csv_phones = set()
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            valid_csv_phones.add(row['Phone'])

    metrics = {
        'total_textgrids': len(textgrid_files),
        'annotation_textgrids_ignored': annotation_textgrids,
        'parsed_textgrids': 0,
        'missing_phones_tier': 0,
        'total_intervals': 0,
    }
    
    raw_phones = set()
    normalized_phones = set()
    phone_counts = {}
    
    for tg_path in textgrid_files:
        intervals = parse_textgrid_tier(tg_path, target_tier="phones")
        
        if not intervals:
            metrics['missing_phones_tier'] += 1
            continue
            
        metrics['parsed_textgrids'] += 1
        
        for interval in intervals:
            metrics['total_intervals'] += 1
            raw_p = interval['text']
            raw_phones.add(raw_p)
            
            # Normalize: lower and strip stress digits
            norm_p = re.sub(r'\d+', '', raw_p).lower()
            normalized_phones.add(norm_p)
            
            phone_counts[norm_p] = phone_counts.get(norm_p, 0) + 1

    # Analysis mapping
    status_mapping = {}
    unknown_phones = []
    silence_phones = []
    
    for np in normalized_phones:
        if np in L2ARCTIC_SILENCE:
            status_mapping[np] = 'SILENCE/NONSPEECH'
            silence_phones.append(np)
        elif np in valid_csv_phones:
            status_mapping[np] = 'DIRECT'
        else:
            status_mapping[np] = 'UNKNOWN'
            unknown_phones.append(np)

    print("\n===== L2-ARCTIC PHONE ANALYSIS REPORT =====")
    print(f"Canonical TextGrid files discovered: {metrics['total_textgrids']}")
    print(f"Annotation TextGrid files excluded: {metrics['annotation_textgrids_ignored']}")
    print(f"Successfully parsed TextGrids: {metrics['parsed_textgrids']}")
    print(f"TextGrids missing 'phones' tier: {metrics['missing_phones_tier']}")
    print(f"Total phone intervals: {metrics['total_intervals']}")
    print(f"Unique raw phone symbols: {len(raw_phones)}")
    print(f"Unique normalized phone symbols: {len(normalized_phones)}")
    
    print("\nRAW\t\tNORMALIZED\tSTATUS\t\t\tCOUNT")
    print("-" * 75)
    
    for norm_p in sorted(normalized_phones):
        raw_list = sorted([r for r in raw_phones if re.sub(r'\d+', '', r).lower() == norm_p])
        raw_str = ",".join(raw_list)
        if len(raw_str) > 13:
            raw_str = raw_str[:10] + "..."
        status = status_mapping[norm_p]
        count = phone_counts[norm_p]
        print(f"{raw_str:<15}\t{norm_p:<10}\t{status:<20}\t{count}")

    print("\n--- UNKNOWN PHONES ---")
    if unknown_phones:
        print(", ".join(unknown_phones))
    else:
        print("All observed L2-ARCTIC phones successfully mapped!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze L2-ARCTIC TextGrid phones")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the L2-ARCTIC dataset")
    parser.add_argument("--csv_path", type=str, default="phonological_attributes_v12.csv", help="Path to mapping CSV")
    args = parser.parse_args()
    
    analyze_phones(args.data_dir, args.csv_path)
