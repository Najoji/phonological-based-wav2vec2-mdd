import csv
import re
import os

def analyze_phones():
    lexicon_path = 'librespeech_lexicon.txt'
    csv_path = 'phonological_attributes_v12.csv'
    
    if not os.path.exists(lexicon_path):
        print(f"Error: {lexicon_path} not found.")
        return
        
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    # 1. Parse LibriSpeech Lexicon
    original_phones = set()
    normalized_phones = set()
    
    # Store some examples for stress normalization
    normalization_examples = []
    
    with open(lexicon_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) > 1:
                # The first part is the word, the rest are phonemes
                phones = parts[1:]
                for p in phones:
                    original_phones.add(p)
                    
                    # Normalize: remove digits and lowercase
                    norm_p = re.sub(r'\d+', '', p).lower()
                    normalized_phones.add(norm_p)
                    
                    if len(normalization_examples) < 5 and p != norm_p:
                        # Add distinct examples showing digit removal
                        if not any(ex[0] == p for ex in normalization_examples):
                            normalization_examples.append((p, norm_p))

    # 2. Parse CSV Inventory
    csv_phones = set()
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            if row and len(row) > 0:
                # Exclude the header if it's there (assuming it might be empty or 'phoneme')
                phone_label = row[0].strip()
                if phone_label and phone_label.lower() not in ['phoneme', 'phone']:
                    csv_phones.add(phone_label)

    # 3. Compare Inventories
    common_phones = normalized_phones.intersection(csv_phones)
    only_in_librispeech = normalized_phones.difference(csv_phones)
    only_in_csv = csv_phones.difference(normalized_phones)
    
    # 4. Check Special Cases
    special_cases = ['dx', 'sil', 'ax', 'axr', 'ix', 'el', 'em', 'en']
    found_special = {
        'LibriSpeech': [s for s in special_cases if s in normalized_phones],
        'CSV': [s for s in special_cases if s in csv_phones]
    }
    
    # Check for non-standard characters in LibriSpeech
    non_alpha = [p for p in normalized_phones if not p.isalpha()]

    # 5. Print the Report
    print("===== LIBRISPEECH PHONE ANALYSIS =====")
    print("\nOriginal phones with stress:")
    print(", ".join(sorted(original_phones)))
    
    print("\nNormalized LibriSpeech phones:")
    print(", ".join(sorted(normalized_phones)))
    
    print("\nCSV phones:")
    print(", ".join(sorted(csv_phones)))
    
    print("\nPhones in both:")
    print(", ".join(sorted(common_phones)))
    
    print("\nOnly in LibriSpeech:")
    print(", ".join(sorted(only_in_librispeech)))
    
    print("\nOnly in CSV:")
    print(", ".join(sorted(only_in_csv)))
    
    print(f"\nLibriSpeech normalized phone count: {len(normalized_phones)}")
    print(f"CSV phone count: {len(csv_phones)}")
    print(f"Common phone count: {len(common_phones)}")
    
    print("\n--- SPECIAL CASES CHECK ---")
    for s in special_cases:
        in_ls = "Yes" if s in normalized_phones else "No"
        in_csv = "Yes" if s in csv_phones else "No"
        print(f"Phone '{s}' -> LibriSpeech: {in_ls}, CSV: {in_csv}")
        
    print("\nNon-alphabetical symbols in normalized LibriSpeech:")
    if non_alpha:
        print(", ".join(non_alpha))
    else:
        print("None found. All normalized phones are alphabetical.")

    print("\n--- STRESS NORMALIZATION EXAMPLES ---")
    print("Before\t->\tAfter")
    for before, after in normalization_examples:
        print(f"{before}\t->\t{after}")
        
    # Also grab a few consonant examples to verify they aren't mangled
    consonant_examples = []
    with open(lexicon_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) > 1:
                phones = parts[1:]
                for p in phones:
                    if not any(char.isdigit() for char in p):
                        norm_p = re.sub(r'\d+', '', p).lower()
                        if len(consonant_examples) < 3 and not any(ex[0] == p for ex in consonant_examples):
                            consonant_examples.append((p, norm_p))
    for before, after in consonant_examples:
         print(f"{before}\t->\t{after}")

if __name__ == "__main__":
    analyze_phones()
