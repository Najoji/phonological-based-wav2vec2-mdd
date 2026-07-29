import csv
import os
from target_generation import load_phoneme_mapping, generate_feature_targets, FEATURE_GROUPS

def generate_features():
    input_csv = 'timit_manifest.csv'
    output_csv = 'timit_features.csv'
    mapping_csv = 'phonological_attributes_v12.csv'
    
    if not os.path.exists(input_csv):
        print(f"Error: {input_csv} not found. Please run preprocess_timit.py first.")
        return
        
    print("Loading phoneme mapping...")
    try:
        phoneme_mapping = load_phoneme_mapping(mapping_csv)
    except FileNotFoundError:
        print(f"Error: {mapping_csv} not found.")
        return
    
    total_utterances = 0
    valid_processed = 0
    invalid_skipped = 0
    failed_generations = 0
    total_neutral_states = 0
    features_with_neutral = set()
    phones_with_neutral = set()
    unsupported_phones = set()
    
    output_rows = []
    
    print("Processing normalized TIMIT manifest...")
    
    with open(input_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        # Base fields to keep
        base_fieldnames = ['utterance_id', 'speaker_id', 'split', 'audio_path', 'text', 'normalized_phones', 'normalized_phone_count']
        output_fieldnames = base_fieldnames + FEATURE_GROUPS
        
        for row in reader:
            total_utterances += 1
            
            is_valid = row.get('mapping_valid', 'False') == 'True'
            
            if not is_valid:
                invalid_skipped += 1
                continue
                
            phoneme_seq = row['normalized_phones'].split()
            expected_len = len(phoneme_seq)
            
            try:
                # 1. Generate Targets
                targets = generate_feature_targets(phoneme_seq, phoneme_mapping)
                
                # 2. Validation: check 35 feature sequences
                if len(targets) != 35:
                    raise ValueError(f"Expected 35 feature sequences, got {len(targets)}")
                    
                # 3. Validation: check lengths
                for feat, seq in targets.items():
                    if len(seq) != expected_len:
                        raise ValueError(f"Feature '{feat}' has length {len(seq)}, expected {expected_len}")
                    
                    # 4. Check for neutral states ("0")
                    for p_idx, state in enumerate(seq):
                        if state == "0":
                            total_neutral_states += 1
                            features_with_neutral.add(feat)
                            phones_with_neutral.add(phoneme_seq[p_idx])
                            
                # Save data for output
                out_row = {k: row[k] for k in base_fieldnames}
                
                for feat in FEATURE_GROUPS:
                    out_row[feat] = " ".join(targets[feat])
                    
                output_rows.append(out_row)
                valid_processed += 1
                    
            except ValueError as e:
                failed_generations += 1
                print(f"Validation failed for utterance {row['utterance_id']}: {e}")
                if "not found in the mapping CSV" in str(e):
                    phone = str(e).split("'")[1]
                    unsupported_phones.add(phone)
                    
    print(f"Saving output to {output_csv}...")
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=output_fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
        
    print("\n===== TIMIT FEATURE GENERATION REPORT =====")
    print(f"Total utterances in manifest: {total_utterances}")
    print(f"Invalid/OOV utterances skipped: {invalid_skipped}")
    print(f"Successfully generated 35-feature targets: {valid_processed}")
    print(f"Feature-generation failures: {failed_generations}")
    print(f"Total neutral '0' states: {total_neutral_states}")
    
    if total_neutral_states > 0:
        print(f"Features containing neutral states: {', '.join(sorted(features_with_neutral))}")
        print(f"Phones producing neutral states: {', '.join(sorted(phones_with_neutral))}")
    else:
        print("Features containing neutral states: None")
    
    if unsupported_phones:
        print(f"Unsupported phones encountered: {', '.join(sorted(unsupported_phones))}")

if __name__ == "__main__":
    generate_features()
