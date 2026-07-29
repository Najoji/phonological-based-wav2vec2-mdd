import csv
import os
from target_generation import load_phoneme_mapping, generate_feature_targets, FEATURE_GROUPS

def generate_features():
    input_csv = 'librispeech_dev_clean_phonemes.csv'
    output_csv = 'librispeech_dev_clean_features.csv'
    mapping_csv = 'phonological_attributes_v12.csv'
    
    if not os.path.exists(input_csv):
        print(f"Error: {input_csv} not found.")
        return
        
    print("Loading phoneme mapping...")
    phoneme_mapping = load_phoneme_mapping(mapping_csv)
    
    total_utterances = 0
    valid_processed = 0
    invalid_skipped = 0
    failed_generations = 0
    total_neutral_states = 0
    features_with_neutral = set()
    phones_with_neutral = set()
    unsupported_phones = set()
    
    output_rows = []
    first_3_examples = []
    
    print("Processing phonemized manifest...")
    
    with open(input_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        # Keep useful metadata columns and add the 35 feature columns
        base_fieldnames = ['utterance_id', 'speaker_id', 'chapter_id', 'audio_path', 'text', 'phonemes', 'phoneme_count']
        output_fieldnames = base_fieldnames + FEATURE_GROUPS
        
        for row in reader:
            total_utterances += 1
            
            is_valid = row.get('phonemization_valid', 'False') == 'True'
            
            if not is_valid:
                invalid_skipped += 1
                continue
                
            phoneme_seq = row['phonemes'].split()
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
                
                if len(first_3_examples) < 3:
                    first_3_examples.append({
                        'utterance_id': row['utterance_id'],
                        'text': row['text'],
                        'phonemes': phoneme_seq,
                        'targets': targets
                    })
                    
            except ValueError as e:
                failed_generations += 1
                print(f"Validation failed for utterance {row['utterance_id']}: {e}")
                # Record unsupported phones if that was the reason
                if "not found in the mapping CSV" in str(e):
                    # extract the phone
                    phone = str(e).split("'")[1]
                    unsupported_phones.add(phone)
                    
    # Save output
    print(f"Saving output to {output_csv}...")
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=output_fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
        
    print("\n--- FIRST 3 EXAMPLES ---")
    for ex in first_3_examples:
        print("--------------------------------")
        print(f"Utterance ID: {ex['utterance_id']}")
        print(f"Transcript: {ex['text']}")
        print(f"Phonemes: {' '.join(ex['phonemes'])}")
        print(f"Phoneme count: {len(ex['phonemes'])}")
        print(f"Number of feature groups: {len(ex['targets'])}")
        print("--------------------------------")
        
        # Small table for first ~10 phonemes
        display_len = min(10, len(ex['phonemes']))
        phones_slice = ex['phonemes'][:display_len]
        
        # Print header
        header = f"{'Phone':<12}" + "".join([f"{p:<4}" for p in phones_slice])
        print(header)
        
        # Print first few feature groups
        for feat in FEATURE_GROUPS[:5]:
            feat_slice = ex['targets'][feat][:display_len]
            feat_line = f"{feat:<12}" + "".join([f"{s:<4}" for s in feat_slice])
            print(feat_line)
        print("...\n")
        
    print("===== LIBRISPEECH FEATURE GENERATION REPORT =====")
    print(f"Total utterances in phoneme manifest: {total_utterances}")
    print(f"Valid phonemized utterances processed: {valid_processed}")
    print(f"Invalid/OOV utterances skipped: {invalid_skipped}")
    print(f"Successfully generated feature targets: {valid_processed}")
    print(f"Failed feature generations: {failed_generations}")
    print(f"Number of feature groups: 35")
    print(f"Total neutral '0' states: {total_neutral_states}")
    if total_neutral_states > 0:
        print(f"Features containing neutral states: {', '.join(sorted(features_with_neutral))}")
        print(f"Phonemes producing neutral states: {', '.join(sorted(phones_with_neutral))}")
    else:
        print("Features containing neutral states: None")
    
    unsupp_str = ", ".join(sorted(unsupported_phones)) if unsupported_phones else "None"
    print(f"Unsupported phones encountered: {unsupp_str}")

if __name__ == "__main__":
    generate_features()
