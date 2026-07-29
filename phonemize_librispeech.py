import csv
import re
import os

def load_csv_phones(csv_path):
    """Loads the set of valid phonemes from the CSV."""
    csv_phones = set()
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            if row and len(row) > 0:
                phone_label = row[0].strip()
                if phone_label and phone_label.lower() not in ['phoneme', 'phone']:
                    csv_phones.add(phone_label)
    return csv_phones

def normalize_phone(phone, valid_phones):
    """
    Removes trailing stress digits (0, 1, 2) and lowercases the phone.
    Validates against the CSV inventory.
    """
    # Remove ONLY trailing digits
    norm_p = re.sub(r'[012]+$', '', phone).lower()
    
    if norm_p not in valid_phones:
        raise ValueError(f"Unsupported phone found: '{phone}' normalized to '{norm_p}'")
        
    return norm_p

def load_lexicon(lexicon_path, valid_phones):
    """
    Loads the lexicon into a dictionary.
    Handles multiple pronunciations.
    """
    lexicon = {}
    words_with_multiple_pronunciations = 0
    
    with open(lexicon_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) > 1:
                word = parts[0]
                phones = parts[1:]
                
                # Normalize phones
                norm_phones = [normalize_phone(p, valid_phones) for p in phones]
                
                if word in lexicon:
                    lexicon[word].append(norm_phones)
                    if len(lexicon[word]) == 2: # Only count once per word
                        words_with_multiple_pronunciations += 1
                else:
                    lexicon[word] = [norm_phones]
                    
    return lexicon, words_with_multiple_pronunciations

def phonemize_transcript(text, lexicon):
    """
    Converts a transcript to a sequence of phonemes.
    Returns (phonemes, oov_words, multiple_pron_count)
    """
    words = text.strip().split()
    phoneme_sequence = []
    oov_words = []
    multiple_pron_count = 0
    
    for word in words:
        if word in lexicon:
            prons = lexicon[word]
            if len(prons) > 1:
                multiple_pron_count += 1
            # Deterministically use the FIRST pronunciation
            phoneme_sequence.extend(prons[0])
        else:
            oov_words.append(word)
            
    return phoneme_sequence, oov_words, multiple_pron_count

def process_manifest(manifest_path, output_path, lexicon, valid_phones):
    """
    Processes the manifest, phonemizes each transcript, and writes the output.
    """
    total_utterances = 0
    valid_utterances = 0
    utterances_with_oov = 0
    total_transcript_words = 0
    total_oov_occurrences = 0
    unique_oov_words = set()
    total_words_with_multiple_prons = 0
    
    output_rows = []
    first_5_examples = []
    
    with open(manifest_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames + ['phonemes', 'phoneme_count', 'phonemization_valid', 'oov_words']
        
        for row in reader:
            total_utterances += 1
            text = row['text']
            words = text.strip().split()
            total_transcript_words += len(words)
            
            phonemes, oov, mult_prons = phonemize_transcript(text, lexicon)
            
            total_words_with_multiple_prons += mult_prons
            
            if oov:
                utterances_with_oov += 1
                total_oov_occurrences += len(oov)
                for w in oov:
                    unique_oov_words.add(w)
                is_valid = False
            else:
                is_valid = True
                valid_utterances += 1
                
            # Verify CSV compatibility for valid sequences (double check)
            if is_valid:
                for p in phonemes:
                    if p not in valid_phones:
                        raise ValueError(f"CRITICAL: Supposedly valid sequence contains unsupported phone '{p}' in utterance {row['utterance_id']}")
            
            row['phonemes'] = " ".join(phonemes)
            row['phoneme_count'] = len(phonemes)
            row['phonemization_valid'] = is_valid
            row['oov_words'] = " ".join(oov)
            
            output_rows.append(row)
            
            if is_valid and len(first_5_examples) < 5:
                first_5_examples.append(row)
                
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
        
    return {
        'total_utterances': total_utterances,
        'valid_utterances': valid_utterances,
        'utterances_with_oov': utterances_with_oov,
        'total_transcript_words': total_transcript_words,
        'total_oov_occurrences': total_oov_occurrences,
        'unique_oov_words': unique_oov_words,
        'total_words_with_multiple_prons': total_words_with_multiple_prons,
        'first_5_examples': first_5_examples
    }

def main():
    lexicon_path = 'librespeech_lexicon.txt'
    csv_path = 'phonological_attributes_v12.csv'
    manifest_path = 'librispeech_dev_clean_manifest.csv'
    output_path = 'librispeech_dev_clean_phonemes.csv'
    
    if not os.path.exists(lexicon_path):
        print(f"Error: {lexicon_path} not found.")
        return
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return
    if not os.path.exists(manifest_path):
        print(f"Error: {manifest_path} not found.")
        return
        
    print("Loading CSV phone inventory...")
    valid_phones = load_csv_phones(csv_path)
    print(f"Loaded {len(valid_phones)} valid phones.")
    
    print("Loading lexicon and normalizing phones...")
    lexicon, words_with_multiple_pronunciations = load_lexicon(lexicon_path, valid_phones)
    print(f"Lexicon loaded. {words_with_multiple_pronunciations} words have multiple pronunciations in the lexicon.")
    
    print("Processing manifest...")
    stats = process_manifest(manifest_path, output_path, lexicon, valid_phones)
    
    print("\n===== LIBRISPEECH PHONEMIZATION REPORT =====")
    print(f"Total utterances: {stats['total_utterances']}")
    print(f"Successfully phonemized: {stats['valid_utterances']}")
    print(f"Utterances containing OOV words: {stats['utterances_with_oov']}")
    print(f"Total transcript words: {stats['total_transcript_words']}")
    print(f"Total OOV word occurrences: {stats['total_oov_occurrences']}")
    print(f"Unique OOV words: {len(stats['unique_oov_words'])}")
    print(f"Words with multiple lexicon pronunciations encountered: {stats['total_words_with_multiple_prons']}")
    print(f"Unsupported normalized phones: 0 (Validated automatically against CSV)")
    
    coverage = (stats['valid_utterances'] / stats['total_utterances']) * 100 if stats['total_utterances'] > 0 else 0
    print(f"\nPhonemization coverage: {coverage:.2f}%")
    
    print("\n--- FIRST 5 EXAMPLES ---")
    for ex in stats['first_5_examples']:
        print("--------------------------------")
        print(f"Utterance ID: {ex['utterance_id']}")
        print(f"Transcript: {ex['text']}")
        print(f"Phonemes: {ex['phonemes']}")
        print(f"Number of phonemes: {ex['phoneme_count']}")
        print(f"OOV words: {ex['oov_words']}")
        print(f"Valid: {ex['phonemization_valid']}")
        print("--------------------------------")
        
    print("\n--- WORD LOOKUP EXAMPLES ---")
    with open(lexicon_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 4: break
            parts = line.strip().split()
            word = parts[0]
            raw_prons = parts[1:]
            norm_prons = lexicon[word][0]
            print(f"WORD: {word}")
            print(f"Original lexicon pronunciation: {' '.join(raw_prons)}")
            print(f"Normalized pronunciation: {' '.join(norm_prons)}")
            print()

if __name__ == "__main__":
    main()
