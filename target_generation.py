import csv
import torch

# The exact 35 feature groups used by the author's implementation
FEATURE_GROUPS = [
    "alveolar", "palatal", "dental", "glottal", "labial", "velar",
    "anterior", "posterior", "retroflex", "mid", "high_v", "low",
    "front", "back", "central", "consonant", "sonorant", "long",
    "short", "vowel", "semivowel", "fricative", "nasal", "stop",
    "approximant", "affricate", "liquid", "continuant",
    "monophthong", "diphthong", "round", "voiced", "bilabial",
    "coronal", "dorsal"
]

def load_phoneme_mapping(csv_path="phonological_attributes_v12.csv"):
    """
    Reads the CSV and creates a dictionary that maps each phoneme to its 35 feature states.
    
    How it works:
    1. It opens the CSV file containing the author's official phonological attributes.
    2. It loops through every row (each row represents one phoneme like 'b' or 'ae').
    3. For each of the 35 features, it checks the 'p_{feature}' and 'n_{feature}' columns.
       - If p_{feature} == 1, it means the feature is POSITIVE (active) for this phoneme, so we store '+'.
       - If n_{feature} == 1, it means the feature is NEGATIVE (inactive), so we store '-'.
    4. It returns a dictionary where you can look up any phoneme and get its 35 states.
    """
    phoneme_to_features = {}
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            phone = row["Phone"].strip().lower()
            
            # Skip the SIL (silence) token if it's there, unless we want to map it.
            # The author's CSV has 'sil' which has all 0s. 
            
            features = {}
            for feat in FEATURE_GROUPS:
                p_val = int(row.get(f"p_{feat}", 0))
                n_val = int(row.get(f"n_{feat}", 0))
                
                if p_val == 1:
                    features[feat] = "+"
                elif n_val == 1:
                    features[feat] = "-"
                else:
                    # In some rare cases a phoneme might be strictly neutral/undefined for a feature
                    features[feat] = "0"
            
            phoneme_to_features[phone] = features
            
    return phoneme_to_features

import json

def get_index_to_label_mapping(vocab_path="vocab.json"):
    """
    Creates the mapping from the 71 linear layer indices to the feature labels,
    exactly matching the author's original vocab.json:
    0 = <pad> (CTC Blank)
    1-35 = negative (n_*) features
    36-70 = positive (p_*) features
    
    Returns:
        dict: mapping index (int) -> label (str)
    """
    index_to_label = {}
    with open(vocab_path, 'r', encoding='utf-8') as f:
        vocab = json.load(f)
        
    for label, idx in vocab.items():
        if label == "<pad>":
            index_to_label[idx] = "<CTC_BLANK>"
        elif label.startswith("p_"):
            # Map p_feature to +feature
            index_to_label[idx] = "+" + label[2:]
        elif label.startswith("n_"):
            # Map n_feature to -feature
            index_to_label[idx] = "-" + label[2:]
            
    return index_to_label

def convert_ipa_to_arpabet(ipa_string):
    """
    Converts a continuous IPA string into a list of ARPAbet-like phones compatible 
    with phonological_attributes_v12.csv.
    
    Args:
        ipa_string (str): Human-annotated IPA string (e.g., from KoelLabs L2Arctic).
        
    Returns:
        tuple: (converted_phones, unsupported_symbols)
               converted_phones is a list of valid CSV phone strings.
               unsupported_symbols is a list of IPA characters that could not be mapped.
    """
    # 1. Remove stress markers and spaces
    ipa_string = ipa_string.replace('ˈ', '').replace('ˌ', '').replace(' ', '')
    
    # 2. Multi-character mappings (digraphs) first
    digraphs = {
        'tʃ': 'ch',
        'dʒ': 'jh',
        'aɪ': 'ay',
        'aʊ': 'aw',
        'ɔɪ': 'oy',
        'eɪ': 'ey',
        'oʊ': 'ow'
    }
    
    # 3. Single-character mappings
    monographs = {
        # Consonants
        'b': 'b', 'd': 'd', 'f': 'f', 'h': 'hh', 'k': 'k',
        'l': 'l', 'm': 'm', 'n': 'n', 'p': 'p', 's': 's',
        't': 't', 'v': 'v', 'w': 'w', 'z': 'z', 'ð': 'dh',
        'ŋ': 'ng', 'ɹ': 'r', 'ʃ': 'sh', 'ʒ': 'zh', 'θ': 'th',
        'j': 'y', 'ɡ': 'g', 'ɾ': 'dx',
        
        # Vowels
        'æ': 'ae', 'ɑ': 'aa', 'ɔ': 'ao', 'ɛ': 'eh', 'ɝ': 'er',
        'ɪ': 'ih', 'i': 'iy', 'ʊ': 'uh', 'u': 'uw', 
        'ə': 'ah', 'ʌ': 'ah' # Both schwa and wedge map to ah
    }
    
    converted_phones = []
    unsupported_symbols = []
    
    i = 0
    while i < len(ipa_string):
        # Look ahead for digraphs
        if i + 1 < len(ipa_string) and ipa_string[i:i+2] in digraphs:
            converted_phones.append(digraphs[ipa_string[i:i+2]])
            i += 2
        elif ipa_string[i] in monographs:
            converted_phones.append(monographs[ipa_string[i]])
            i += 1
        else:
            unsupported_symbols.append(ipa_string[i])
            i += 1
            
    return converted_phones, unsupported_symbols

def generate_feature_targets(phoneme_sequence, phoneme_mapping):
    """
    Converts a sequence of phonemes (e.g., a word or sentence) into 35 parallel sequences.
    These sequences are what the SCTC-SB loss function will use as "Ground Truth Targets".
    
    Args:
        phoneme_sequence (list of str): A list of phonemes, e.g., ["b", "ae", "t"]
        phoneme_mapping (dict): The dictionary created by load_phoneme_mapping()
        
    Returns:
        dict: 35 keys (the features). Each key holds a list of '+' and '-' states.
              For example, targets['voiced'] might equal ['+', '+', '-'].
    """
    # Initialize an empty list for each of the 35 features
    target_sequences = {feat: [] for feat in FEATURE_GROUPS}
    
    for phone in phoneme_sequence:
        phone = phone.lower()
        if phone not in phoneme_mapping:
            raise ValueError(f"Phoneme '{phone}' not found in the mapping CSV!")
            
        # Append the state for each feature
        for feat in FEATURE_GROUPS:
            state = phoneme_mapping[phone][feat]
            target_sequences[feat].append(state)
            
    return target_sequences


# ==========================================
# TEST AND DEMONSTRATION
# ==========================================
if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    
    print("--- 1. Loading Mapping ---")
    mapping = load_phoneme_mapping("phonological_attributes_v12.csv")
    print(f"Loaded mapping for {len(mapping)} phonemes (including 'sil').")
    
    print("\n--- 2. Streaming Real KoelLabs L2Arctic Samples ---")
    from datasets import load_dataset
    try:
        # NOTE: Using token=True for testing (uses your Hugging Face login)
        dataset = load_dataset('KoelLabs/L2Arctic', split='scripted', streaming=True, token=True)
        
        # Test on 3 samples
        sample_iter = iter(dataset)
        for i in range(3):
            sample = next(sample_iter)
            human_ipa = sample.get('ipa', '')
            
            print(f"\n[Test Sample {i+1}]")
            print(f"Human IPA: {human_ipa}")
            
            # 1. Convert IPA to ARPAbet
            converted_phones, unsupported = convert_ipa_to_arpabet(human_ipa)
            print(f"Converted phones: {converted_phones}")
            print(f"Unsupported IPA symbols: {unsupported}")
            
            # 2. Validate against CSV
            is_valid = True
            for phone in converted_phones:
                if phone not in mapping:
                    is_valid = False
                    print(f"  -> INVALID phone found: {phone}")
                    
            print(f"All converted phones valid in CSV: {is_valid}")
            
            # 3. Generate targets ONLY if valid and fully supported
            if is_valid and not unsupported:
                print("\n  -> Generating Targets for this valid sequence...")
                targets = generate_feature_targets(converted_phones, mapping)
                
                print("  Feature Targets (Parallel Sequences) - showing first 5 features:")
                # Just show the first 5 features so it doesn't spam the console
                features_to_print = FEATURE_GROUPS[:5]
                for feat in features_to_print:
                    seq_str = " ".join(targets[feat])
                    print(f"    {feat:10s}: {seq_str}")
            else:
                print("\n  -> Skipping target generation due to invalid/unsupported symbols.")

    except Exception as e:
        print("Dataset Load Error:", e)

