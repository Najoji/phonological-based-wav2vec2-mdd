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


def extract_phonemes_from_sample(sample):
    """
    Extracts the phoneme sequence from the Hugging Face dataset sample.
    Since 'NathanRoll/l2-arctic-dataset' only provides the text transcript
    and NOT the original TextGrid phonemes, we fallback to using a G2P 
    (Grapheme-to-Phoneme) library to estimate the phonemes for demonstration.
    """
    transcript = sample.get("transcript", "")
    print(f"Dataset Transcript: {transcript}")
    
    try:
        import nltk
        try:
            nltk.data.find('taggers/averaged_perceptron_tagger_eng')
        except LookupError:
            nltk.download('averaged_perceptron_tagger_eng')
        
        from g2p_en import G2p
        g2p = G2p()
        # g2p returns a list of uppercase ARPAbet phonemes and punctuation.
        raw_phonemes = g2p(transcript)
        return raw_phonemes
    except ImportError:
        raise ImportError("Please install g2p_en using: pip install g2p_en")

def normalize_phoneme(phone):
    """
    Normalizes uppercase ARPAbet with stress markers (e.g., 'AH0') 
    to lowercase without stress (e.g., 'ah') to match the CSV mapping.
    """
    import re
    # Remove numbers (stress markers)
    phone = re.sub(r'\d+', '', phone)
    # Convert to lowercase
    return phone.lower().strip()

def validate_phonemes(phoneme_sequence, mapping):
    """
    Validates that every phoneme exists in the mapping.
    Filters out spaces and punctuation from the G2P output.
    """
    valid_phonemes = []
    missing_phonemes = set()
    
    for p in phoneme_sequence:
        norm_p = normalize_phoneme(p)
        # Skip punctuation/spaces
        if not norm_p.isalpha():
            continue
            
        if norm_p in mapping:
            valid_phonemes.append(norm_p)
        else:
            missing_phonemes.add(norm_p)
            
    if missing_phonemes:
        print(f"WARNING: The following phonemes are missing from the CSV mapping: {missing_phonemes}")
        
    return valid_phonemes

# ==========================================
# TEST AND DEMONSTRATION
# ==========================================
if __name__ == "__main__":
    print("--- 1. Loading Mapping ---")
    mapping = load_phoneme_mapping("phonological_attributes_v12.csv")
    print(f"Loaded mapping for {len(mapping)} phonemes (including 'sil').")
    
    print("\n--- 2. Defining 71 Output Indices ---")
    idx_map = get_index_to_label_mapping()
    # Print the first few and the last few to verify
    for i in range(4):
        print(f"Index {i:2d} -> {idx_map[i]}")
    print("...")
    for i in range(68, 71):
        print(f"Index {i:2d} -> {idx_map[i]}")
        
    print("\n--- 3. Testing Target Generation ---")
    # Using the word "bat" -> phonemes: B, AE, T
    test_phonemes = ["b", "ae", "t"]
    print(f"Input Phoneme Sequence: {test_phonemes}\n")
    
    targets = generate_feature_targets(test_phonemes, mapping)
    
    print("Feature Targets (Parallel Sequences):")
    # Print all 35 features cleanly
    for feat in FEATURE_GROUPS:
        # e.g. voiced: ['+', '+', '-']
        seq_str = " ".join(targets[feat])
        print(f"{feat:15s}: {seq_str}")
