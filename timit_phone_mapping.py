import csv

def load_valid_csv_phones(csv_path):
    """
    Loads all supported phones from the phonological attributes CSV.
    """
    valid_phones = set()
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            valid_phones.add(row['Phone'])
    return valid_phones

# Standard TIMIT 61 -> 39 phone reduction rules (Lee & Hon, 1989)
TIMIT_REDUCTIONS = {
    # Vowel reductions
    'ux': 'uw',
    'ix': 'ih',
    'ax': 'ah',
    'ax-h': 'ah',
    'axr': 'er',
    
    # Syllabic consonants -> regular consonants
    'el': 'l',
    'em': 'm',
    'en': 'n',
    'eng': 'ng',
    'nx': 'n',
    
    # Other consonant reductions
    'hv': 'hh',
    'wh': 'w',
}

TIMIT_SILENCE = {
    'h#': 'sil',
    'pau': 'sil',
    'epi': 'sil',
    # Stop closures are typically mapped to silence
    'bcl': 'sil',
    'dcl': 'sil',
    'gcl': 'sil',
    'pcl': 'sil',
    'tcl': 'sil',
    'kcl': 'sil',
}

def normalize_timit_phone(phone, valid_csv_phones):
    """
    Normalizes a single TIMIT phone according to established conventions.
    Returns (action, normalized_phone)
    Action is one of: DIRECT, REDUCED, SILENCE, REMOVED, UNRESOLVED.
    """
    phone = phone.lower()
    
    # 1. DIRECT: The phone already exactly exists in our CSV
    # (e.g. standard 39 phones + dx + sil)
    if phone in valid_csv_phones:
        return 'DIRECT', phone
        
    # 2. REDUCED: The phone has a standard phonetic reduction
    if phone in TIMIT_REDUCTIONS:
        reduced_phone = TIMIT_REDUCTIONS[phone]
        # Safety check: the reduction MUST be supported by the CSV
        if reduced_phone in valid_csv_phones:
            return 'REDUCED', reduced_phone
        else:
            return 'UNRESOLVED', phone
            
    # 3. SILENCE: Pauses and closures
    if phone in TIMIT_SILENCE:
        sil_phone = TIMIT_SILENCE[phone]
        if sil_phone in valid_csv_phones:
            return 'SILENCE', sil_phone
        else:
            return 'UNRESOLVED', phone
            
    # 4. REMOVED: Glottal stops (q) are conventionally discarded
    if phone == 'q':
        return 'REMOVED', '-'
        
    # 5. UNRESOLVED: Anything else we haven't explicitly handled
    return 'UNRESOLVED', phone

