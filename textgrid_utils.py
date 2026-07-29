def parse_textgrid_tier(textgrid_path, target_tier="phones"):
    """
    Parses a standard Praat TextGrid file and extracts the text labels from a specific tier.
    Returns a list of dicts: [{'xmin': float, 'xmax': float, 'text': str}]
    Ignores empty interval labels automatically.
    """
    intervals = []
    in_target_tier = False
    
    with open(textgrid_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    current_xmin = None
    current_xmax = None
    
    for line in lines:
        line = line.strip()
        
        # Reset state if we hit a new item (tier)
        if line.startswith('item ['):
            in_target_tier = False
            
        # Check if this tier is the one we want
        if line == f'name = "{target_tier}"':
            in_target_tier = True
            
        if in_target_tier:
            if line.startswith('xmin ='):
                try:
                    current_xmin = float(line.split('=')[1].strip())
                except ValueError:
                    pass
            elif line.startswith('xmax ='):
                try:
                    current_xmax = float(line.split('=')[1].strip())
                except ValueError:
                    pass
            elif line.startswith('text ='):
                # Extract text between quotes
                if '"' in line:
                    # Example: text = "AH0"
                    text = line.split('"', 1)[1].rsplit('"', 1)[0].strip()
                    if text: # Ignore empty strings
                        intervals.append({
                            'xmin': current_xmin if current_xmin is not None else 0.0,
                            'xmax': current_xmax if current_xmax is not None else 0.0,
                            'text': text
                        })
                # Reset xmin/xmax for the next interval in this tier
                current_xmin = None
                current_xmax = None
                
    return intervals
