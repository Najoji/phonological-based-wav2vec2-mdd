import json
import torch
import torch.nn as nn

def load_feature_indices(vocab_path, feature_groups):
    """
    Loads vocab.json and determines the blank, negative, and positive indices 
    for each of the 35 feature groups.
    
    Returns:
        tuple: (blank_index, dict mapping feature -> {'n': n_idx, 'p': p_idx})
    """
    with open(vocab_path, 'r', encoding='utf-8') as f:
        vocab = json.load(f)
        
    blank_index = vocab.get("<pad>")
    if blank_index is None:
        raise ValueError("Vocabulary is missing '<pad>' for CTC blank.")
        
    feature_indices = {}
    
    for feat in feature_groups:
        n_key = "n_" + feat
        p_key = "p_" + feat
        
        if n_key not in vocab or p_key not in vocab:
            raise ValueError(f"Feature '{feat}' is missing from vocab.json (needs {n_key} and {p_key}).")
            
        feature_indices[feat] = {
            'n': vocab[n_key],
            'p': vocab[p_key]
        }
        
    return blank_index, feature_indices

def encode_feature_targets(target_sequence):
    """
    Converts a sequence of '+', '-', and '0' into local CTC target labels.
    
    CTC Problem mapping:
    0 = Blank
    1 = Negative
    2 = Positive
    
    Args:
        target_sequence (list): A list of '+', '-', or '0'
        
    Returns:
        torch.Tensor: Encoded targets of shape (length,)
    """
    encoded = []
    for state in target_sequence:
        if state == '-':
            encoded.append(1)
        elif state == '+':
            encoded.append(2)
        elif state == '0':
            # The user requested detecting neutral states explicitly
            raise ValueError(f"Neutral state '0' detected in target sequence! "
                             f"Please inspect handling of '0' before proceeding.")
        else:
            raise ValueError(f"Unknown target state: '{state}'")
            
    # Safety check: CTC targets must never contain blank (0)
    for v in encoded:
        assert v != 0, "CTC target sequence contains a blank label!"
        
    return torch.tensor(encoded, dtype=torch.long)

class SCTCSBLoss(nn.Module):
    """
    SCTC-SB Loss: Spatial CTC for Sequence-Based mispronunciation detection.
    Computes 35 separate CTC losses (one for each feature) and combines them.
    """
    def __init__(self, vocab_path, feature_groups):
        super().__init__()
        self.feature_groups = feature_groups
        self.blank_index, self.feature_indices = load_feature_indices(vocab_path, feature_groups)
        
        # We compute CTC loss with reduction='sum' internally, 
        # and we can normalize by batch size later if desired.
        # 0 is the local blank index for the 3-class problem.
        self.ctc_loss = nn.CTCLoss(blank=0, reduction='sum', zero_infinity=True)

    def forward(self, logits, target_dict, input_lengths):
        """
        Args:
            logits: Tensor of shape [B, T, 71]
            target_dict: Dict mapping feature name to list of '+' / '-' states (length N)
            input_lengths: Tensor of shape [B] representing the valid time steps for each batch item
            
        Returns:
            tuple: (total_sctc_loss, dict of individual feature losses)
        """
        B, T, C = logits.shape
        
        # Safety checks
        assert C == 71, f"Expected logits last dimension to be 71, got {C}"
        assert len(self.feature_groups) == 35, f"Expected 35 feature groups, got {len(self.feature_groups)}"
        
        # Ensure we have targets for all features
        for feat in self.feature_groups:
            assert feat in target_dict, f"Missing targets for feature '{feat}'"
            
        total_loss = 0.0
        individual_losses = {}
        
        for feat in self.feature_groups:
            # 1. Target encoding for this feature
            # In a batched setting, target_dict[feat] would be a list of lists.
            # For simplicity in this implementation, we assume batch size 1 or 
            # target_dict[feat] is a flattened 1D list across the batch.
            # To support B > 1 properly, we expect target_dict[feat] to be a list of B sequences.
            
            # For now, let's assume B=1 or that target_dict is formatted appropriately
            # We'll flatten targets and compute target_lengths.
            
            # Check if target_dict[feat] is a list of lists (batch) or a single list
            if len(target_dict[feat]) > 0 and isinstance(target_dict[feat][0], list):
                # Batched
                assert len(target_dict[feat]) == B, f"Expected {B} target sequences for feature {feat}, got {len(target_dict[feat])}"
                batch_targets = []
                target_lengths = []
                for seq in target_dict[feat]:
                    encoded_seq = encode_feature_targets(seq)
                    batch_targets.append(encoded_seq)
                    target_lengths.append(len(encoded_seq))
                    assert len(encoded_seq) <= T, f"Target length {len(encoded_seq)} > input length {T}"
                targets_tensor = torch.cat(batch_targets).to(logits.device)
                target_lengths = torch.tensor(target_lengths, dtype=torch.long, device=logits.device)
            else:
                # Single item batch
                assert B == 1, f"Received single target sequence for feature {feat} but batch size is {B}"
                encoded_seq = encode_feature_targets(target_dict[feat])
                targets_tensor = encoded_seq.to(logits.device)
                target_lengths = torch.tensor([len(encoded_seq)], dtype=torch.long, device=logits.device)
                assert len(encoded_seq) <= T, f"Target length {len(encoded_seq)} > input length {T}"
                
            # 2. Extract per-feature logits: [B, T, 3]
            n_idx = self.feature_indices[feat]['n']
            p_idx = self.feature_indices[feat]['p']
            
            # Select indices: [blank, negative, positive]
            indices_to_select = torch.tensor([self.blank_index, n_idx, p_idx], device=logits.device)
            feature_logits = torch.index_select(logits, dim=-1, index=indices_to_select)
            
            # 3. Apply log_softmax over the 3 classes
            log_probs = torch.nn.functional.log_softmax(feature_logits, dim=-1)
            
            # 4. Transpose to [T, B, 3] for PyTorch CTCLoss
            log_probs = log_probs.transpose(0, 1)
            
            # 5. Compute CTC Loss
            loss = self.ctc_loss(log_probs, targets_tensor, input_lengths, target_lengths)
            
            # SCTC-SB objective: Add the negative log likelihoods (which CTCLoss returns)
            # The sum over features corresponds to the product of conditional probabilities
            # (assuming conditional independence between features given the hidden states).
            total_loss = total_loss + loss
            individual_losses[feat] = loss.item()
            
        # We explicitly divide by the batch size to normalize across the batch.
        # The CTCLoss was initialized with reduction='sum', so this gives the mean loss per sequence.
        total_loss = total_loss / B
        for k in individual_losses:
            individual_losses[k] /= B
            
        return total_loss, individual_losses

# ==========================================
# TEST AND DEMONSTRATION
# ==========================================
if __name__ == "__main__":
    from target_generation import FEATURE_GROUPS
    
    print("--- 1. Testing Feature Index Mapping ---")
    blank_idx, feature_indices = load_feature_indices("vocab.json", FEATURE_GROUPS)
    print(f"Blank index = {blank_idx}")
    print(f"Total features mapped = {len(feature_indices)}")
    
    # Print a few mappings for verification
    print("\nMapping verification for a few features:")
    for feat in ["voiced", "alveolar", "labial"]:
        print(f"{feat}:")
        print(f"  blank = {blank_idx}")
        print(f"  negative = {feature_indices[feat]['n']}")
        print(f"  positive = {feature_indices[feat]['p']}")
        
    print("\n--- 2. Testing Isolated Target Encoding ---")
    fake_target = ["+", "-", "+", "-", "-"]
    encoded = encode_feature_targets(fake_target)
    print(f"Fake Target Sequence : {fake_target}")
    print(f"Encoded CTC Targets  : {encoded.tolist()}")
    
    print("\n--- 3. Testing SCTC-SB Forward & Backward Pass ---")
    
    B, T, C = 1, 100, 71
    # Create fake logits requiring gradients
    fake_logits = torch.randn(B, T, C, requires_grad=True)
    
    # Create fake valid targets for all 35 features
    fake_target_dict = {}
    for feat in FEATURE_GROUPS:
        # Just alternate some +'s and -'s. Length = 10
        fake_target_dict[feat] = ["+", "-", "+", "-", "+", "-", "+", "-", "+", "-"]
        
    input_lengths = torch.tensor([T], dtype=torch.long)
    
    # Initialize Loss
    criterion = SCTCSBLoss("vocab.json", FEATURE_GROUPS)
    
    # Forward pass
    total_loss, individual_losses = criterion(fake_logits, fake_target_dict, input_lengths)
    
    print(f"Input logits shape: {fake_logits.shape}")
    print(f"Number of feature groups: {len(individual_losses)}")
    print(f"Final SCTC-SB loss: {total_loss.item():.4f}")
    
    print("\nExample individual CTC losses:")
    for feat in FEATURE_GROUPS[:5]:
        print(f"  {feat:10s} : {individual_losses[feat]:.4f}")
        
    # Backward pass
    total_loss.backward()
    
    if fake_logits.grad is not None:
        print("\n[SUCCESS] Gradient test passed! fake_logits.grad exists.")
        print(f"Gradient shape: {fake_logits.grad.shape}")
    else:
        print("\n[ERROR] Gradient test failed. No gradients found.")
