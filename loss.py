import torch
import torch.nn as nn
import torch.nn.functional as F

# 35 Phonological features in exact order as target_generation.py
FEATURE_GROUPS = [
    "alveolar", "palatal", "dental", "glottal", "labial", "velar",
    "anterior", "posterior", "retroflex", "mid", "high_v", "low",
    "front", "back", "central", "consonant", "sonorant", "long",
    "short", "vowel", "semivowel", "fricative", "nasal", "stop",
    "approximant", "affricate", "liquid", "continuant",
    "monophthong", "diphthong", "round", "voiced", "bilabial",
    "coronal", "dorsal"
]

def format_targets_for_loss(targets_dict, device=None):
    """
    Converts a dictionary of string sequences ('+' and '-') into numerical PyTorch tensors.
    
    Args:
        targets_dict (dict): Dictionary where keys are feature names and values are 
                             lists of '+' and '-' strings. Example: 
                             {'voiced': ['+', '+', '-'], 'alveolar': ['-', '-', '+']}
        device (torch.device): Device to place the tensors on.
                             
    Returns:
        dict: The same keys, but values are now torch.LongTensors of shape (batch_size, seq_len)
              where '+' maps to 2 and '-' maps to 1.
    """
    formatted_targets = {}
    for feat, sequence in targets_dict.items():
        # '+' becomes 2 (Positive class index relative to the 3 selected logits [Blank, Neg, Pos])
        # '-' becomes 1 (Negative class index relative to the 3 selected logits)
        num_seq = [2 if s == '+' else 1 for s in sequence]
        
        # Convert to tensor and add a batch dimension (batch_size=1)
        tensor_seq = torch.tensor(num_seq, dtype=torch.long, device=device).unsqueeze(0)
        formatted_targets[feat] = tensor_seq
        
    return formatted_targets


class SCTCSBLoss(nn.Module):
    def __init__(self, blank_idx=0, reduction='mean'):
        """
        Spatial Connectionist Temporal Classification - Spatial Block (SCTC-SB) Loss.
        
        Args:
            blank_idx (int): The index of the CTC blank token (typically 0).
            reduction (str): 'mean' or 'sum' for the final CTC loss.
        """
        super().__init__()
        # PyTorch built-in CTC Loss
        # zero_infinity=True prevents infinite loss for short targets
        self.ctc_loss = nn.CTCLoss(blank=blank_idx, reduction=reduction, zero_infinity=True)
        
    def forward(self, logits, target_tensors, input_lengths, target_lengths):
        """
        Calculates the multi-label CTC loss across all 35 phonological features.
        
        Args:
            logits (torch.Tensor): The output from the model. 
                                   Shape: (batch_size, time_steps, 71)
            target_tensors (dict): Dictionary mapping feature names to target tensors.
                                   Each tensor must have shape (batch_size, max_target_length).
            input_lengths (torch.Tensor): Lengths of the inputs (time_steps). Shape: (batch_size,)
            target_lengths (torch.Tensor): Lengths of the targets for each batch item. Shape: (batch_size,)
            
        Returns:
            torch.Tensor: The final aggregated scalar loss.
        """
        # PyTorch CTCLoss expects log_probs of shape (time_steps, batch_size, num_classes)
        # Transpose logits from (batch, time, classes) -> (time, batch, classes)
        logits_t = logits.transpose(0, 1)
        
        total_loss = 0.0
        
        # Iterate through all 35 features
        for i, feat_name in enumerate(FEATURE_GROUPS):
            # Index 1-35 are negative features, 36-70 are positive features
            f_idx = i + 1
            
            # Select the 3 classes relevant to this feature:
            # 0: CTC Blank
            # f_idx: Negative feature state (n_*)
            # f_idx + 35: Positive feature state (p_*)
            indices = torch.tensor([0, f_idx, f_idx + 35], device=logits.device)
            
            # Extract just these 3 classes from the 71-class logits
            # Shape goes from (time, batch, 71) -> (time, batch, 3)
            feature_logits = torch.index_select(logits_t, dim=2, index=indices)
            
            # Convert raw logits to log probabilities as required by CTCLoss
            feature_log_probs = F.log_softmax(feature_logits, dim=2)
            
            # Get the target tensor for this specific feature
            if feat_name not in target_tensors:
                raise ValueError(f"Feature '{feat_name}' missing from target_tensors dict.")
            
            feat_targets = target_tensors[feat_name]
            
            # Calculate CTC Loss for this one feature
            # Fallback to CPU for MPS devices because aten::_ctc_loss is not implemented on MPS yet
            if feature_log_probs.device.type == 'mps':
                loss = self.ctc_loss(
                    feature_log_probs.to('cpu'), 
                    feat_targets.to('cpu'), 
                    input_lengths.to('cpu'), 
                    target_lengths.to('cpu')
                ).to('mps')
            else:
                loss = self.ctc_loss(feature_log_probs, feat_targets, input_lengths, target_lengths)
            # Sum up the losses
            total_loss += loss
            
        # Return the aggregated loss across all 35 features
        return total_loss
