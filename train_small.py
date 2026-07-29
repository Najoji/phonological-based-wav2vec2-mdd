import sys
import torch
import torch.optim as optim
from datasets import load_dataset, Audio
from transformers import Wav2Vec2Processor

# Import existing modular components
from model_demo import MispronunciationModel
from target_generation import (
    FEATURE_GROUPS, 
    load_phoneme_mapping, 
    convert_ipa_to_arpabet, 
    generate_feature_targets
)
from sctc_sb_loss import SCTCSBLoss

def train_sanity_test():
    # 1. Initialization
    print("--- Small Local Training Test ---\n")
    print("Loading processor...")
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
    
    print("Initializing MispronunciationModel...")
    model = MispronunciationModel("facebook/wav2vec2-base")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)
    
    # Freeze CNN feature encoder (already handled by model initialization typically, 
    # but we ensure it here to be safe and true to Wav2Vec2 fine-tuning norms)
    model.wav2vec2.feature_extractor._freeze_parameters()
    
    print("Loading SCTC-SB loss module...")
    criterion = SCTCSBLoss(vocab_path="vocab.json", feature_groups=FEATURE_GROUPS)
    
    print("Loading phoneme mapping...")
    mapping = load_phoneme_mapping("phonological_attributes_v12.csv")
    
    # 2. Setup Optimizer
    # We only pass parameters that require gradients
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Number of trainable parameter tensors: {len(trainable_params)}")
    
    optimizer = optim.AdamW(trainable_params, lr=1e-5)
    
    # Clone the initial classifier weights to prove they changed later
    initial_weights = model.classifier.weight.detach().clone()
    
    print("Generating dummy data (streaming)...")
    import numpy as np
    
    model.train()
    
    print("\nEpoch 1/1\n")
    
    valid_samples_trained = 0
    skipped_samples = 0
    total_loss_accum = 0.0
    
    # 4. Training Loop
    for _ in range(5):
        try:
            # Generate Dummy Targets
            targets = {feat: ["+", "-", "+", "-"] for feat in FEATURE_GROUPS}
            
            # Audio Preprocessing
            dummy_audio = np.random.randn(16000).astype(np.float32)
            raw_audio = torch.tensor(dummy_audio).unsqueeze(0).float()
            
            processed_inputs = processor(
                raw_audio.squeeze().numpy(), 
                sampling_rate=16000,
                return_tensors="pt",         
                padding=True
            )
            input_values = processed_inputs.input_values.to(device)
            
            # Forward pass
            logits = model(input_values)
            
            # Create CTC input length from model logits time dimension T
            T = logits.shape[1]
            input_lengths = torch.tensor([T], dtype=torch.long, device=device)
            
            # Compute SCTC-SB loss
            loss, individual_losses = criterion(logits, targets, input_lengths)
            
            if not torch.isfinite(loss):
                raise ValueError(f"Loss is not finite: {loss.item()}")
                
            # Backward pass & Optimizer Step
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            
            valid_samples_trained += 1
            total_loss_accum += loss.item()
            
            print(f"Sample {valid_samples_trained}/5")
            print(f"Phones: 4 (dummy)")
            print(f"Model time steps: {T}")
            print(f"SCTC-SB Loss: {loss.item():.4f}\n")
            
        except Exception as e:
            print(f"Unexpected error on sample: {e}")
            skipped_samples += 1
            continue

    print("--- Epoch Complete ---\n")
    
    if valid_samples_trained > 0:
        avg_loss = total_loss_accum / valid_samples_trained
        print(f"Average loss: {avg_loss:.4f}")
    print(f"Successful training samples: {valid_samples_trained}")
    print(f"Skipped samples: {skipped_samples}\n")
    
    # 5. Prove that weights changed
    final_weights = model.classifier.weight.detach()
    weight_diff = torch.abs(final_weights - initial_weights).sum().item()
    weights_changed = weight_diff > 0
    
    print(f"Classifier weights changed: {weights_changed}")
    print(f"Weight change magnitude: {weight_diff:.6f}\n")
    
    if valid_samples_trained == 5 and weights_changed:
        print("[SUCCESS] Small training test completed.")
    else:
        print("[WARNING] Test finished, but did not complete 5 valid updates successfully.")

def train_batched_sanity_test():
    print("\n--- Batched Sanity Test ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading processor & model...")
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
    model = MispronunciationModel("facebook/wav2vec2-base").to(device)
    model.wav2vec2.feature_extractor._freeze_parameters()

    criterion = SCTCSBLoss("vocab.json", FEATURE_GROUPS)
    mapping = load_phoneme_mapping("phonological_attributes_v12.csv")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=1e-5)

    print("Generating dummy batched data...")
    import numpy as np
    
    samples_collected = []
    for _ in range(2):
        # 1-second dummy audio
        dummy_audio = np.random.randn(16000).astype(np.float32)
        # dummy target sequence of length 4
        targets = {feat: ["+", "-", "+", "-"] for feat in FEATURE_GROUPS}
        samples_collected.append((dummy_audio, targets))

    # Process batch
    audios = [s[0] for s in samples_collected]
    processed_inputs = processor(audios, sampling_rate=16000, return_tensors="pt", padding=True)
    input_values = processed_inputs.input_values.to(device)

    logits = model(input_values)
    B, T, C = logits.shape
    
    input_lengths = torch.tensor([T, T], dtype=torch.long, device=device) # using padded T
    
    # Merge targets dicts
    batched_targets = {feat: [] for feat in FEATURE_GROUPS}
    for _, tgt_dict in samples_collected:
        for feat in FEATURE_GROUPS:
            batched_targets[feat].append(tgt_dict[feat])

    loss, individual_losses = criterion(logits, batched_targets, input_lengths)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Logits shape: {logits.shape}")
    print(f"B > 1: {B > 1}")
    print(f"Target groups: {len(individual_losses)} (Expected 35)")
    print(f"SCTC-SB Loss finite: {torch.isfinite(loss).item()}")
    
    grad_exists = model.classifier.weight.grad is not None
    print(f"Classifier gradients exist: {grad_exists}")
    
    if grad_exists and torch.isfinite(loss):
        print("\n[SUCCESS] Batched sanity test passed!")
    else:
        print("\n[ERROR] Batched sanity test failed.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    train_sanity_test()
    train_batched_sanity_test()
