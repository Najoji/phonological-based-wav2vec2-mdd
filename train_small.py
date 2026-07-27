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
    
    # 3. Load Dataset
    print("Loading KoelLabs/L2Arctic (streaming)...")
    target_sample_rate = 16000
    dataset = load_dataset("KoelLabs/L2Arctic", split="scripted", streaming=True, token=True)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=target_sample_rate))
    
    model.train()
    
    print("\nEpoch 1/1\n")
    
    valid_samples_trained = 0
    skipped_samples = 0
    total_loss_accum = 0.0
    
    # 4. Training Loop
    for sample in dataset:
        if valid_samples_trained >= 5:
            break
            
        try:
            # Check for IPA
            human_ipa = sample.get("ipa", "")
            if not human_ipa:
                raise ValueError("No IPA annotation found.")
                
            # Convert IPA -> Phones
            converted_phones, unsupported = convert_ipa_to_arpabet(human_ipa)
            if not converted_phones:
                raise ValueError("Converted phone sequence is empty.")
            if unsupported:
                raise ValueError(f"Unsupported IPA symbols found: {unsupported}")
                
            # Generate Targets
            targets = generate_feature_targets(converted_phones, mapping)
            
            # Check for neutral states (which encode_feature_targets does anyway, but we catch it gracefully)
            for feat, seq in targets.items():
                if '0' in seq:
                    raise ValueError(f"Neutral state '0' found in feature {feat}.")
                    
            # Audio Preprocessing
            audio_array = sample["audio"]["array"]
            raw_audio = torch.tensor(audio_array).unsqueeze(0).float()
            
            processed_inputs = processor(
                raw_audio.squeeze().numpy(), 
                sampling_rate=target_sample_rate,
                return_tensors="pt",         
                padding=True
            )
            input_values = processed_inputs.input_values
            
            # Forward pass
            logits = model(input_values)
            
            # Create CTC input length from model logits time dimension T
            T = logits.shape[1]
            input_lengths = torch.tensor([T], dtype=torch.long)
            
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
            print(f"Phones: {len(converted_phones)}")
            print(f"Model time steps: {T}")
            print(f"SCTC-SB Loss: {loss.item():.4f}\n")
            
        except ValueError as e:
            skipped_samples += 1
            # Silently skip and continue hunting for valid samples
            continue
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

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    train_sanity_test()
