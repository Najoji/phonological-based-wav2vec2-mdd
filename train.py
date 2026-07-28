import os
import sys
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset
from datasets import load_dataset, Audio
from transformers import Wav2Vec2Processor
from tqdm import tqdm

# Import our existing components
from model_demo import MispronunciationModel
from target_generation import load_phoneme_mapping, convert_ipa_to_arpabet, generate_feature_targets
from loss import SCTCSBLoss, FEATURE_GROUPS
from preprocess_timit import TimitDataset
# Set random seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ==========================================
# 1. DATASET
# ==========================================
class L2ArcticIterableDataset(IterableDataset):
    def __init__(self, split="scripted", target_sample_rate=16000, mapping=None, max_items=None):
        super().__init__()
        self.target_sample_rate = target_sample_rate
        self.mapping = mapping
        self.max_items = max_items
        
        print(f"Initializing dataset stream for split: {split}")
        # Load HuggingFace dataset in streaming mode
        self.hf_dataset = load_dataset("KoelLabs/L2Arctic", split=split, streaming=True, token=True)
        # Resample audio on the fly
        self.hf_dataset = self.hf_dataset.cast_column("audio", Audio(sampling_rate=target_sample_rate))

    def __iter__(self):
        count = 0
        for item in self.hf_dataset:
            if self.max_items is not None and count >= self.max_items:
                break
                
            human_ipa = item.get("ipa", "")
            if not human_ipa:
                continue
                
            # Convert IPA to ARPAbet and then to 35 feature sequences
            converted_phones, unsupported = convert_ipa_to_arpabet(human_ipa)
            if unsupported or not converted_phones:
                continue
                
            # Generate targets dictionary (e.g. {'alveolar': ['+', '-', ...]})
            targets_dict = generate_feature_targets(converted_phones, self.mapping)
            
            # Yield raw audio array and targets
            audio_array = item["audio"]["array"]
            yield {
                "raw_audio": audio_array,
                "targets_dict": targets_dict,
                "target_len": len(converted_phones)
            }
            count += 1

# ==========================================
# 2. COLLATE FUNCTION
# ==========================================
class PhonologicalCollate:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        raw_audios = [item["raw_audio"] for item in batch]
        
        # 1. Process and pad audio
        processed = self.processor(
            raw_audios,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True
        )
        
        input_values = processed.input_values
        attention_mask = processed.get("attention_mask", None)
        
        # Calculate unpadded lengths for the audio inputs
        input_lengths = torch.tensor([len(audio) for audio in raw_audios], dtype=torch.long)
        
        # 2. Process and pad targets
        target_lengths = torch.tensor([item["target_len"] for item in batch], dtype=torch.long)
        
        padded_targets_dict = {}
        for feat in FEATURE_GROUPS:
            feat_tensors = []
            for item in batch:
                # '+' becomes 2 (Positive class), '-' becomes 1 (Negative class)
                num_seq = [2 if s == '+' else 1 for s in item["targets_dict"][feat]]
                feat_tensors.append(torch.tensor(num_seq, dtype=torch.long))
            
            # Pad the target sequences. 
            # Note: We pad with 0, but nn.CTCLoss uses `target_lengths` to completely ignore padding values.
            padded_seq = torch.nn.utils.rnn.pad_sequence(feat_tensors, batch_first=True, padding_value=0)
            padded_targets_dict[feat] = padded_seq
            
        return {
            "input_values": input_values,
            "attention_mask": attention_mask,
            "input_lengths": input_lengths,
            "target_tensors": padded_targets_dict,
            "target_lengths": target_lengths
        }

# ==========================================
# 3. MAIN TRAINING LOOP
# ==========================================
def main(args):
    set_seed(42)
    
    # Setup Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Load resources
    model_name = "facebook/wav2vec2-base"
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    mapping = load_phoneme_mapping("phonological_attributes_v12.csv")
    
    # Initialize Datasets and DataLoaders
    # Note: Using small batch_size (e.g. 4) as wav2vec2 consumes a lot of VRAM.
    if args.dataset == "l2arctic":
        train_dataset = L2ArcticIterableDataset(split="scripted", mapping=mapping, max_items=args.debug_limit)
        val_dataset = L2ArcticIterableDataset(split="spontaneous", mapping=mapping, max_items=args.debug_limit)
    elif args.dataset == "timit":
        if not args.timit_path:
            raise ValueError("--timit_path must be specified when using the TIMIT dataset")
        
        # Check if TIMIT directory has standard TRAIN / TEST structure
        train_path = os.path.join(args.timit_path, "TRAIN")
        if not os.path.exists(train_path):
            train_path = os.path.join(args.timit_path, "train")
            if not os.path.exists(train_path):
                train_path = args.timit_path
                
        test_path = os.path.join(args.timit_path, "TEST")
        if not os.path.exists(test_path):
            test_path = os.path.join(args.timit_path, "test")
            if not os.path.exists(test_path):
                test_path = args.timit_path
                
        train_dataset = TimitDataset(root_dir=train_path, mapping=mapping, max_items=args.debug_limit)
        val_dataset = TimitDataset(root_dir=test_path, mapping=mapping, max_items=args.debug_limit)
        
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, collate_fn=PhonologicalCollate(processor))
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, collate_fn=PhonologicalCollate(processor))

    # Initialize Model and Loss
    model = MispronunciationModel(pretrained_model_name=model_name).to(device)
    loss_fn = SCTCSBLoss().to(device)
    
    # Initialize Optimizer
    # The paper explicitly states: AdamW, 1e-4 initial LR, 0.005 weight decay.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.005)

    print("\n--- Starting Training ---")
    best_val_loss = float('inf')

    for epoch in range(args.epochs):
        model.train()
        total_train_loss = 0.0
        train_steps = 0
        
        # Training Pass
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]")
        for batch in pbar:
            optimizer.zero_grad()
            
            input_values = batch["input_values"].to(device)
            attention_mask = batch.get("attention_mask", None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
                
            input_lengths = batch["input_lengths"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            
            # Move all target tensors to device
            target_tensors = {k: v.to(device) for k, v in batch["target_tensors"].items()}
            
            # Forward pass
            logits = model(input_values=input_values, attention_mask=attention_mask)
            
            # Calculate actual output lengths for CTC loss (wav2vec2 reduces temporal dimension)
            # Wav2Vec2 has a helper to calculate the exact subsampled sequence lengths.
            ctc_input_lengths = model.wav2vec2._get_feat_extract_output_lengths(input_lengths)
            
            # Calculate SCTC-SB Loss
            loss = loss_fn(logits, target_tensors, ctc_input_lengths, target_lengths)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item()
            train_steps += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
        avg_train_loss = total_train_loss / train_steps if train_steps > 0 else 0
        
        # Validation Pass
        model.eval()
        total_val_loss = 0.0
        val_steps = 0
        
        with torch.no_grad():
            pbar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Val  ]")
            for batch in pbar_val:
                input_values = batch["input_values"].to(device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)
                    
                input_lengths = batch["input_lengths"].to(device)
                target_lengths = batch["target_lengths"].to(device)
                target_tensors = {k: v.to(device) for k, v in batch["target_tensors"].items()}
                
                logits = model(input_values=input_values, attention_mask=attention_mask)
                ctc_input_lengths = model.wav2vec2._get_feat_extract_output_lengths(input_lengths)
                
                loss = loss_fn(logits, target_tensors, ctc_input_lengths, target_lengths)
                total_val_loss += loss.item()
                val_steps += 1
                pbar_val.set_postfix({"val_loss": f"{loss.item():.4f}"})
                
        avg_val_loss = total_val_loss / val_steps if val_steps > 0 else 0
        
        print(f"Epoch {epoch+1} Summary: Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        # Checkpoint Saving
        if avg_val_loss < best_val_loss and val_steps > 0:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "best_model_checkpoint.pt")
            print(" -> Saved new best model checkpoint!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Phonological MDD SCTC-SB Model")
    parser.add_argument("--dataset", type=str, default="l2arctic", choices=["l2arctic", "timit"], help="Which dataset to use")
    parser.add_argument("--timit_path", type=str, default="", help="Path to the TIMIT dataset directory (required if dataset is timit)")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size (keep small due to wav2vec2 VRAM usage)")
    parser.add_argument("--debug_limit", type=int, default=None, help="Limit number of samples for dry-run testing")
    args = parser.parse_args()
    
    main(args)
