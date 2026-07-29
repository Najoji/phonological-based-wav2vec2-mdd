import os
import sys
import argparse
import time
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import Wav2Vec2Processor

# Local imports
from model_demo import MispronunciationModel
from sctc_sb_loss import SCTCSBLoss
from target_generation import FEATURE_GROUPS
from speech_dataset import SpeechDataset, SpeechCollateFn

def parse_args():
    parser = argparse.ArgumentParser(description="Train SCTC-SB Wav2Vec2 MDD Model")
    
    # Dataset Config
    parser.add_argument("--train_manifest", type=str, help="Path to training manifest CSV")
    parser.add_argument("--val_manifest", type=str, help="Path to validation manifest CSV")
    
    # Training Config
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size (keep small for Wav2Vec2)")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="Output directory for checkpoints")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Max gradient norm for clipping")
    
    # Modes
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--sanity_check", action="store_true", help="Run a tiny real-data sanity test and stop")
    
    return parser.parse_args()

def save_checkpoint(model, optimizer, epoch, train_loss, val_loss, config, filepath, scheduler=None):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
        'config': vars(config)
    }
    if scheduler is not None:
        state['scheduler_state_dict'] = scheduler.state_dict()
    torch.save(state, filepath)

def run_sanity_check(args, model, processor, criterion, device):
    print("\n===== GPU/REAL-DATA SANITY CHECK =====")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Batch size: {args.batch_size}")
    
    if not args.train_manifest or not os.path.exists(args.train_manifest):
        print("ERROR: Training manifest required for sanity check.")
        sys.exit(1)
        
    dataset = SpeechDataset(args.train_manifest)
    if len(dataset) == 0:
        print("ERROR: No valid samples in manifest.")
        sys.exit(1)
        
    collate_fn = SpeechCollateFn(processor)
    # Take just 2-4 items for a single batch
    batch_items = [dataset[i] for i in range(min(args.batch_size, len(dataset)))]
    batch = collate_fn(batch_items)
    
    input_values = batch['input_values'].to(device)
    attention_mask = batch['attention_mask'].to(device) if batch['attention_mask'] is not None else None
    
    print(f"input_values shape: {input_values.shape}")
    
    model.train()
    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate)
    
    logits = model(input_values, attention_mask=attention_mask)
    print(f"model logits shape: {logits.shape}")
    
    # Compute true lengths after Wav2Vec2 conv encoder downsampling
    if attention_mask is not None:
        valid_lengths = attention_mask.sum(dim=-1)
    else:
        valid_lengths = torch.full((input_values.shape[0],), input_values.shape[1], dtype=torch.long, device=device)
        
    input_lengths = model.wav2vec2._get_feat_extract_output_lengths(valid_lengths).to(device)
    
    print(f"Number of feature groups: {len(FEATURE_GROUPS)}")
    print(f"Input lengths: {input_lengths.tolist()}")
    
    loss, individual_losses = criterion(logits, batch['target_dict'], input_lengths)
    
    is_finite = torch.isfinite(loss).item()
    print(f"SCTC-SB loss: {loss.item():.4f}")
    print(f"Loss finite: {is_finite}")
    
    optimizer.zero_grad()
    loss.backward()
    
    grad_exists = model.classifier.weight.grad is not None
    print(f"Classifier gradient exists: {grad_exists}")
    
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
    optimizer.step()
    print("Optimizer step completed: True")
    
    if torch.cuda.is_available():
        print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        print(f"GPU memory reserved:  {torch.cuda.memory_reserved() / 1e9:.2f} GB")
        
    if is_finite and grad_exists:
        print("\nSANITY CHECK PASSED")
    else:
        print("\nSANITY CHECK FAILED")
        
    sys.exit(0)

def main():
    args = parse_args()
    
    # 1. Device Selection
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Selected device: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
        
    # 2. Initialization
    print("\n===== TRAINING CONFIGURATION =====")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Train manifest: {args.train_manifest}")
    print(f"Validation manifest: {args.val_manifest}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Number of workers: {args.num_workers}")
    print(f"Output directory: {args.output_dir}")
    
    print("\nLoading processor and model...")
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
    model = MispronunciationModel("facebook/wav2vec2-base")
    
    # Verify Architecture Restrictions
    if model.classifier.out_features != 71:
        raise RuntimeError("Model output dimension is not 71! Aborting.")
        
    # Freeze CNN feature encoder
    model.wav2vec2.feature_extractor._freeze_parameters()
    
    model.to(device)
    
    trainable_params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params_count = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params_count:,}")
    print(f"Total parameters: {total_params_count:,}")
    
    # Initialize SCTC-SB criterion
    print("Loading SCTC-SB criterion...")
    criterion = SCTCSBLoss("vocab.json", FEATURE_GROUPS)
    
    # 3. Sanity Check Mode
    if args.sanity_check:
        run_sanity_check(args, model, processor, criterion, device)
        
    # 4. Real Training Mode
    if not args.train_manifest or not args.val_manifest:
        print("ERROR: --train_manifest and --val_manifest are required for full training.")
        sys.exit(1)
        
    print("\nLoading datasets...")
    train_dataset = SpeechDataset(args.train_manifest)
    val_dataset = SpeechDataset(args.val_manifest)
    print(f"\nTraining samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    collate_fn = SpeechCollateFn(processor)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                              num_workers=args.num_workers, collate_fn=collate_fn, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, 
                            num_workers=args.num_workers, collate_fn=collate_fn)
                            
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=args.learning_rate)
    
    # Simple configurable scheduler (StepLR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    start_epoch = 1
    best_val_loss = float('inf')
    
    # 5. Resume Support
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        else:
            print("Warning: Scheduler state not found in checkpoint. Starting fresh for scheduler.")
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('val_loss', float('inf'))
        print(f"Resumed at epoch {start_epoch}")
        
    # 6. Training Loop
    print("\nStarting Training...")
    os.makedirs(args.output_dir, exist_ok=True)
    
    history_file = os.path.join(args.output_dir, "training_history.csv")
    if not args.resume or not os.path.exists(history_file):
        with open(history_file, "w", encoding="utf-8") as f:
            f.write("epoch,train_loss,val_loss,learning_rate,epoch_time_seconds\n")
    
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start_time = time.time()
        model.train()
        total_train_loss = 0.0
        train_batches = 0
        skipped_train_batches = 0
        skipped_val_batches = 0
        
        for batch_idx, batch in enumerate(train_loader):
            input_values = batch['input_values'].to(device)
            attention_mask = batch['attention_mask'].to(device) if batch['attention_mask'] is not None else None
            
            optimizer.zero_grad()
            
            logits = model(input_values, attention_mask=attention_mask)
            
            # Compute input lengths for CTC
            if attention_mask is not None:
                valid_lengths = attention_mask.sum(dim=-1)
            else:
                valid_lengths = torch.full((input_values.shape[0],), input_values.shape[1], dtype=torch.long, device=device)
            input_lengths = model.wav2vec2._get_feat_extract_output_lengths(valid_lengths).to(device)
            
            loss, _ = criterion(logits, batch['target_dict'], input_lengths)
            
            # Gradient Safety
            if not torch.isfinite(loss):
                print(f"\nWARNING: Non-finite loss detected in batch {batch_idx}! Utterances: {batch['utterance_ids']}")
                print("Skipping this batch to maintain stability.")
                skipped_train_batches += 1
                continue
                
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
            optimizer.step()
            
            total_train_loss += loss.item()
            train_batches += 1
            
            if batch_idx % 10 == 0:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"Epoch {epoch} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f} | LR: {current_lr:.8f}")
                
        avg_train_loss = total_train_loss / max(1, train_batches)
        
        # 7. Validation Loop
        model.eval()
        total_val_loss = 0.0
        val_batches = 0
        
        print("Running validation...")
        with torch.no_grad():
            for batch in val_loader:
                input_values = batch['input_values'].to(device)
                attention_mask = batch['attention_mask'].to(device) if batch['attention_mask'] is not None else None
                
                logits = model(input_values, attention_mask=attention_mask)
                
                if attention_mask is not None:
                    valid_lengths = attention_mask.sum(dim=-1)
                else:
                    valid_lengths = torch.full((input_values.shape[0],), input_values.shape[1], dtype=torch.long, device=device)
                input_lengths = model.wav2vec2._get_feat_extract_output_lengths(valid_lengths).to(device)
                
                loss, _ = criterion(logits, batch['target_dict'], input_lengths)
                
                if torch.isfinite(loss):
                    total_val_loss += loss.item()
                    val_batches += 1
                else:
                    skipped_val_batches += 1
                    
        avg_val_loss = total_val_loss / max(1, val_batches)
        
        # Scheduler step
        scheduler.step()
        
        epoch_duration = time.time() - epoch_start_time
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"\n===== EPOCH {epoch} SUMMARY =====")
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Validation Loss: {avg_val_loss:.4f}")
        print(f"Learning Rate: {current_lr:.8f}")
        print(f"Best Validation Loss: {min(avg_val_loss, best_val_loss):.4f}")
        print(f"Epoch Time: {epoch_duration / 60.0:.2f} minutes")
        print(f"Skipped non-finite training batches: {skipped_train_batches}")
        print(f"Skipped non-finite validation batches: {skipped_val_batches}")
        
        # 8. Checkpoint Saving
        latest_path = os.path.join(args.output_dir, "checkpoint_latest.pt")
        save_checkpoint(model, optimizer, epoch, avg_train_loss, avg_val_loss, args, latest_path, scheduler)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_path = os.path.join(args.output_dir, "checkpoint_best.pt")
            save_checkpoint(model, optimizer, epoch, avg_train_loss, avg_val_loss, args, best_path, scheduler)
            print("\nNEW BEST MODEL")
        else:
            print("\nBest model remains from an earlier epoch.")
            
        # Append to history
        with open(history_file, "a", encoding="utf-8") as f:
            f.write(f"{epoch},{avg_train_loss:.4f},{avg_val_loss:.4f},{current_lr:.8f},{epoch_duration:.2f}\n")
            
if __name__ == "__main__":
    main()
