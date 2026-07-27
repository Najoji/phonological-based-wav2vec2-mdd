import sys
sys.stdout.reconfigure(encoding='utf-8')

import torch
import torch.nn as nn
import torchaudio
from transformers import Wav2Vec2Processor, Wav2Vec2Model

# ==========================================
# 1. MODEL ARCHITECTURE
# ==========================================
class MispronunciationModel(nn.Module):
    def __init__(self, pretrained_model_name="facebook/wav2vec2-base"):
        """
        Initializes the custom model.
        
        Args:
            pretrained_model_name: The Hugging Face model string for the pretrained wav2vec2.
        """
        super().__init__()
        
        # We use Wav2Vec2Model (not ForCTC) because we want the raw hidden states 
        # before any classification head. This allows us to build our own.
        print(f"Loading pretrained Wav2Vec2 model: {pretrained_model_name}")
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(pretrained_model_name)
        
        # Freeze wav2vec2 feature encoder to save memory and avoid catastrophic forgetting
        # (Often in fine-tuning, the convolutional feature extractor is frozen)
        self.wav2vec2.freeze_feature_encoder()
        
        # The hidden size is typically 768 for the 'base' model.
        hidden_size = self.wav2vec2.config.hidden_size
        
        # 71 outputs = (35 phonological features * 2 states) + 1 CTC blank
        num_classes = 71
        
        # Linear layer: Maps the high-dimensional hidden representation (768) 
        # to our target number of classes (71).
        print(f"Initializing linear layer: {hidden_size} -> {num_classes}")
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_values, attention_mask=None):
        """
        Passes the input through the model.
        
        Args:
            input_values: Preprocessed speech waveform (tensor).
            attention_mask: Mask to ignore padded regions (tensor).
            
        Returns:
            logits: Unnormalized predictions of shape [batch_size, time_steps, 71]
        """
        # 1. Pass the inputs to wav2vec2
        outputs = self.wav2vec2(
            input_values=input_values,
            attention_mask=attention_mask
        )
        
        # 2. Extract the hidden representation
        # 'last_hidden_state' has shape: [batch_size, time_steps, hidden_size]
        hidden_states = outputs.last_hidden_state
        print(f"Shape of wav2vec2 hidden representation: {hidden_states.shape}")
        
        # 3. Pass the hidden states through our linear classification layer
        # The linear layer operates on the last dimension.
        # Shape goes from [batch_size, time_steps, hidden_size] -> [batch_size, time_steps, 71]
        logits = self.classifier(hidden_states)
        print(f"Shape of final logits: {logits.shape}")
        
        return logits

# ==========================================
# 2. DATA PROCESSING & EXECUTION
# ==========================================
def main():
    print("--- Starting Mispronunciation Detection Architecture Demo ---")
    
    # Choose the standard base model
    model_name = "facebook/wav2vec2-base"
    
    # The processor handles converting raw audio into the normalized format 
    # expected by the wav2vec2 model.
    print("Loading processor...")
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    
    # Initialize our custom model
    model = MispronunciationModel(pretrained_model_name=model_name)
    
    # ---------------------------------------------------------
    # AUDIO LOADING (Simulated or Real)
    # ---------------------------------------------------------
    # We will simulate 2 seconds of audio at 16,000 Hz (the sample rate wav2vec2 requires).
    # If you have a real file, you would use:
    # waveform, sample_rate = torchaudio.load("your_audio.wav")
    # If sample_rate != 16000, you'd resample it using torchaudio.transforms.Resample
    
    target_sample_rate = 16000
    
    print("\n--- Loading Real Audio Input from L2 Arctic ---")
    from datasets import load_dataset, Audio
    
    # Load dataset in streaming mode so we don't have to download the whole thing
    print("Loading KoelLabs/L2Arctic (streaming)...")
    # We use token=True to automatically use your Hugging Face login or HF_TOKEN env variable
    ds = load_dataset("KoelLabs/L2Arctic", split="scripted", streaming=True, token=True)
    # Resample on the fly to 16000Hz expected by wav2vec2
    ds = ds.cast_column("audio", Audio(sampling_rate=target_sample_rate))
    
    # Get the first item
    first_item = next(iter(ds))
    audio_array = first_item["audio"]["array"]
    
    # Create a PyTorch tensor and add a batch dimension (shape: [1, sequence_length])
    raw_audio = torch.tensor(audio_array).unsqueeze(0).float()
    print(f"Loaded real audio tensor shape: {raw_audio.shape} (1 channel, {raw_audio.shape[1]} samples)")
    
    # ---------------------------------------------------------
    # PREPROCESSING
    # ---------------------------------------------------------
    # The processor expects a 1D array per batch item.
    # It performs zero-mean, unit-variance normalization.
    print("\n--- Preprocessing ---")
    processed_inputs = processor(
        raw_audio.squeeze().numpy(), # Convert to 1D numpy array
        sampling_rate=target_sample_rate,
        return_tensors="pt",         # Return PyTorch tensors
        padding=True
    )
    
    input_values = processed_inputs.input_values
    print(f"Preprocessed 'input_values' shape: {input_values.shape} [batch_size, sequence_length]")
    
    # ---------------------------------------------------------
    # FORWARD PASS
    # ---------------------------------------------------------
    print("\n--- Forward Pass ---")
    # Pass the preprocessed audio through our model
    logits = model(input_values=input_values)
    
    print("\n--- Summary of Output ---")
    print(f"The final logits shape is: {logits.shape}")
    print("  - Batch Size: 1 (We processed 1 audio file)")
    print(f"  - Time Steps: {logits.shape[1]}")
    print("  - Classes: 71 (Our phonological features + CTC blank)")
    
    # ---------------------------------------------------------
    # TARGET GENERATION CHECK
    # ---------------------------------------------------------
    print("\n--- Target Generation from Human IPA ---")
    human_ipa = first_item.get("ipa", "")
    print(f"Dataset Text: {first_item.get('text', '')}")
    print(f"Human IPA: {human_ipa}")
    
    if not human_ipa:
        print("[STOP] No IPA found in this sample.")
        return
        
    from target_generation import (
        load_phoneme_mapping,
        convert_ipa_to_arpabet,
        generate_feature_targets
    )
    
    # 1. Load the CSV mapping
    mapping = load_phoneme_mapping("phonological_attributes_v12.csv")
    
    # 2. Convert IPA to ARPAbet
    converted_phones, unsupported = convert_ipa_to_arpabet(human_ipa)
    print(f"Converted phones: {converted_phones}")
    
    if unsupported:
        print(f"Unsupported IPA symbols found: {unsupported}")
        print("[STOP] Cannot generate targets with unsupported symbols.")
        return
        
    # 3. Generate the 35 parallel feature targets
    targets = generate_feature_targets(converted_phones, mapping)
    
    print("\n--- Complete Phonological Feature Table ---")
    # Determine the column width (at least 3 characters to fit the phoneme names comfortably)
    col_width = 4
    
    # Print header (phoneme names as columns)
    header = f"{'Feature':15s} " + "".join(f"{p:<{col_width}s}" for p in converted_phones)
    print(header)
    
    # Print each of the 35 features
    for feat in targets.keys():
        row_vals = "".join(f"{val:<{col_width}s}" for val in targets[feat])
        print(f"{feat:15s} {row_vals}")
    
    # ---------------------------------------------------------
    # SCTC-SB LOSS CALCULATION
    # ---------------------------------------------------------
    print("\n--- SCTC-SB Loss Computation ---")
    from sctc_sb_loss import SCTCSBLoss
    from target_generation import FEATURE_GROUPS
    
    criterion = SCTCSBLoss(vocab_path="vocab.json", feature_groups=FEATURE_GROUPS)
    
    # Input lengths for CTC are the time dimensions for each item in the batch
    # Since batch size is 1 here, input_lengths is [logits.shape[1]]
    input_lengths = torch.tensor([logits.shape[1]], dtype=torch.long)
    
    total_loss, individual_losses = criterion(logits, targets, input_lengths)
    
    print(f"Total SCTC-SB Loss: {total_loss.item():.4f}")
    
    print("\nExample individual CTC losses:")
    for feat in list(targets.keys())[:5]:
        print(f"  {feat:15s} : {individual_losses[feat]:.4f}")
        
    print("\n--- Sanity Check: Backward Pass ---")
    # To run backward, the model parameters must require gradients.
    # Wav2vec2 parameters usually require grad unless frozen, and our classifier does.
    # We just run backward to verify there are no graph breaks.
    total_loss.backward()
    
    if model.classifier.weight.grad is not None:
        print("[SUCCESS] Backward pass completed! Classifier gradients exist.")
        print(f"Classifier weight gradient shape: {model.classifier.weight.grad.shape}")
    else:
        print("[ERROR] Gradients failed to propagate to the classifier.")

if __name__ == "__main__":
    main()
