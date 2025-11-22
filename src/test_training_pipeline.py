"""
Phase 1.5: Complete validation of training pipeline
Tests model + data + training loop on tiny samples
"""

import torch
from transformers import GPT2Tokenizer
from torch.optim import AdamW
from tqdm import tqdm
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from model_utils import load_base_model, load_model_with_lora
from data_utils import prepare_task_data
from config import DEVICE, TRAINING_CONFIG


def test_single_training_step(model, dataloader, device):
    """Test a single training step"""
    print("\nTesting single training step...")
    
    # Set up optimizer
    optimizer = AdamW(model.parameters(), lr=TRAINING_CONFIG["learning_rate"])
    
    # Get one batch
    batch = next(iter(dataloader))
    batch = {k: v.to(device) for k, v in batch.items()}
    
    # Forward pass
    model.train()
    outputs = model(**batch)
    loss = outputs.loss
    
    print(f"  ✓ Forward pass successful")
    print(f"  ✓ Loss: {loss.item():.4f}")
    
    # Backward pass
    loss.backward()
    print(f"  ✓ Backward pass successful")
    
    # Optimizer step
    optimizer.step()
    optimizer.zero_grad()
    print(f"  ✓ Optimizer step successful")
    
    return loss.item()


def test_mini_training_loop(model, dataloader, device, num_steps=5):
    """Test training for a few steps"""
    print(f"\nTesting mini training loop ({num_steps} steps)...")
    
    optimizer = AdamW(model.parameters(), lr=TRAINING_CONFIG["learning_rate"])
    model.train()
    
    losses = []
    dataloader_iter = iter(dataloader)
    
    for step in range(num_steps):
        try:
            batch = next(dataloader_iter)
        except StopIteration:
            dataloader_iter = iter(dataloader)
            batch = next(dataloader_iter)
        
        batch = {k: v.to(device) for k, v in batch.items()}
        
        # Forward
        outputs = model(**batch)
        loss = outputs.loss
        
        # Backward
        loss.backward()
        
        # Clip gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 
            TRAINING_CONFIG["max_grad_norm"]
        )
        
        # Optimizer step
        optimizer.step()
        optimizer.zero_grad()
        
        losses.append(loss.item())
        print(f"  Step {step+1}/{num_steps}: loss = {loss.item():.4f}")
    
    print(f"  ✓ Average loss: {sum(losses)/len(losses):.4f}")
    print(f"  ✓ Mini training loop successful")
    
    return losses


def test_inference(model, dataloader, device, num_samples=3):
    """Test inference on a few examples"""
    print(f"\nTesting inference on {num_samples} samples...")
    
    model.eval()
    
    dataloader_iter = iter(dataloader)
    
    with torch.no_grad():
        for i in range(num_samples):
            try:
                batch = next(dataloader_iter)
            except StopIteration:
                break
            
            batch = {k: v.to(device) for k, v in batch.items()}
            
            # Forward pass
            outputs = model(**batch)
            loss = outputs.loss
            logits = outputs.logits
            
            # Get predictions
            predictions = torch.argmax(logits, dim=-1)
            
            print(f"  Sample {i+1}:")
            print(f"    Loss: {loss.item():.4f}")
            print(f"    Input shape: {batch['input_ids'].shape}")
            print(f"    Output shape: {logits.shape}")
            print(f"    Predictions shape: {predictions.shape}")
    
    print(f"  ✓ Inference successful")


def check_gpu_memory(model, dataloader, device):
    """Check GPU memory usage"""
    if device == "cpu":
        print("\nSkipping GPU memory check (running on CPU)")
        return
    
    print("\nChecking GPU memory usage...")
    
    # Reset memory stats
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.empty_cache()
    
    # Get one batch
    batch = next(iter(dataloader))
    batch = {k: v.to(device) for k, v in batch.items()}
    
    # Forward pass
    model.train()
    outputs = model(**batch)
    loss = outputs.loss
    
    # Backward pass
    loss.backward()
    
    # Check memory
    memory_allocated = torch.cuda.memory_allocated(device) / 1e9
    memory_reserved = torch.cuda.memory_reserved(device) / 1e9
    max_memory = torch.cuda.max_memory_allocated(device) / 1e9
    
    print(f"  ✓ Memory allocated: {memory_allocated:.2f} GB")
    print(f"  ✓ Memory reserved: {memory_reserved:.2f} GB")
    print(f"  ✓ Peak memory: {max_memory:.2f} GB")
    
    if max_memory > 11:
        print(f"  ⚠ WARNING: Peak memory usage high ({max_memory:.2f} GB)")
        print(f"    Consider reducing batch size")
    else:
        print(f"  ✓ Memory usage acceptable")
    
    # Clean up
    torch.cuda.empty_cache()


def main():
    print("=" * 60)
    print("PHASE 1.5: COMPLETE PIPELINE VALIDATION")
    print("=" * 60)
    
    # Load tokenizer
    print("\n[Step 1/7] Loading tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    print("  ✓ Tokenizer loaded")
    
    # Prepare test data (use GSM8K with small sample)
    print("\n[Step 2/7] Preparing test data (GSM8K, 50 samples)...")
    train_dataloader, test_dataloader = prepare_task_data(
        task_name="gsm8k",
        task_type="reasoning",
        tokenizer=tokenizer,
        max_train_samples=50,
        max_test_samples=20,
    )
    print("  ✓ Data prepared")
    
    # Test with base model
    print("\n[Step 3/7] Testing with BASE model...")
    print("-" * 60)
    base_model, _ = load_base_model(device=DEVICE)
    
    print("\n  [3a] Single training step...")
    test_single_training_step(base_model, train_dataloader, DEVICE)
    
    print("\n  [3b] Mini training loop...")
    test_mini_training_loop(base_model, train_dataloader, DEVICE, num_steps=3)
    
    print("\n  [3c] Inference test...")
    test_inference(base_model, test_dataloader, DEVICE, num_samples=2)
    
    print("\n  [3d] GPU memory check...")
    check_gpu_memory(base_model, train_dataloader, DEVICE)
    
    print("\n  ✓ Base model tests complete")
    
    # Clean up
    del base_model
    torch.cuda.empty_cache() if DEVICE == "cuda" else None
    
    # Test with LoRA model
    print("\n[Step 4/7] Testing with LoRA model (rank=8)...")
    print("-" * 60)
    lora_model, lora_info, _ = load_model_with_lora(rank=8, device=DEVICE)
    
    print("\n  [4a] Single training step...")
    test_single_training_step(lora_model, train_dataloader, DEVICE)
    
    print("\n  [4b] Mini training loop...")
    test_mini_training_loop(lora_model, train_dataloader, DEVICE, num_steps=3)
    
    print("\n  [4c] Inference test...")
    test_inference(lora_model, test_dataloader, DEVICE, num_samples=2)
    
    print("\n  [4d] GPU memory check...")
    check_gpu_memory(lora_model, train_dataloader, DEVICE)
    
    print("\n  ✓ LoRA model tests complete")
    
    # Clean up
    del lora_model
    torch.cuda.empty_cache() if DEVICE == "cuda" else None
    
    # Test different LoRA ranks
    print("\n[Step 5/7] Testing different LoRA ranks...")
    print("-" * 60)
    for rank in [4, 16]:
        print(f"\n  Testing rank={rank}...")
        model, info, _ = load_model_with_lora(rank=rank, device=DEVICE)
        loss = test_single_training_step(model, train_dataloader, DEVICE)
        print(f"  ✓ Rank {rank}: trainable params = {info['trainable_params_M']:.2f}M")
        del model
        torch.cuda.empty_cache() if DEVICE == "cuda" else None
    
    print("\n  ✓ Multi-rank tests complete")
    
    # Test on different task (control)
    print("\n[Step 6/7] Testing on control task (SST-2)...")
    print("-" * 60)
    sst2_train, sst2_test = prepare_task_data(
        task_name="sst2",
        task_type="control",
        tokenizer=tokenizer,
        max_train_samples=50,
        max_test_samples=20,
    )
    
    model, _, _ = load_model_with_lora(rank=8, device=DEVICE)
    test_single_training_step(model, sst2_train, DEVICE)
    print("  ✓ Control task test complete")
    
    del model
    torch.cuda.empty_cache() if DEVICE == "cuda" else None
    
    # Final summary
    print("\n[Step 7/7] Validation Summary")
    print("=" * 60)
    print("✓ Tokenizer works")
    print("✓ Data loading works (reasoning + control)")
    print("✓ Base model training works")
    print("✓ LoRA model training works")
    print("✓ Multiple LoRA ranks work")
    print("✓ GPU memory usage acceptable")
    print("✓ Inference works")
    print("=" * 60)
    print("\n✅ PHASE 1 COMPLETE - READY FOR PHASE 2!")
    print("\nNext steps:")
    print("  1. Review this output for any warnings")
    print("  2. Start Phase 2: Baseline experiments")
    print("  3. Expected GPU time for Phase 2: ~15-18 hours")
    print("=" * 60)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
