"""
Bonus Experiment: GPT-2 Medium Validation
Validate that findings scale to larger models (355M params)
"""

import torch
from torch.optim import AdamW
from transformers import GPT2Tokenizer, GPT2LMHeadModel, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
import json
from pathlib import Path
from datetime import datetime
import sys
import os

# Set memory allocation strategy before any CUDA operations
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'

sys.path.insert(0, str(Path(__file__).parent))

from data_utils import prepare_task_data
from config import DEVICE, TRAINING_CONFIG, RESULTS_DIR, EXPERIMENTS_DIR


def get_model_info(model):
    """Get model parameter info"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_percent": 100 * trainable_params / total_params,
        "total_params_M": total_params / 1e6,
        "trainable_params_M": trainable_params / 1e6,
    }


def load_gpt2_medium_with_lora(rank=8):
    """Load GPT-2 Medium with LoRA"""
    print(f"\nLoading GPT-2 Medium with LoRA (rank={rank})...")
    
    # Load base model
    base_model = GPT2LMHeadModel.from_pretrained("gpt2-medium")
    
    # Create LoRA config
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=2*rank,
        lora_dropout=0.1,
        target_modules=["c_attn", "c_proj", "c_fc"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    # Apply LoRA
    model = get_peft_model(base_model, lora_config)
    model = model.to(DEVICE)
    
    info = get_model_info(model)
    
    print(f"  ✓ LoRA rank: {rank}")
    print(f"  ✓ Total parameters: {info['total_params_M']:.1f}M")
    print(f"  ✓ Trainable parameters: {info['trainable_params_M']:.2f}M ({info['trainable_percent']:.2f}%)")
    print(f"  ✓ Device: {DEVICE}")
    
    return model, info, lora_config


def train_and_evaluate(model, train_dataloader, test_dataloader, device, num_epochs=5):
    """Train and evaluate model with gradient accumulation for memory efficiency"""
    
    # Use gradient accumulation
    gradient_accumulation_steps = 8  # Accumulate over 8 batches
    
    optimizer = AdamW(
        model.parameters(),
        lr=TRAINING_CONFIG["learning_rate"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
    )
    
    total_steps = len(train_dataloader) * num_epochs // gradient_accumulation_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=TRAINING_CONFIG["warmup_steps"],
        num_training_steps=total_steps,
    )
    
    training_history = {
        "train_losses": [],
        "eval_results": [],
    }
    
    for epoch in range(1, num_epochs + 1):
        # Train
        model.train()
        total_loss = 0
        num_batches = 0
        
        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch}/{num_epochs}")
        optimizer.zero_grad()
        
        for idx, batch in enumerate(progress_bar):
            batch = {k: v.to(device) for k, v in batch.items()}
            
            outputs = model(**batch)
            loss = outputs.loss / gradient_accumulation_steps  # Scale loss
            
            loss.backward()
            
            # Only update weights every gradient_accumulation_steps
            if (idx + 1) % gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), TRAINING_CONFIG["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            
            total_loss += loss.item() * gradient_accumulation_steps  # Unscale for logging
            num_batches += 1
            
            progress_bar.set_postfix({"loss": f"{total_loss/num_batches:.4f}"})
            
            # Clear cache periodically
            if idx % 50 == 0:
                torch.cuda.empty_cache()
        
        # Final update if there are remaining gradients
        if len(train_dataloader) % gradient_accumulation_steps != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAINING_CONFIG["max_grad_norm"])
            optimizer.step()
            optimizer.zero_grad()
        
        train_loss = total_loss / num_batches
        training_history["train_losses"].append(train_loss)
        
        # Evaluate
        model.eval()
        eval_loss = 0
        eval_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(test_dataloader, desc="Evaluating"):
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                eval_loss += outputs.loss.item()
                eval_batches += 1
        
        avg_eval_loss = eval_loss / eval_batches
        perplexity = torch.exp(torch.tensor(avg_eval_loss)).item()
        
        eval_result = {
            "epoch": epoch,
            "loss": avg_eval_loss,
            "perplexity": perplexity,
        }
        training_history["eval_results"].append(eval_result)
        
        print(f"\n  Epoch {epoch}/{num_epochs}:")
        print(f"    Train loss: {train_loss:.4f}")
        print(f"    Test loss: {avg_eval_loss:.4f}")
        print(f"    Test perplexity: {perplexity:.2f}")
        
        # Clear cache after each epoch
        torch.cuda.empty_cache()
    
    return training_history


def run_experiment(task_name, task_type, rank=8):
    """Run single LoRA experiment"""
    
    print("\n" + "="*70)
    print(f"EXPERIMENT: GPT-2 Medium | {task_name} | LoRA rank {rank}")
    print("="*70)
    
    save_dir = EXPERIMENTS_DIR / "gpt2_medium_validation" / task_name / "lora" / f"rank_{rank}"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Load tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2-medium")
    tokenizer.pad_token = tokenizer.eos_token
    
    # Prepare data - use the existing prepare_task_data function but with modified batch_size
    print("\nPreparing data with batch_size=1 for memory efficiency...")
    
    # Temporarily override batch size
    original_batch_size = TRAINING_CONFIG.get("batch_size", 8)
    TRAINING_CONFIG["batch_size"] = 1  # Use batch size of 1
    
    train_dataloader, test_dataloader = prepare_task_data(
        task_name=task_name,
        task_type=task_type,
        tokenizer=tokenizer,
    )
    
    # Restore original batch size
    TRAINING_CONFIG["batch_size"] = original_batch_size
    
    print(f"  ✓ Train batches: {len(train_dataloader)}")
    print(f"  ✓ Test batches: {len(test_dataloader)}")
    
    # Load model with LoRA
    model, model_info, lora_config = load_gpt2_medium_with_lora(rank=rank)
    
    # Train
    print(f"\nTraining for {TRAINING_CONFIG['num_epochs']} epochs...")
    print("Using batch_size=1 with gradient accumulation (8 steps)")
    start_time = datetime.now()
    
    training_history = train_and_evaluate(
        model, train_dataloader, test_dataloader, DEVICE, 
        num_epochs=TRAINING_CONFIG['num_epochs']
    )
    
    end_time = datetime.now()
    training_time = (end_time - start_time).total_seconds()
    
    # Save results
    results = {
        "task_name": task_name,
        "task_type": task_type,
        "model": "gpt2-medium",
        "model_type": "lora",
        "lora_rank": rank,
        "model_info": model_info,
        "training_history": training_history,
        "final_results": training_history["eval_results"][-1],
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "training_time_seconds": training_time,
        "training_time_hours": training_time / 3600,
    }
    
    results_file = save_dir / "training_results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Final test perplexity: {results['final_results']['perplexity']:.2f}")
    print(f"✓ Training time: {training_time/3600:.2f} hours")
    print(f"✓ Results saved: {results_file}")
    
    # Cleanup
    del model
    torch.cuda.empty_cache()
    
    return results


def main():
    """Run GPT-2 Medium validation experiments (LoRA only)"""
    
    print("="*70)
    print("GPT-2 MEDIUM VALIDATION (LoRA ONLY)")
    print("Testing if findings scale to larger models (355M params)")
    print("Memory-optimized with batch_size=1 + gradient accumulation")
    print("="*70)
    
    # Clear cache before starting
    torch.cuda.empty_cache()
    
    # Test 2 key tasks: GSM8K (reasoning) and SQuAD (control)
    tasks = [
        ("gsm8k", "reasoning"),
        ("squad", "control"),
    ]
    
    all_results = {}
    total_start = datetime.now()
    
    for task_name, task_type in tasks:
        all_results[task_name] = {}
        
        # LoRA rank 8
        print(f"\n{'='*70}")
        print(f"TASK: {task_name.upper()} - LoRA RANK 8")
        print(f"{'='*70}")
        
        try:
            lora_results = run_experiment(task_name, task_type, rank=8)
            all_results[task_name]["lora_rank_8"] = lora_results
            print(f"\n✓ Completed LoRA rank 8 for {task_name}")
        except Exception as e:
            print(f"\n✗ LoRA failed for {task_name}: {str(e)}")
            import traceback
            traceback.print_exc()
            all_results[task_name]["lora_rank_8"] = {"status": "failed", "error": str(e)}
        
        # Clear cache between tasks
        torch.cuda.empty_cache()
    
    total_end = datetime.now()
    total_time = (total_end - total_start).total_seconds() / 3600
    
    # Save summary
    summary = {
        "experiment": "gpt2_medium_validation",
        "model": "gpt2-medium (355M parameters)",
        "purpose": "Validate that findings scale to larger models (LoRA only)",
        "start_time": total_start.isoformat(),
        "end_time": total_end.isoformat(),
        "total_time_hours": total_time,
        "results": all_results,
    }
    
    summary_file = RESULTS_DIR / "gpt2_medium_validation_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    
    # Print summary
    print("\n" + "="*70)
    print("GPT-2 MEDIUM VALIDATION SUMMARY")
    print("="*70)
    print(f"\nTotal time: {total_time:.2f} hours")
    
    for task_name in all_results:
        print(f"\n{task_name.upper()}:")
        
        if "lora_rank_8" in all_results[task_name] and "final_results" in all_results[task_name]["lora_rank_8"]:
            lora_perp = all_results[task_name]["lora_rank_8"]["final_results"]["perplexity"]
            print(f"  LoRA r=8: {lora_perp:.2f}")
    
    print(f"\n✓ Summary saved: {summary_file}")
    print("\n" + "="*70)
    print("✅ GPT-2 MEDIUM VALIDATION COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()
