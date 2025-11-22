"""
Phase 2: Baseline Training
Train full GPT-2 model (no LoRA) on all tasks to establish baseline performance
"""

import torch
from torch.optim import AdamW
from transformers import GPT2Tokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm
import json
from pathlib import Path
from datetime import datetime
import sys

sys.path.insert(0, str(Path(__file__).parent))

from model_utils import load_base_model, get_model_info
from data_utils import prepare_task_data 
from config import DEVICE, TRAINING_CONFIG, RESULTS_DIR, EXPERIMENTS_DIR


def train_epoch(model, dataloader, optimizer, scheduler, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    num_batches = 0
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch_idx, batch in enumerate(progress_bar):
        # Move batch to device
        batch = {k: v.to(device) for k, v in batch.items()}
        
        # Forward pass
        outputs = model(**batch)
        loss = outputs.loss
        
        # Backward pass
        loss.backward()
        
        # Clip gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            TRAINING_CONFIG["max_grad_norm"]
        )
        
        # Optimizer step
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        
        # Track loss
        total_loss += loss.item()
        num_batches += 1
        
        # Update progress bar
        avg_loss = total_loss / num_batches
        progress_bar.set_postfix({"loss": f"{avg_loss:.4f}"})
    
    return total_loss / num_batches


def evaluate(model, dataloader, device):
    """Evaluate model on test set"""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            batch = {k: v.to(device) for k, v in batch.items()}
            
            outputs = model(**batch)
            loss = outputs.loss
            
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    
    # Compute perplexity
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    
    return {
        "loss": avg_loss,
        "perplexity": perplexity
    }


def train_baseline(
    task_name: str,
    task_type: str,
    num_epochs: int = TRAINING_CONFIG["num_epochs"],
    save_dir: Path = None,
):
    """
    Train baseline model on a task
    
    Args:
        task_name: Name of task (gsm8k, arc, etc.)
        task_type: Type (reasoning or control)
        num_epochs: Number of training epochs
        save_dir: Where to save results
    
    Returns:
        Dictionary with training results
    """
    print("\n" + "=" * 70)
    print(f"BASELINE TRAINING: {task_name} ({task_type})")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Create save directory
    if save_dir is None:
        save_dir = EXPERIMENTS_DIR / "phase2_baselines" / task_name
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Load tokenizer
    print("\n[1/6] Loading tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    print("  ✓ Tokenizer loaded")
    
    # Prepare data
    print("\n[2/6] Preparing data...")
    train_dataloader, test_dataloader = prepare_task_data(
        task_name=task_name,
        task_type=task_type,
        tokenizer=tokenizer,
    )
    print(f"  ✓ Train batches: {len(train_dataloader)}")
    print(f"  ✓ Test batches: {len(test_dataloader)}")
    
    # Load model
    print("\n[3/6] Loading base model...")
    model, model_info = load_base_model(device=DEVICE)
    print(f"  ✓ Model parameters: {model_info['total_params_M']:.1f}M")
    
    # Set up optimizer
    print("\n[4/6] Setting up optimizer...")
    optimizer = AdamW(
        model.parameters(),
        lr=TRAINING_CONFIG["learning_rate"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
    )
    
    # Calculate total steps
    total_steps = len(train_dataloader) * num_epochs
    
    # Set up scheduler
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=TRAINING_CONFIG["warmup_steps"],
        num_training_steps=total_steps,
    )
    
    print(f"  ✓ Optimizer: AdamW (lr={TRAINING_CONFIG['learning_rate']})")
    print(f"  ✓ Total training steps: {total_steps}")
    
    # Training loop
    print(f"\n[5/6] Training for {num_epochs} epochs...")
    print("-" * 70)
    
    training_history = {
        "task_name": task_name,
        "task_type": task_type,
        "model_type": "baseline",
        "model_info": model_info,
        "num_epochs": num_epochs,
        "train_losses": [],
        "eval_results": [],
        "start_time": datetime.now().isoformat(),
    }
    
    start_time = datetime.now()
    
    for epoch in range(1, num_epochs + 1):
        print(f"\n--- Epoch {epoch}/{num_epochs} ---")
        
        # Train
        train_loss = train_epoch(
            model, train_dataloader, optimizer, scheduler, DEVICE, epoch
        )
        training_history["train_losses"].append(train_loss)
        
        print(f"  Train loss: {train_loss:.4f}")
        
        # Evaluate
        print(f"\n  Evaluating...")
        eval_results = evaluate(model, test_dataloader, DEVICE)
        eval_results["epoch"] = epoch
        training_history["eval_results"].append(eval_results)
        
        print(f"  Test loss: {eval_results['loss']:.4f}")
        print(f"  Test perplexity: {eval_results['perplexity']:.2f}")
        
        # Save checkpoint
        if epoch == num_epochs:
            checkpoint_path = save_dir / "final_model.pt"
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  ✓ Saved checkpoint: {checkpoint_path}")
    
    end_time = datetime.now()
    training_time = (end_time - start_time).total_seconds()
    
    training_history["end_time"] = end_time.isoformat()
    training_history["training_time_seconds"] = training_time
    training_history["training_time_hours"] = training_time / 3600
    
    # Final evaluation
    print("\n[6/6] Final evaluation...")
    final_results = evaluate(model, test_dataloader, DEVICE)
    training_history["final_results"] = final_results
    
    print(f"\n  Final test loss: {final_results['loss']:.4f}")
    print(f"  Final test perplexity: {final_results['perplexity']:.2f}")
    print(f"\n  Training time: {training_time/3600:.2f} hours")
    
    # Save results
    results_file = save_dir / "training_results.json"
    with open(results_file, "w") as f:
        json.dump(training_history, f, indent=2)
    
    print(f"\n  ✓ Results saved: {results_file}")
    
    # Clean up
    del model
    torch.cuda.empty_cache() if DEVICE == "cuda" else None
    
    print("\n" + "=" * 70)
    print(f"✓ BASELINE TRAINING COMPLETE: {task_name}")
    print("=" * 70)
    
    return training_history


def main():
    """Train baselines on all tasks"""
    print("=" * 70)
    print("PHASE 2: BASELINE EXPERIMENTS")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Tasks to train
    tasks = [
        ("gsm8k", "reasoning"),
        ("arc", "reasoning"),
        ("hotpotqa", "reasoning"),
        ("sst2", "control"),
        ("squad", "control"),
    ]
    
    all_results = {}
    total_start = datetime.now()
    
    for task_name, task_type in tasks:
        try:
            results = train_baseline(task_name, task_type)
            all_results[task_name] = results
            
            print(f"\n✓ Completed: {task_name}")
            print(f"  Time: {results['training_time_hours']:.2f} hours")
            print(f"  Final perplexity: {results['final_results']['perplexity']:.2f}")
            
        except Exception as e:
            print(f"\n✗ FAILED: {task_name}")
            print(f"  Error: {str(e)}")
            all_results[task_name] = {"status": "failed", "error": str(e)}
    
    total_end = datetime.now()
    total_time = (total_end - total_start).total_seconds() / 3600
    
    # Save summary
    summary = {
        "phase": "phase2_baselines",
        "start_time": total_start.isoformat(),
        "end_time": total_end.isoformat(),
        "total_time_hours": total_time,
        "results": all_results,
    }
    
    summary_file = RESULTS_DIR / "phase2_baseline_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "=" * 70)
    print("PHASE 2 SUMMARY")
    print("=" * 70)
    print(f"\nTotal training time: {total_time:.2f} hours")
    print(f"\nResults by task:")
    
    for task_name in all_results:
        if "final_results" in all_results[task_name]:
            perplexity = all_results[task_name]["final_results"]["perplexity"]
            time_hours = all_results[task_name]["training_time_hours"]
            print(f"  {task_name:12s}: perplexity={perplexity:6.2f}, time={time_hours:.2f}h")
        else:
            print(f"  {task_name:12s}: FAILED")
    
    print(f"\n✓ Summary saved: {summary_file}")
    print("=" * 70)
    print("\n✅ PHASE 2 COMPLETE - READY FOR PHASE 3!")
    print("=" * 70)


if __name__ == "__main__":
    main()
