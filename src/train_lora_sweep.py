"""
Phase 3: LoRA Rank Sweep
Test different LoRA ranks on all tasks to find compression sensitivity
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

from model_utils import load_model_with_lora, get_model_info
from data_utils import prepare_task_data
from config import DEVICE, TRAINING_CONFIG, RESULTS_DIR, EXPERIMENTS_DIR, LORA_RANKS


def train_epoch(model, dataloader, optimizer, scheduler, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    num_batches = 0
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch in progress_bar:
        batch = {k: v.to(device) for k, v in batch.items()}
        
        outputs = model(**batch)
        loss = outputs.loss
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            TRAINING_CONFIG["max_grad_norm"]
        )
        
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        
        total_loss += loss.item()
        num_batches += 1
        
        avg_loss = total_loss / num_batches
        progress_bar.set_postfix({"loss": f"{avg_loss:.4f}"})
    
    return total_loss / num_batches


def evaluate(model, dataloader, device):
    """Evaluate model"""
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
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    
    return {"loss": avg_loss, "perplexity": perplexity}


def train_lora_rank(
    task_name: str,
    task_type: str,
    rank: int,
    num_epochs: int = TRAINING_CONFIG["num_epochs"],
):
    """
    Train model with specific LoRA rank
    
    Args:
        task_name: Task name
        task_type: Task type (reasoning/control)
        rank: LoRA rank to use
        num_epochs: Number of epochs
    """
    print("\n" + "=" * 70)
    print(f"LoRA TRAINING: {task_name} | Rank {rank}")
    print("=" * 70)
    
    save_dir = EXPERIMENTS_DIR / "phase3_sensitivity" / task_name / f"rank_{rank}"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Load tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    # Prepare data
    print("\nPreparing data...")
    train_dataloader, test_dataloader = prepare_task_data(
        task_name=task_name,
        task_type=task_type,
        tokenizer=tokenizer,
    )
    
    # Load model with LoRA
    print(f"\nLoading model with LoRA rank {rank}...")
    model, model_info, lora_config = load_model_with_lora(rank=rank, device=DEVICE)
    
    # Setup optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=TRAINING_CONFIG["learning_rate"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
    )
    
    total_steps = len(train_dataloader) * num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=TRAINING_CONFIG["warmup_steps"],
        num_training_steps=total_steps,
    )
    
    # Training
    print(f"\nTraining for {num_epochs} epochs...")
    
    training_history = {
        "task_name": task_name,
        "task_type": task_type,
        "model_type": "lora",
        "lora_rank": rank,
        "model_info": model_info,
        "num_epochs": num_epochs,
        "train_losses": [],
        "eval_results": [],
        "start_time": datetime.now().isoformat(),
    }
    
    start_time = datetime.now()
    
    for epoch in range(1, num_epochs + 1):
        print(f"\n--- Epoch {epoch}/{num_epochs} ---")
        
        train_loss = train_epoch(model, train_dataloader, optimizer, scheduler, DEVICE, epoch)
        training_history["train_losses"].append(train_loss)
        
        eval_results = evaluate(model, test_dataloader, DEVICE)
        eval_results["epoch"] = epoch
        training_history["eval_results"].append(eval_results)
        
        print(f"  Train loss: {train_loss:.4f}")
        print(f"  Test loss: {eval_results['loss']:.4f}")
        print(f"  Test perplexity: {eval_results['perplexity']:.2f}")
    
    end_time = datetime.now()
    training_time = (end_time - start_time).total_seconds()
    
    training_history["end_time"] = end_time.isoformat()
    training_history["training_time_seconds"] = training_time
    training_history["training_time_hours"] = training_time / 3600
    
    # Final evaluation
    final_results = evaluate(model, test_dataloader, DEVICE)
    training_history["final_results"] = final_results
    
    # Save results
    results_file = save_dir / "training_results.json"
    with open(results_file, "w") as f:
        json.dump(training_history, f, indent=2)
    
    print(f"\n✓ Final perplexity: {final_results['perplexity']:.2f}")
    print(f"✓ Training time: {training_time/3600:.2f} hours")
    print(f"✓ Results saved: {results_file}")
    
    # Cleanup
    del model
    torch.cuda.empty_cache()
    
    return training_history


def main():
    """Run LoRA rank sweep on all tasks"""
    print("=" * 70)
    print("PHASE 3: LoRA RANK SWEEP")
    print("=" * 70)
    print(f"Testing ranks: {LORA_RANKS}")
    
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
        all_results[task_name] = {}
        
        for rank in LORA_RANKS:
            try:
                print(f"\n{'='*70}")
                print(f"Task: {task_name} | Rank: {rank}")
                print(f"{'='*70}")
                
                results = train_lora_rank(task_name, task_type, rank)
                all_results[task_name][f"rank_{rank}"] = results
                
                print(f"\n✓ Completed: {task_name} rank {rank}")
                print(f"  Perplexity: {results['final_results']['perplexity']:.2f}")
                
            except Exception as e:
                print(f"\n✗ FAILED: {task_name} rank {rank}")
                print(f"  Error: {str(e)}")
                all_results[task_name][f"rank_{rank}"] = {
                    "status": "failed",
                    "error": str(e)
                }
    
    total_end = datetime.now()
    total_time = (total_end - total_start).total_seconds() / 3600
    
    # Save summary
    summary = {
        "phase": "phase3_lora_sweep",
        "ranks_tested": LORA_RANKS,
        "start_time": total_start.isoformat(),
        "end_time": total_end.isoformat(),
        "total_time_hours": total_time,
        "results": all_results,
    }
    
    summary_file = RESULTS_DIR / "phase3_lora_sweep_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "=" * 70)
    print("PHASE 3 SUMMARY")
    print("=" * 70)
    print(f"\nTotal time: {total_time:.2f} hours")
    print(f"\nResults saved: {summary_file}")
    print("\n✅ PHASE 3 COMPLETE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
