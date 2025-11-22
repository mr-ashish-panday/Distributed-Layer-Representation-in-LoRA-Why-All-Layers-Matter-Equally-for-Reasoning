"""
Phase 4A: Layer Sensitivity Analysis (FIXED)
Test which layers are most important for reasoning vs control tasks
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
from config import DEVICE, TRAINING_CONFIG, RESULTS_DIR, EXPERIMENTS_DIR


def create_layer_specific_lora(rank, full_rank_layer, device):
    """
    Create LoRA model where ONE layer stays full rank, others use specified rank
    
    FIXED APPROACH:
    1. Apply LoRA to ALL layers using simple module names
    2. Manually FREEZE LoRA parameters for the full_rank_layer
    3. That layer's LoRA won't train = acts like full rank
    
    Args:
        rank: LoRA rank for most layers (e.g., 8)
        full_rank_layer: Which layer to keep full rank (0-11)
        device: Device to use
    
    Returns:
        model, info
    """
    from transformers import GPT2LMHeadModel
    from peft import LoraConfig, get_peft_model
    
    print(f"\nCreating model: Rank {rank} for all layers, then freezing layer {full_rank_layer}")
    
    # Load base model
    base_model = GPT2LMHeadModel.from_pretrained("gpt2")
    
    # Create LoRA config - apply to ALL layers using simple names
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=2*rank,
        lora_dropout=0.1,
        target_modules=["c_attn", "c_proj", "c_fc"],  # Simple names = applies to all layers
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(base_model, lora_config)
    
    # NOW: Freeze LoRA parameters in the full_rank_layer
    # This makes that layer act like it has no LoRA (i.e., full rank)
    frozen_params = 0
    total_lora_params = 0
    
    for name, param in model.named_parameters():
        # Check if this parameter belongs to the full_rank_layer's LoRA
        if "lora" in name.lower():
            total_lora_params += 1
            # Pattern: base_model.model.transformer.h.{layer_idx}.{module}.lora_{A/B}
            if f".h.{full_rank_layer}." in name:
                param.requires_grad = False
                frozen_params += 1
                print(f"  ✓ Frozen: {name}")
    
    model = model.to(device)
    
    info = get_model_info(model)
    info['frozen_lora_params'] = frozen_params
    info['total_lora_params'] = total_lora_params
    
    print(f"\n  ✓ Total params: {info['total_params_M']:.1f}M")
    print(f"  ✓ Trainable params: {info['trainable_params_M']:.2f}M")
    print(f"  ✓ Frozen LoRA params in layer {full_rank_layer}: {frozen_params}")
    print(f"  ✓ Active LoRA params: {total_lora_params - frozen_params}")
    
    return model, info


def train_and_evaluate(model, train_dataloader, test_dataloader, device, num_epochs=3):
    """
    Train model for fewer epochs (3 instead of 5) and evaluate
    """
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],  # Only trainable params
        lr=TRAINING_CONFIG["learning_rate"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
    )
    
    total_steps = len(train_dataloader) * num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=TRAINING_CONFIG["warmup_steps"],
        num_training_steps=total_steps,
    )
    
    model.train()
    
    for epoch in range(1, num_epochs + 1):
        total_loss = 0
        num_batches = 0
        
        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch}/{num_epochs}")
        
        for batch in progress_bar:
            batch = {k: v.to(device) for k, v in batch.items()}
            
            outputs = model(**batch)
            loss = outputs.loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 
                TRAINING_CONFIG["max_grad_norm"]
            )
            
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            
            total_loss += loss.item()
            num_batches += 1
            
            progress_bar.set_postfix({"loss": f"{total_loss/num_batches:.4f}"})
    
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
    
    avg_loss = eval_loss / eval_batches
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    
    return {"loss": avg_loss, "perplexity": perplexity}


def test_layer_sensitivity(task_name, task_type, base_rank=8, num_epochs=3):
    """
    Test sensitivity of each layer for a specific task
    
    Args:
        task_name: Task to test (gsm8k, squad, etc.)
        task_type: reasoning or control
        base_rank: LoRA rank for compressed layers
        num_epochs: Number of training epochs (3 for speed)
    
    Returns:
        Dictionary with results for each layer
    """
    print("\n" + "="*70)
    print(f"LAYER SENSITIVITY ANALYSIS: {task_name}")
    print("="*70)
    
    save_dir = EXPERIMENTS_DIR / "phase4_layer_sensitivity" / task_name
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
    
    results = {
        "task_name": task_name,
        "task_type": task_type,
        "base_rank": base_rank,
        "num_epochs": num_epochs,
        "layer_results": {},
        "start_time": datetime.now().isoformat(),
    }
    
    # Test each layer
    for layer_idx in range(12):
        print(f"\n{'='*70}")
        print(f"Testing Layer {layer_idx} (full rank via frozen LoRA)")
        print(f"All other layers: rank {base_rank}")
        print(f"{'='*70}")
        
        try:
            # Create model with this layer at full rank (via frozen LoRA)
            model, info = create_layer_specific_lora(
                rank=base_rank,
                full_rank_layer=layer_idx,
                device=DEVICE
            )
            
            # Train and evaluate
            start_time = datetime.now()
            eval_results = train_and_evaluate(
                model, train_dataloader, test_dataloader, DEVICE, num_epochs
            )
            end_time = datetime.now()
            
            training_time = (end_time - start_time).total_seconds()
            
            results["layer_results"][f"layer_{layer_idx}"] = {
                "layer_idx": layer_idx,
                "perplexity": eval_results["perplexity"],
                "loss": eval_results["loss"],
                "training_time_seconds": training_time,
                "model_info": info,
            }
            
            print(f"\n✓ Layer {layer_idx} results:")
            print(f"  Perplexity: {eval_results['perplexity']:.2f}")
            print(f"  Loss: {eval_results['loss']:.4f}")
            print(f"  Trainable params: {info['trainable_params_M']:.2f}M")
            print(f"  Training time: {training_time/60:.1f} minutes")
            
            # Clean up
            del model
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"\n✗ Layer {layer_idx} FAILED: {str(e)}")
            import traceback
            traceback.print_exc()
            results["layer_results"][f"layer_{layer_idx}"] = {
                "layer_idx": layer_idx,
                "status": "failed",
                "error": str(e)
            }
    
    results["end_time"] = datetime.now().isoformat()
    
    # Save results
    results_file = save_dir / "layer_sensitivity_results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved: {results_file}")
    
    # Print summary
    print("\n" + "="*70)
    print("SUMMARY OF RESULTS")
    print("="*70)
    for layer_key in sorted(results["layer_results"].keys()):
        layer_result = results["layer_results"][layer_key]
        if "perplexity" in layer_result:
            print(f"Layer {layer_result['layer_idx']:2d}: "
                  f"Perplexity = {layer_result['perplexity']:.4f}, "
                  f"Trainable = {layer_result['model_info']['trainable_params_M']:.2f}M")
        else:
            print(f"Layer {layer_result['layer_idx']:2d}: FAILED")
    
    return results


def main():
    """Run layer sensitivity analysis on key tasks"""
    print("="*70)
    print("PHASE 4A: LAYER SENSITIVITY ANALYSIS (FIXED)")
    print("="*70)
    print("Testing 2 tasks: GSM8K (reasoning) + SQuAD (control)")
    print("This will take ~12-14 hours total")
    print("\nFIX: Apply LoRA to all layers, then freeze specific layer's LoRA")
    print("     This makes that layer act like full rank while others use rank 8")
    
    # Test 2 representative tasks
    tasks = [
        ("gsm8k", "reasoning"),
        ("squad", "control"),
    ]
    
    all_results = {}
    total_start = datetime.now()
    
    for task_name, task_type in tasks:
        try:
            results = test_layer_sensitivity(task_name, task_type, base_rank=8, num_epochs=3)
            all_results[task_name] = results
            
            print(f"\n✓ Completed: {task_name}")
            
        except Exception as e:
            print(f"\n✗ FAILED: {task_name}")
            print(f"  Error: {str(e)}")
            import traceback
            traceback.print_exc()
            all_results[task_name] = {"status": "failed", "error": str(e)}
    
    total_end = datetime.now()
    total_time = (total_end - total_start).total_seconds() / 3600
    
    # Save summary
    summary = {
        "phase": "phase4a_layer_sensitivity_fixed",
        "start_time": total_start.isoformat(),
        "end_time": total_end.isoformat(),
        "total_time_hours": total_time,
        "fix_description": "Apply LoRA to all layers, then freeze specific layer's LoRA parameters",
        "results": all_results,
    }
    
    summary_file = RESULTS_DIR / "phase4a_layer_sensitivity_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "="*70)
    print("PHASE 4A COMPLETE")
    print("="*70)
    print(f"Total time: {total_time:.2f} hours")
    print(f"Summary saved: {summary_file}")
    print("\nNow each layer should show DIFFERENT perplexities!")
    print("Lower perplexity when frozen = that layer is important")
    print("Higher perplexity when frozen = that layer is less important")


if __name__ == "__main__":
    main()