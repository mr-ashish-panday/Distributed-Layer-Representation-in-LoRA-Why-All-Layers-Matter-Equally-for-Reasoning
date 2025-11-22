"""
Model utilities for loading GPT-2 with and without LoRA
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from peft import LoraConfig, get_peft_model, TaskType
from typing import Optional, List, Dict
import json
from pathlib import Path

from config import BASE_MODEL, LORA_CONFIG, DEVICE, MODELS_DIR


def get_model_info(model):
    """Get model parameter information"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_percent": 100 * trainable_params / total_params,
        "total_params_M": total_params / 1e6,
        "trainable_params_M": trainable_params / 1e6,
    }


def load_base_model(device: Optional[str] = None):
    """Load base GPT-2 model without LoRA"""
    if device is None:
        device = DEVICE
    
    print(f"Loading base model: {BASE_MODEL}")
    model = GPT2LMHeadModel.from_pretrained(BASE_MODEL)
    model = model.to(device)
    
    info = get_model_info(model)
    print(f"  ✓ Total parameters: {info['total_params_M']:.1f}M")
    print(f"  ✓ Device: {device}")
    
    return model, info


def load_tokenizer():
    """Load GPT-2 tokenizer"""
    print(f"Loading tokenizer: {BASE_MODEL}")
    tokenizer = GPT2Tokenizer.from_pretrained(BASE_MODEL)
    
    # GPT-2 doesn't have a pad token, so we set it to eos_token
    tokenizer.pad_token = tokenizer.eos_token
    
    print(f"  ✓ Vocab size: {len(tokenizer)}")
    print(f"  ✓ Pad token: {tokenizer.pad_token}")
    
    return tokenizer


def create_lora_config(
    rank: int = 8,
    alpha: Optional[int] = None,
    dropout: float = 0.1,
    target_modules: Optional[List[str]] = None,
    modules_to_save: Optional[List[str]] = None,
) -> LoraConfig:
    """
    Create LoRA configuration
    
    Args:
        rank: LoRA rank (r in the paper)
        alpha: LoRA alpha (scaling factor). If None, defaults to 2*rank
        dropout: Dropout probability
        target_modules: Which modules to apply LoRA to. If None, uses config default
        modules_to_save: Additional modules to make trainable (e.g., classifier head)
    """
    if alpha is None:
        alpha = 2 * rank
    
    if target_modules is None:
        target_modules = LORA_CONFIG["target_modules"]
    
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        modules_to_save=modules_to_save,
    )
    
    return config


def load_model_with_lora(
    rank: int = 8,
    alpha: Optional[int] = None,
    target_modules: Optional[List[str]] = None,
    device: Optional[str] = None,
) -> tuple:
    """
    Load GPT-2 model with LoRA applied
    
    Returns:
        model: PEFT model with LoRA
        info: Dictionary with parameter info
        config: LoRA configuration used
    """
    if device is None:
        device = DEVICE
    
    print(f"\nLoading model with LoRA (rank={rank})...")
    
    # Load base model
    base_model = GPT2LMHeadModel.from_pretrained(BASE_MODEL)
    
    # Create LoRA config
    lora_config = create_lora_config(
        rank=rank,
        alpha=alpha,
        target_modules=target_modules,
    )
    
    # Apply LoRA
    model = get_peft_model(base_model, lora_config)
    model = model.to(device)
    
    # Get info
    info = get_model_info(model)
    
    print(f"  ✓ LoRA rank: {rank}")
    print(f"  ✓ LoRA alpha: {lora_config.lora_alpha}")
    print(f"  ✓ Target modules: {lora_config.target_modules}")
    print(f"  ✓ Total parameters: {info['total_params_M']:.1f}M")
    print(f"  ✓ Trainable parameters: {info['trainable_params_M']:.2f}M ({info['trainable_percent']:.2f}%)")
    print(f"  ✓ Device: {device}")
    
    return model, info, lora_config


def load_attention_only_lora(rank: int = 8, device: Optional[str] = None):
    """Load model with LoRA applied ONLY to attention layers"""
    print("\n[Attention-only LoRA]")
    target_modules = ["c_attn", "c_proj"]  # Only attention, not MLP
    return load_model_with_lora(rank=rank, target_modules=target_modules, device=device)


def load_mlp_only_lora(rank: int = 8, device: Optional[str] = None):
    """Load model with LoRA applied ONLY to MLP layers"""
    print("\n[MLP-only LoRA]")
    target_modules = ["c_fc"]  # Only MLP, not attention
    return load_model_with_lora(rank=rank, target_modules=target_modules, device=device)


def create_hierarchical_lora_config(
    layer_ranks: Dict[int, int],
    alpha: Optional[int] = None,
    dropout: float = 0.1,
) -> LoraConfig:
    """
    Create hierarchical LoRA configuration with different ranks per layer
    
    Args:
        layer_ranks: Dictionary mapping layer index to rank
                    Example: {0: 4, 1: 4, ..., 10: 16, 11: 16}
        alpha: LoRA alpha. If None, defaults to 2 * max(ranks)
        dropout: Dropout probability
    
    Note: This is a simplified version. Full hierarchical LoRA requires
          custom implementation in PEFT or manual parameter setup.
    """
    # For now, we'll use a weighted average rank
    # In Phase 5, we'll implement true per-layer ranks
    avg_rank = int(sum(layer_ranks.values()) / len(layer_ranks))
    
    if alpha is None:
        alpha = 2 * avg_rank
    
    print(f"\n[Hierarchical LoRA - Simplified]")
    print(f"  Layer ranks: {layer_ranks}")
    print(f"  Average rank: {avg_rank}")
    
    return create_lora_config(rank=avg_rank, alpha=alpha, dropout=dropout)


def save_model_info(info: Dict, config: LoraConfig, save_path: Path):
    """Save model configuration and info to JSON"""
    save_data = {
        "model_info": info,
        "lora_config": {
            "r": config.r,
            "lora_alpha": config.lora_alpha,
            "lora_dropout": config.lora_dropout,
            "target_modules": config.target_modules,
            "task_type": str(config.task_type),
        }
    }
    
    with open(save_path, "w") as f:
        json.dump(save_data, f, indent=2)
    
    print(f"  ✓ Model info saved to: {save_path}")


def test_forward_pass(model, tokenizer, device: Optional[str] = None):
    """Test that model can do a forward pass"""
    if device is None:
        device = DEVICE
    
    print("\nTesting forward pass...")
    
    # Create a simple test input
    test_text = "The quick brown fox jumps over the lazy dog."
    inputs = tokenizer(test_text, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Forward pass
    with torch.no_grad():
        outputs = model(**inputs)
        loss = outputs.loss if hasattr(outputs, 'loss') else None
        logits = outputs.logits
    
    print(f"  ✓ Input shape: {inputs['input_ids'].shape}")
    print(f"  ✓ Output logits shape: {logits.shape}")
    if loss is not None:
        print(f"  ✓ Loss computed: {loss.item():.4f}")
    print(f"  ✓ Forward pass successful!")
    
    return True


if __name__ == "__main__":
    print("=" * 60)
    print("TESTING MODEL UTILITIES")
    print("=" * 60)
    
    # Test 1: Load tokenizer
    print("\n[TEST 1: Tokenizer]")
    tokenizer = load_tokenizer()
    
    # Test 2: Load base model
    print("\n[TEST 2: Base Model]")
    base_model, base_info = load_base_model()
    test_forward_pass(base_model, tokenizer)
    
    # Test 3: Load model with LoRA
    print("\n[TEST 3: Model with LoRA (rank=8)]")
    lora_model, lora_info, lora_config = load_model_with_lora(rank=8)
    test_forward_pass(lora_model, tokenizer)
    
    # Test 4: Compare parameter counts
    print("\n[TEST 4: Parameter Comparison]")
    print(f"Base model trainable params: {base_info['trainable_params_M']:.2f}M")
    print(f"LoRA model trainable params: {lora_info['trainable_params_M']:.2f}M")
    print(f"Reduction: {100 * (1 - lora_info['trainable_params'] / base_info['trainable_params']):.1f}%")
    
    # Test 5: Different ranks
    print("\n[TEST 5: Different Ranks]")
    for rank in [4, 8, 16]:
        model, info, config = load_model_with_lora(rank=rank)
        print(f"  Rank {rank}: {info['trainable_params_M']:.2f}M trainable params")
    
    # Test 6: Attention-only LoRA
    print("\n[TEST 6: Attention-only LoRA]")
    attn_model, attn_info, attn_config = load_attention_only_lora(rank=8)
    
    # Test 7: MLP-only LoRA
    print("\n[TEST 7: MLP-only LoRA]")
    mlp_model, mlp_info, mlp_config = load_mlp_only_lora(rank=8)
    
    print("\n" + "=" * 60)
    print("✓ ALL MODEL UTILITY TESTS PASSED")
    print("=" * 60)
