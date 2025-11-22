"""
Configuration file for Paper 9: Reasoning Under Compression
"""

import torch
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

# Device configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0

# Model configuration
BASE_MODEL = "gpt2"  # GPT-2 Small (124M parameters)
MODEL_MAX_LENGTH = 512

# LoRA configuration
LORA_CONFIG = {
    "r": 8,  # Default rank (we'll vary this in experiments)
    "lora_alpha": 16,
    "lora_dropout": 0.1,
    "target_modules": ["c_attn", "c_proj", "c_fc"],  # Attention + MLP
    "bias": "none",
    "task_type": "CAUSAL_LM"
}

# Training configuration
TRAINING_CONFIG = {
    "num_epochs": 5,
    "batch_size": 8,
    "learning_rate": 3e-4,
    "weight_decay": 0.01,
    "warmup_steps": 100,
    "logging_steps": 50,
    "eval_steps": 200,
    "save_steps": 500,
    "max_grad_norm": 1.0,
}

# Dataset configuration
DATASETS = {
    "reasoning": {
        "gsm8k": {"name": "gsm8k", "config": "main", "split_train": "train", "split_test": "test"},
        "arc": {"name": "ai2_arc", "config": "ARC-Challenge", "split_train": "train", "split_test": "test"},
        "hotpotqa": {"name": "hotpot_qa", "config": "distractor", "split_train": "train", "split_test": "validation"},
    },
    "control": {
        "sst2": {"name": "glue", "config": "sst2", "split_train": "train", "split_test": "validation"},
        "squad": {"name": "squad", "config": None, "split_train": "train", "split_test": "validation"},
    }
}

# Experiment configuration
LORA_RANKS = [4, 8, 16, 32]  # For Phase 3 rank sweep

# Random seed for reproducibility
SEED = 42

def print_config():
    """Print configuration for verification"""
    print("=" * 60)
    print("PAPER 9 CONFIGURATION")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"GPUs available: {NUM_GPUS}")
    print(f"Base model: {BASE_MODEL}")
    print(f"LoRA default rank: {LORA_CONFIG['r']}")
    print(f"Batch size: {TRAINING_CONFIG['batch_size']}")
    print(f"Learning rate: {TRAINING_CONFIG['learning_rate']}")
    print(f"Reasoning tasks: {list(DATASETS['reasoning'].keys())}")
    print(f"Control tasks: {list(DATASETS['control'].keys())}")
    print("=" * 60)

if __name__ == "__main__":
    print_config()
