"""
Quick test of baseline training on small samples
"""

import torch
from torch.optim import AdamW
from transformers import GPT2Tokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from model_utils import load_base_model
from data_utils import prepare_task_data
from config import DEVICE, TRAINING_CONFIG

print("=" * 70)
print("QUICK TEST: Baseline Training (1 epoch, small sample)")
print("=" * 70)

# Load tokenizer
print("\nLoading tokenizer...")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# Prepare small data sample
print("\nPreparing data (GSM8K, 100 train samples)...")
train_dataloader, test_dataloader = prepare_task_data(
    task_name="gsm8k",
    task_type="reasoning",
    tokenizer=tokenizer,
    max_train_samples=100,
    max_test_samples=50,
)

print(f"Train batches: {len(train_dataloader)}")
print(f"Test batches: {len(test_dataloader)}")

# Load model
print("\nLoading model...")
model, model_info = load_base_model(device=DEVICE)
print(f"Parameters: {model_info['total_params_M']:.1f}M")

# Setup optimizer
print("\nSetting up optimizer...")
optimizer = AdamW(
    model.parameters(),
    lr=TRAINING_CONFIG["learning_rate"],
    weight_decay=TRAINING_CONFIG["weight_decay"],
)

total_steps = len(train_dataloader) * 1
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=min(10, total_steps // 10),
    num_training_steps=total_steps,
)

# Train for 1 epoch
print("\nTraining for 1 epoch...")
model.train()
total_loss = 0
num_batches = 0

for batch in tqdm(train_dataloader, desc="Training"):
    batch = {k: v.to(DEVICE) for k, v in batch.items()}
    
    outputs = model(**batch)
    loss = outputs.loss
    
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    
    total_loss += loss.item()
    num_batches += 1

avg_loss = total_loss / num_batches
print(f"\nAverage training loss: {avg_loss:.4f}")

# Quick eval
print("\nEvaluating...")
model.eval()
eval_loss = 0
eval_batches = 0

with torch.no_grad():
    for batch in tqdm(test_dataloader, desc="Evaluating"):
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        outputs = model(**batch)
        eval_loss += outputs.loss.item()
        eval_batches += 1

avg_eval_loss = eval_loss / eval_batches
perplexity = torch.exp(torch.tensor(avg_eval_loss)).item()

print(f"\nTest loss: {avg_eval_loss:.4f}")
print(f"Test perplexity: {perplexity:.2f}")

print("\n" + "=" * 70)
print("✓ QUICK TEST PASSED!")
print("Everything works correctly.")
print("Now you can run full Phase 2 training.")
print("=" * 70)
