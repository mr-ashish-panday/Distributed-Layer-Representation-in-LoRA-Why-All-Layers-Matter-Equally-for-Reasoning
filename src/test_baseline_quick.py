"""
Quick test of baseline training on small samples
Run this BEFORE the full Phase 2 to catch any issues
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from train_baseline import train_baseline

print("=" * 70)
print("QUICK TEST: Baseline Training (1 epoch, small sample)")
print("=" * 70)

# Test on GSM8K with 1 epoch
# This should take ~2-3 minutes
results = train_baseline(
    task_name="gsm8k",
    task_type="reasoning",
    num_epochs=1,
)

print("\n✓ Quick test passed!")
print("Now you can run the full Phase 2 training.")
