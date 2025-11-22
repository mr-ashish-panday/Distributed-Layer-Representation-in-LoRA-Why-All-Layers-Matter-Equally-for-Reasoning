"""
Complete Phase 3 Analysis: All 20 experiments
"""

import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 12)

# Load Phase 2 baselines
phase2 = json.load(open('results/phase2_baseline_summary.json'))

# Load Phase 3 results
phase3 = json.load(open('results/phase3_lora_sweep_summary.json'))

print("="*70)
print("PHASE 3: COMPLETE ANALYSIS")
print("="*70)

# Extract all results
tasks = ['gsm8k', 'arc', 'hotpotqa', 'sst2', 'squad']
ranks = [4, 8, 16, 32]

results_table = {}

for task in tasks:
    results_table[task] = {
        'baseline': phase2['results'][task]['final_results']['perplexity'],
        'task_type': 'reasoning' if task in ['gsm8k', 'arc', 'hotpotqa'] else 'control'
    }
    
    for rank in ranks:
        rank_key = f"rank_{rank}"
        if rank_key in phase3['results'][task]:
            results_table[task][f'rank_{rank}'] = phase3['results'][task][rank_key]['final_results']['perplexity']

# Print table
print("\n" + "="*70)
print("COMPLETE RESULTS TABLE")
print("="*70)
print(f"\n{'Task':<12} {'Type':<10} {'Baseline':<10} {'Rank 4':<10} {'Rank 8':<10} {'Rank 16':<10} {'Rank 32':<10}")
print("-"*70)

for task in tasks:
    r = results_table[task]
    print(f"{task:<12} {r['task_type']:<10} {r['baseline']:<10.2f} {r.get('rank_4', 0):<10.2f} {r.get('rank_8', 0):<10.2f} {r.get('rank_16', 0):<10.2f} {r.get('rank_32', 0):<10.2f}")

# Create comprehensive visualization
fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# 1. Compression curves for reasoning tasks
ax1 = fig.add_subplot(gs[0, :2])
reasoning_tasks = ['gsm8k', 'arc', 'hotpotqa']
for task in reasoning_tasks:
    r = results_table[task]
    perps = [r['baseline']] + [r[f'rank_{rank}'] for rank in ranks]
    x_labels = ['Baseline'] + [f'r={rank}' for rank in ranks]
    ax1.plot(x_labels, perps, marker='o', linewidth=2.5, markersize=8, label=task.upper())

ax1.set_ylabel('Test Perplexity', fontsize=13, fontweight='bold')
ax1.set_title('Reasoning Tasks: Compression Sensitivity', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

# 2. Compression curves for control tasks
ax2 = fig.add_subplot(gs[1, :2])
control_tasks = ['sst2', 'squad']
for task in control_tasks:
    r = results_table[task]
    perps = [r['baseline']] + [r[f'rank_{rank}'] for rank in ranks]
    x_labels = ['Baseline'] + [f'r={rank}' for rank in ranks]
    ax2.plot(x_labels, perps, marker='s', linewidth=2.5, markersize=8, label=task.upper())

ax2.set_ylabel('Test Perplexity', fontsize=13, fontweight='bold')
ax2.set_title('Control Tasks: Compression Sensitivity', fontsize=14, fontweight='bold')
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)

# 3. Change from baseline (%)
ax3 = fig.add_subplot(gs[0, 2])
changes = []
labels = []
colors = []

for task in tasks:
    r = results_table[task]
    for rank in ranks:
        change = 100 * (r[f'rank_{rank}'] - r['baseline']) / r['baseline']
        changes.append(change)
        labels.append(f"{task}\nr={rank}")
        colors.append('#FF6B6B' if r['task_type'] == 'reasoning' else '#4ECDC4')

bars = ax3.barh(range(len(changes)), changes, color=colors, alpha=0.7, edgecolor='black')
ax3.set_yticks(range(len(changes)))
ax3.set_yticklabels(labels, fontsize=7)
ax3.set_xlabel('Change from Baseline (%)', fontsize=11, fontweight='bold')
ax3.set_title('% Change from Baseline', fontsize=12, fontweight='bold')
ax3.axvline(0, color='black', linestyle='--', linewidth=1)
ax3.grid(True, alpha=0.3, axis='x')

# 4. Overfitting analysis
ax4 = fig.add_subplot(gs[1, 2])

# Check overfitting: does test perplexity increase across epochs?
overfit_data = []
task_labels = []

for task in tasks:
    baseline_perps = [e['perplexity'] for e in phase2['results'][task]['eval_results']]
    
    # Check if perplexity increases (overfitting)
    if baseline_perps[-1] > baseline_perps[1]:  # Final > Epoch 2
        overfit_score = baseline_perps[-1] - min(baseline_perps)
        overfit_data.append(overfit_score)
        task_labels.append(task.upper())
        
bars = ax4.bar(task_labels, overfit_data, 
               color=['#FF6B6B' if t in ['GSM8K', 'ARC', 'HOTPOTQA'] else '#4ECDC4' for t in task_labels],
               alpha=0.7, edgecolor='black')
ax4.set_ylabel('Perplexity Increase\n(Overfitting)', fontsize=11, fontweight='bold')
ax4.set_title('Baseline Overfitting', fontsize=12, fontweight='bold')
ax4.grid(True, alpha=0.3, axis='y')

# Add values on bars
for bar, val in zip(bars, overfit_data):
    ax4.text(bar.get_x() + bar.get_width()/2, val + 0.01, f'{val:.3f}',
             ha='center', va='bottom', fontsize=9, fontweight='bold')

# 5. Reasoning vs Control summary
ax5 = fig.add_subplot(gs[2, :])

# Average performance by rank
reasoning_avgs = []
control_avgs = []

for rank in [None] + ranks:  # None = baseline
    if rank is None:
        r_perps = [results_table[t]['baseline'] for t in reasoning_tasks]
        c_perps = [results_table[t]['baseline'] for t in control_tasks]
    else:
        r_perps = [results_table[t][f'rank_{rank}'] for t in reasoning_tasks]
        c_perps = [results_table[t][f'rank_{rank}'] for t in control_tasks]
    
    reasoning_avgs.append(np.mean(r_perps))
    control_avgs.append(np.mean(c_perps))

x_pos = np.arange(len(reasoning_avgs))
width = 0.35

bars1 = ax5.bar(x_pos - width/2, reasoning_avgs, width, label='Reasoning Tasks',
                color='#FF6B6B', alpha=0.7, edgecolor='black')
bars2 = ax5.bar(x_pos + width/2, control_avgs, width, label='Control Tasks',
                color='#4ECDC4', alpha=0.7, edgecolor='black')

ax5.set_ylabel('Average Perplexity', fontsize=13, fontweight='bold')
ax5.set_xlabel('Configuration', fontsize=13, fontweight='bold')
ax5.set_title('Average Performance: Reasoning vs Control', fontsize=14, fontweight='bold')
ax5.set_xticks(x_pos)
ax5.set_xticklabels(['Baseline'] + [f'Rank {r}' for r in ranks])
ax5.legend(fontsize=12)
ax5.grid(True, alpha=0.3, axis='y')

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.suptitle('Phase 3: Complete LoRA Compression Analysis\n20 Experiments Across 5 Tasks and 4 Ranks',
             fontsize=16, fontweight='bold', y=0.995)

# Save
output_file = Path('results/figures/phase3_complete_analysis.png')
output_file.parent.mkdir(exist_ok=True)
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"\n✓ Visualization saved: {output_file}")

plt.show()

print("\n" + "="*70)
print("ANALYSIS COMPLETE!")
print("="*70)
