"""
Visualize Phase 2 baseline results
"""

import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from config import RESULTS_DIR

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Load results
summary_file = RESULTS_DIR / "phase2_baseline_summary.json"
with open(summary_file, 'r') as f:
    summary = json.load(f)

results = summary['results']

# Extract data
tasks = []
perplexities = []
times = []
task_types = []

for task_name in ['gsm8k', 'arc', 'hotpotqa', 'sst2', 'squad']:
    if task_name in results and 'final_results' in results[task_name]:
        tasks.append(task_name.upper())
        perplexities.append(results[task_name]['final_results']['perplexity'])
        times.append(results[task_name]['training_time_hours'])
        
        # Determine task type
        if task_name in ['gsm8k', 'arc', 'hotpotqa']:
            task_types.append('Reasoning')
        else:
            task_types.append('Control')

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Phase 2: Baseline Results', fontsize=16, fontweight='bold')

# 1. Perplexity by task
ax1 = axes[0, 0]
colors = ['#FF6B6B' if t == 'Reasoning' else '#4ECDC4' for t in task_types]
bars1 = ax1.bar(tasks, perplexities, color=colors, alpha=0.7, edgecolor='black')
ax1.set_ylabel('Perplexity', fontsize=12, fontweight='bold')
ax1.set_title('Final Test Perplexity by Task', fontsize=13, fontweight='bold')
ax1.set_ylim(0, max(perplexities) * 1.2)
for i, (bar, val) in enumerate(zip(bars1, perplexities)):
    ax1.text(bar.get_x() + bar.get_width()/2, val + 0.1, f'{val:.2f}', 
             ha='center', va='bottom', fontweight='bold')

# 2. Training time by task
ax2 = axes[0, 1]
bars2 = ax2.bar(tasks, times, color=colors, alpha=0.7, edgecolor='black')
ax2.set_ylabel('Training Time (hours)', fontsize=12, fontweight='bold')
ax2.set_title('Training Time by Task', fontsize=13, fontweight='bold')
ax2.set_ylim(0, max(times) * 1.2)
for i, (bar, val) in enumerate(zip(bars2, times)):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.1, f'{val:.2f}h', 
             ha='center', va='bottom', fontweight='bold')

# 3. Reasoning vs Control comparison
ax3 = axes[1, 0]
reasoning_perp = [p for p, t in zip(perplexities, task_types) if t == 'Reasoning']
control_perp = [p for p, t in zip(perplexities, task_types) if t == 'Control']
avg_reasoning = sum(reasoning_perp) / len(reasoning_perp)
avg_control = sum(control_perp) / len(control_perp)

bars3 = ax3.bar(['Reasoning\nTasks', 'Control\nTasks'], 
                [avg_reasoning, avg_control],
                color=['#FF6B6B', '#4ECDC4'], alpha=0.7, edgecolor='black')
ax3.set_ylabel('Average Perplexity', fontsize=12, fontweight='bold')
ax3.set_title('Reasoning vs Control Tasks', fontsize=13, fontweight='bold')
ax3.set_ylim(0, max(avg_reasoning, avg_control) * 1.3)
for bar, val in zip(bars3, [avg_reasoning, avg_control]):
    ax3.text(bar.get_x() + bar.get_width()/2, val + 0.05, f'{val:.2f}', 
             ha='center', va='bottom', fontweight='bold', fontsize=11)

# 4. Summary statistics
ax4 = axes[1, 1]
ax4.axis('off')
summary_text = f"""
PHASE 2 BASELINE SUMMARY

Total Training Time: {summary['total_time_hours']:.2f} hours

Task Breakdown:
  • GSM8K (Math):        {results['gsm8k']['final_results']['perplexity']:.2f}
  • ARC (Logic):         {results['arc']['final_results']['perplexity']:.2f}
  • HotpotQA (Multi-hop): {results['hotpotqa']['final_results']['perplexity']:.2f}
  • SST-2 (Sentiment):   {results['sst2']['final_results']['perplexity']:.2f}
  • SQuAD (QA):          {results['squad']['final_results']['perplexity']:.2f}

Average Perplexity:
  • Reasoning: {avg_reasoning:.2f}
  • Control:   {avg_control:.2f}

✓ All baselines established
✓ Ready for Phase 3: LoRA experiments
"""
ax4.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
         verticalalignment='center', bbox=dict(boxstyle='round', 
         facecolor='wheat', alpha=0.3))

plt.tight_layout()

# Save figure
output_file = RESULTS_DIR / "figures" / "phase2_baseline_results.png"
output_file.parent.mkdir(exist_ok=True)
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"✓ Visualization saved: {output_file}")

plt.show()

print("\n" + "="*60)
print("PHASE 2 ANALYSIS COMPLETE")
print("="*60)
