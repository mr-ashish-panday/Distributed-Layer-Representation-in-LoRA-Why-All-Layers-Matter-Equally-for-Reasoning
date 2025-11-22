import json
from pathlib import Path

# Load the Phase 4A summary
summary_file = Path("results/phase4a_layer_sensitivity_summary.json")

if summary_file.exists():
    with open(summary_file, "r") as f:
        data = json.load(f)
    
    print("\n" + "="*70)
    print("PHASE 4A COMPLETE RESULTS")
    print("="*70)
    
    print(f"\nTotal Time: {data.get('total_time_hours', 'N/A'):.2f} hours")
    
    for task_name, task_data in data.get('results', {}).items():
        print(f"\n{'='*70}")
        print(f"Task: {task_name.upper()}")
        print(f"{'='*70}")
        
        if "layer_results" in task_data:
            layers = task_data["layer_results"]
            print(f"\n{'Layer':<8} {'Perplexity':<15} {'Loss':<12} {'Trainable':<12}")
            print("-" * 50)
            
            for layer_key in sorted(layers.keys(), key=lambda x: int(x.split('_')[1])):
                layer_info = layers[layer_key]
                if "perplexity" in layer_info:
                    perp = layer_info["perplexity"]
                    loss = layer_info.get("loss", "N/A")
                    trainable = layer_info.get("model_info", {}).get("trainable_params_M", "N/A")
                    print(f"{layer_key:<8} {perp:<15.4f} {loss:<12.4f} {trainable:<12}")
            
            # Summary stats
            perplexities = [l["perplexity"] for l in layers.values() if "perplexity" in l]
            if perplexities:
                print(f"\nSummary:")
                print(f"  Min perplexity: {min(perplexities):.4f}")
                print(f"  Max perplexity: {max(perplexities):.4f}")
                print(f"  Range: {max(perplexities) - min(perplexities):.4f}")
                print(f"  Std Dev: {(sum((p - sum(perplexities)/len(perplexities))**2 for p in perplexities) / len(perplexities))**0.5:.6f}")
    
    print("\n" + "="*70)
    print("END OF RESULTS")
    print("="*70)
    
else:
    print(f"❌ File not found: {summary_file}")
    print("Make sure Phase 4A has completed and results are saved.")

