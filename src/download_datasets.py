"""
Phase 1.2: Download and validate all datasets for Paper 9
This script downloads all reasoning and control tasks datasets
"""

import sys
from pathlib import Path
from datasets import load_dataset
import json
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from config import DATASETS, DATA_DIR

def download_dataset(name, config, split_train, split_test, task_type):
    """Download a single dataset and return statistics"""
    print(f"\n{'='*60}")
    print(f"Downloading: {name} ({config if config else 'default'})")
    print(f"Task type: {task_type}")
    print(f"{'='*60}")
    
    try:
        # Load training split
        print(f"  → Loading {split_train} split...")
        if config:
            train_data = load_dataset(name, config, split=split_train)
        else:
            train_data = load_dataset(name, split=split_train)
        print(f"  ✓ Train samples: {len(train_data):,}")
        
        # Load test/validation split
        print(f"  → Loading {split_test} split...")
        if config:
            test_data = load_dataset(name, config, split=split_test)
        else:
            test_data = load_dataset(name, split=split_test)
        print(f"  ✓ Test samples: {len(test_data):,}")
        
        # Show example
        print(f"  → Example from dataset:")
        example = train_data[0]
        print(f"     Keys: {list(example.keys())}")
        
        # Count first few items in example for inspection
        for key in list(example.keys())[:3]:
            value = example[key]
            if isinstance(value, str):
                preview = value[:100] + "..." if len(value) > 100 else value
                print(f"     {key}: {preview}")
            else:
                print(f"     {key}: {value}")
        
        stats = {
            "name": name,
            "config": config,
            "task_type": task_type,
            "train_size": len(train_data),
            "test_size": len(test_data),
            "features": list(train_data.features.keys()),
            "status": "success"
        }
        
        return stats, train_data, test_data
        
    except Exception as e:
        print(f"  ✗ FAILED: {str(e)}")
        return {
            "name": name,
            "config": config,
            "task_type": task_type,
            "status": "failed",
            "error": str(e)
        }, None, None

def main():
    print("=" * 60)
    print("PHASE 1.2: DATASET DOWNLOAD")
    print("=" * 60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    all_stats = []
    successful_downloads = 0
    failed_downloads = 0
    
    # Download reasoning tasks
    print("\n" + "🧠 " * 20)
    print("REASONING TASKS")
    print("🧠 " * 20)
    
    for task_name, task_config in DATASETS["reasoning"].items():
        stats, train_data, test_data = download_dataset(
            name=task_config["name"],
            config=task_config["config"],
            split_train=task_config["split_train"],
            split_test=task_config["split_test"],
            task_type="reasoning"
        )
        all_stats.append(stats)
        
        if stats["status"] == "success":
            successful_downloads += 1
        else:
            failed_downloads += 1
    
    # Download control tasks
    print("\n" + "🎯 " * 20)
    print("CONTROL TASKS")
    print("🎯 " * 20)
    
    for task_name, task_config in DATASETS["control"].items():
        stats, train_data, test_data = download_dataset(
            name=task_config["name"],
            config=task_config["config"],
            split_train=task_config["split_train"],
            split_test=task_config["split_test"],
            task_type="control"
        )
        all_stats.append(stats)
        
        if stats["status"] == "success":
            successful_downloads += 1
        else:
            failed_downloads += 1
    
    # Save statistics
    stats_file = DATA_DIR / "dataset_stats.json"
    with open(stats_file, "w") as f:
        json.dump({
            "download_date": datetime.now().isoformat(),
            "datasets": all_stats,
            "summary": {
                "total": len(all_stats),
                "successful": successful_downloads,
                "failed": failed_downloads
            }
        }, f, indent=2)
    
    print(f"\n  ✓ Statistics saved to: {stats_file}")
    
    # Summary
    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)
    
    print(f"\nReasoning Tasks:")
    for stats in all_stats:
        if stats["task_type"] == "reasoning":
            status = "✓" if stats["status"] == "success" else "✗"
            name = f"{stats['name']} ({stats['config']})" if stats['config'] else stats['name']
            if stats["status"] == "success":
                print(f"  {status} {name}: {stats['train_size']:,} train, {stats['test_size']:,} test")
            else:
                print(f"  {status} {name}: FAILED")
    
    print(f"\nControl Tasks:")
    for stats in all_stats:
        if stats["task_type"] == "control":
            status = "✓" if stats["status"] == "success" else "✗"
            name = f"{stats['name']} ({stats['config']})" if stats['config'] else stats['name']
            if stats["status"] == "success":
                print(f"  {status} {name}: {stats['train_size']:,} train, {stats['test_size']:,} test")
            else:
                print(f"  {status} {name}: FAILED")
    
    print(f"\n{'='*60}")
    print(f"Total: {len(all_stats)} datasets")
    print(f"✓ Successful: {successful_downloads}")
    print(f"✗ Failed: {failed_downloads}")
    print(f"{'='*60}")
    
    if failed_downloads == 0:
        print("\n✓ ALL DATASETS DOWNLOADED SUCCESSFULLY")
        print("✓ Phase 1.2 Complete - Ready for Phase 1.3")
        return 0
    else:
        print(f"\n✗ {failed_downloads} dataset(s) failed to download")
        print("Fix errors before proceeding to Phase 1.3")
        return 1

if __name__ == "__main__":
    sys.exit(main())
