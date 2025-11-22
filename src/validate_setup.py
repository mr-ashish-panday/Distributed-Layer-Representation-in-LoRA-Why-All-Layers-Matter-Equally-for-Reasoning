"""
Validation script to verify everything is installed correctly
"""

import sys
from pathlib import Path

def check_imports():
    """Check if all required packages are importable"""
    print("Checking package imports...")
    
    required_packages = {
        "torch": "PyTorch",
        "transformers": "Transformers",
        "datasets": "Datasets",
        "peft": "PEFT",
        "numpy": "NumPy",
        "pandas": "Pandas",
        "matplotlib": "Matplotlib",
        "seaborn": "Seaborn",
        "tqdm": "TQDM",
        "sklearn": "Scikit-learn",
    }
    
    failed = []
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} - FAILED")
            failed.append(name)
    
    return len(failed) == 0, failed

def check_gpu():
    """Check GPU availability"""
    print("\nChecking GPU...")
    import torch
    
    if torch.cuda.is_available():
        print(f"  ✓ CUDA available")
        print(f"  ✓ GPU count: {torch.cuda.device_count()}")
        print(f"  ✓ GPU name: {torch.cuda.get_device_name(0)}")
        print(f"  ✓ GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        return True
    else:
        print(f"  ⚠ CUDA not available - will run on CPU (slower)")
        return False

def check_model_access():
    """Check if we can load GPT-2"""
    print("\nChecking model access...")
    try:
        from transformers import GPT2Tokenizer, GPT2LMHeadModel
        
        print("  → Loading GPT-2 tokenizer...")
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        print("  ✓ Tokenizer loaded")
        
        print("  → Loading GPT-2 model...")
        model = GPT2LMHeadModel.from_pretrained("gpt2")
        print("  ✓ Model loaded")
        print(f"  ✓ Model parameters: {model.num_parameters() / 1e6:.1f}M")
        
        return True
    except Exception as e:
        print(f"  ✗ Failed to load model: {e}")
        return False

def check_dataset_access():
    """Check if we can load datasets"""
    print("\nChecking dataset access...")
    try:
        from datasets import load_dataset
        
        print("  → Loading small dataset sample (SST-2)...")
        dataset = load_dataset("glue", "sst2", split="train[:10]")
        print(f"  ✓ Dataset loaded ({len(dataset)} samples)")
        
        return True
    except Exception as e:
        print(f"  ✗ Failed to load dataset: {e}")
        return False

def check_project_structure():
    """Check if project folders exist"""
    print("\nChecking project structure...")
    
    required_dirs = [
        "data/raw",
        "data/processed",
        "models/checkpoints",
        "experiments",
        "results/tables",
        "results/figures",
        "src",
    ]
    
    project_root = Path(__file__).parent.parent
    missing = []
    
    for dir_path in required_dirs:
        full_path = project_root / dir_path
        if full_path.exists():
            print(f"  ✓ {dir_path}")
        else:
            print(f"  ✗ {dir_path} - MISSING")
            missing.append(dir_path)
    
    return len(missing) == 0, missing

def main():
    print("=" * 60)
    print("PAPER 9: SETUP VALIDATION")
    print("=" * 60)
    
    results = {}
    
    # Check imports
    success, failed = check_imports()
    results["imports"] = success
    if not success:
        print(f"\n⚠ Missing packages: {', '.join(failed)}")
    
    # Check GPU
    results["gpu"] = check_gpu()
    
    # Check model access
    results["model"] = check_model_access()
    
    # Check dataset access
    results["dataset"] = check_dataset_access()
    
    # Check project structure
    success, missing = check_project_structure()
    results["structure"] = success
    if not success:
        print(f"\n⚠ Missing directories: {', '.join(missing)}")
    
    # Summary
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    
    all_passed = all(results.values())
    
    for check, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{check.capitalize():20s}: {status}")
    
    print("=" * 60)
    
    if all_passed:
        print("✓ ALL CHECKS PASSED - Ready to start Phase 1!")
        return 0
    else:
        print("✗ Some checks failed - fix issues before proceeding")
        return 1

if __name__ == "__main__":
    sys.exit(main())
