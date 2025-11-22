"""
Data preparation utilities for all tasks
Handles tokenization and formatting for reasoning and control tasks
"""

import torch
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple
import random

from config import DATASETS, TRAINING_CONFIG, MODEL_MAX_LENGTH


class TaskDataset(Dataset):
    """Generic dataset wrapper for all tasks"""
    
    def __init__(self, data, tokenizer, max_length=MODEL_MAX_LENGTH):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]


def format_gsm8k(example: Dict) -> str:
    """
    Format GSM8K (math reasoning) example
    Input: {question: str, answer: str}
    Output: "Question: ... Answer: ..."
    """
    question = example["question"].strip()
    answer = example["answer"].strip()
    
    # Extract just the final numerical answer from the solution
    # GSM8K answers include full solution, we want just the final number
    if "####" in answer:
        final_answer = answer.split("####")[1].strip()
    else:
        final_answer = answer
    
    return f"Question: {question}\nAnswer: {final_answer}"


def format_arc(example: Dict) -> str:
    """
    Format ARC (logic reasoning) example
    Input: {question: str, choices: {text: List[str], label: List[str]}, answerKey: str}
    Output: "Question: ... Choices: A) ... B) ... Answer: A"
    """
    question = example["question"].strip()
    choices_text = example["choices"]["text"]
    choices_labels = example["choices"]["label"]
    answer_key = example["answerKey"]
    
    # Format choices
    choices_str = " ".join([f"{label}) {text}" for label, text in zip(choices_labels, choices_text)])
    
    return f"Question: {question}\nChoices: {choices_str}\nAnswer: {answer_key}"


def format_hotpotqa(example: Dict) -> str:
    """
    Format HotpotQA (multi-hop reasoning) example
    Input: {question: str, answer: str, context: List[List[str]]}
    Output: "Question: ... Context: ... Answer: ..."
    """
    question = example["question"].strip()
    answer = example["answer"].strip()
    
    # Context is complex in HotpotQA, simplify for now
    # We'll use the question and answer, context handling can be refined later
    return f"Question: {question}\nAnswer: {answer}"


def format_sst2(example: Dict) -> str:
    """
    Format SST-2 (sentiment classification) example
    Input: {sentence: str, label: int}
    Output: "Sentence: ... Sentiment: positive/negative"
    """
    sentence = example["sentence"].strip()
    label = example["label"]
    
    sentiment = "positive" if label == 1 else "negative"
    
    return f"Sentence: {sentence}\nSentiment: {sentiment}"


def format_squad(example: Dict) -> str:
    """
    Format SQuAD (extractive QA) example
    Input: {question: str, context: str, answers: {text: List[str]}}
    Output: "Context: ... Question: ... Answer: ..."
    """
    question = example["question"].strip()
    context = example["context"].strip()
    
    # SQuAD has multiple valid answers, take the first one
    answer = example["answers"]["text"][0] if example["answers"]["text"] else ""
    
    # Truncate context if too long
    if len(context) > 500:
        context = context[:500] + "..."
    
    return f"Context: {context}\nQuestion: {question}\nAnswer: {answer}"


# Mapping of dataset names to formatting functions
FORMATTER_MAP = {
    "gsm8k": format_gsm8k,
    "arc": format_arc,
    "hotpotqa": format_hotpotqa,
    "sst2": format_sst2,
    "squad": format_squad,
}


def load_and_format_dataset(
    task_name: str,
    task_type: str,
    split: str = "train",
    max_samples: Optional[int] = None,
) -> List[Dict]:
    """
    Load and format a dataset
    
    Args:
        task_name: Name of task (gsm8k, arc, etc.)
        task_type: Type of task (reasoning or control)
        split: Which split to load (train/test)
        max_samples: Maximum number of samples to load (for testing)
    
    Returns:
        List of formatted examples
    """
    print(f"\nLoading {task_name} ({split} split)...")
    
    # Get dataset config
    dataset_config = DATASETS[task_type][task_name]
    
    # Determine which split to load
    if split == "train":
        split_name = dataset_config["split_train"]
    else:
        split_name = dataset_config["split_test"]
    
    # Load dataset
    if dataset_config["config"]:
        dataset = load_dataset(
            dataset_config["name"],
            dataset_config["config"],
            split=split_name
        )
    else:
        dataset = load_dataset(
            dataset_config["name"],
            split=split_name
        )
    
    # Limit samples if specified
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    print(f"  ✓ Loaded {len(dataset)} examples")
    
    # Format examples
    formatter = FORMATTER_MAP[task_name]
    formatted_data = []
    
    for example in dataset:
        try:
            formatted_text = formatter(example)
            formatted_data.append({"text": formatted_text, "raw": example})
        except Exception as e:
            print(f"  ⚠ Skipped example due to error: {e}")
            continue
    
    print(f"  ✓ Formatted {len(formatted_data)} examples")
    
    return formatted_data


def tokenize_data(
    formatted_data: List[Dict],
    tokenizer,
    max_length: int = MODEL_MAX_LENGTH,
) -> Dict[str, torch.Tensor]:
    """
    Tokenize formatted data
    
    Args:
        formatted_data: List of formatted examples with 'text' field
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
    
    Returns:
        Dictionary with input_ids, attention_mask, labels
    """
    print(f"\nTokenizing {len(formatted_data)} examples...")
    
    texts = [example["text"] for example in formatted_data]
    
    # Tokenize
    encodings = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    
    # For causal LM, labels are the same as input_ids
    encodings["labels"] = encodings["input_ids"].clone()
    
    print(f"  ✓ Tokenized: {encodings['input_ids'].shape}")
    
    return encodings


def create_dataloader(
    formatted_data: List[Dict],
    tokenizer,
    batch_size: int = TRAINING_CONFIG["batch_size"],
    shuffle: bool = True,
    max_length: int = MODEL_MAX_LENGTH,
) -> DataLoader:
    """
    Create DataLoader for training
    
    Args:
        formatted_data: Formatted dataset
        tokenizer: Tokenizer
        batch_size: Batch size
        shuffle: Whether to shuffle data
        max_length: Maximum sequence length
    
    Returns:
        DataLoader
    """
    # Tokenize
    encodings = tokenize_data(formatted_data, tokenizer, max_length)
    
    # Create dataset
    class TokenizedDataset(Dataset):
        def __init__(self, encodings):
            self.encodings = encodings
        
        def __len__(self):
            return len(self.encodings["input_ids"])
        
        def __getitem__(self, idx):
            return {
                "input_ids": self.encodings["input_ids"][idx],
                "attention_mask": self.encodings["attention_mask"][idx],
                "labels": self.encodings["labels"][idx],
            }
    
    dataset = TokenizedDataset(encodings)
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
    )
    
    print(f"  ✓ Created DataLoader: {len(dataloader)} batches")
    
    return dataloader


def prepare_task_data(
    task_name: str,
    task_type: str,
    tokenizer,
    max_train_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader]:
    """
    Prepare train and test dataloaders for a task
    
    Args:
        task_name: Name of task
        task_type: Type of task (reasoning or control)
        tokenizer: Tokenizer
        max_train_samples: Limit training samples (for testing)
        max_test_samples: Limit test samples
    
    Returns:
        train_dataloader, test_dataloader
    """
    print(f"\n{'='*60}")
    print(f"Preparing data for: {task_name} ({task_type})")
    print(f"{'='*60}")
    
    # Load and format train data
    train_data = load_and_format_dataset(
        task_name, task_type, split="train", max_samples=max_train_samples
    )
    
    # Load and format test data
    test_data = load_and_format_dataset(
        task_name, task_type, split="test", max_samples=max_test_samples
    )
    
    # Create dataloaders
    train_dataloader = create_dataloader(
        train_data, tokenizer, shuffle=True
    )
    
    test_dataloader = create_dataloader(
        test_data, tokenizer, shuffle=False
    )
    
    print(f"\n✓ Data preparation complete for {task_name}")
    
    return train_dataloader, test_dataloader


if __name__ == "__main__":
    from transformers import GPT2Tokenizer
    
    print("=" * 60)
    print("TESTING DATA UTILITIES")
    print("=" * 60)
    
    # Load tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    # Test each dataset with small samples
    test_tasks = [
        ("gsm8k", "reasoning"),
        ("arc", "reasoning"),
        ("hotpotqa", "reasoning"),
        ("sst2", "control"),
        ("squad", "control"),
    ]
    
    for task_name, task_type in test_tasks:
        print(f"\n{'='*60}")
        print(f"Testing: {task_name}")
        print(f"{'='*60}")
        
        # Load small sample
        data = load_and_format_dataset(
            task_name, task_type, split="train", max_samples=5
        )
        
        # Show examples
        print("\nFormatted examples:")
        for i, example in enumerate(data[:2]):
            print(f"\n--- Example {i+1} ---")
            print(example["text"])
        
        # Test tokenization
        encodings = tokenize_data(data, tokenizer)
        print(f"\nTokenized shape: {encodings['input_ids'].shape}")
    
    print("\n" + "=" * 60)
    print("✓ ALL DATA UTILITY TESTS PASSED")
    print("=" * 60)
