# ----- Your code Here -----

from datasets import load_dataset


def load_dolly_dataset(num_samples=5000):
    """Load dolly-15k-instruction-alpaca-format from HuggingFace."""
    # Load dataset
    # Select first num_samples (fixed indices, no shuffling)
    dataset = load_dataset("llm-wizard/dolly-15k-instruction-alpaca-format", split="train")
    dataset = dataset.select(range(num_samples))

    return dataset


def format_prompt(instruction, input_text=""):
    """Combine instruction and input into a single prompt string."""
    # If input_text is non-empty, concatenate with instruction
    # Otherwise use just instruction
    if input_text and input_text.strip():
        return f"{instruction.strip()}\n{input_text.strip()}"

    return instruction.strip()


def format_for_sft(example):
    """Format a single example into ### Prompt: ... ### Response: ... template."""
    prompt = format_prompt(example.get("instruction", ""), example.get("input", ""))
    output = example.get("output", "").strip()

    formatted_text = (
        f"### Prompt:\n{prompt}\n\n"
        f"### Response:\n{output}"
    )

    example["text"] = formatted_text
    return example


def prepare_sft_splits(dataset, val_ratio=0.05):
    """Split dataset into train and validation sets."""
    splits = dataset.train_test_split(test_size = val_ratio, seed = 6767)
    splits["validation"] = splits.pop("test")

    return splits
