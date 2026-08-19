# ----- Your code Here -----
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

class SFTDataset(Dataset):
    """Dataset that tokenizes prompt+response pairs with label masking."""

    def __init__(self, data, tokenizer, max_length=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # Tokenize the full text
        # Create labels: mask prompt tokens with -100
        example = self.data[idx]
        full_text = example["text"] + self.tokenizer.eos_token
        prompt_text = full_text.split("### Response:\n")[0] + "### Response:\n"

        encoded_full = self.tokenizer(full_text, truncation = True, max_length = self.max_length,
                                      padding = "max_length", return_tensors = "pt")
        encoded_prompt = self.tokenizer(prompt_text, truncation=True, max_length = self.max_length, return_tensors = "pt")

        input_ids = encoded_full["input_ids"].squeeze(0)
        attention_mask = encoded_full["attention_mask"].squeeze(0)
        labels = input_ids.clone()

        labels[attention_mask == 0] = -100
        prompt_len = encoded_prompt["input_ids"].shape[1]
        labels[:prompt_len] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }


def train_sft(model, train_dataset, val_dataset, tokenizer, epochs=3, lr=2e-4, batch_size=4):
    """Run the SFT training loop for one model."""
    # Create DataLoaders
    # Set up optimizer (AdamW) and lr scheduler
    # Training loop:
    #   forward pass -> cross-entropy loss on response tokens -> backward -> step
    # Track train and val loss per epoch
    # Return loss history
    # Create DataLoaders
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    total_steps = len(train_dataloader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        total_train_loss = 0

        for step, batch in enumerate(train_dataloader):
            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_dataloader)
        avg_val_loss = evaluate_sft(model, val_dataloader, device)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)

        print(f"=== Epoch {epoch+1} Summary ===")
        print(f"Avg Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}\n")

    return history


def evaluate_sft(model, val_dataloader, device='cpu'):
    """Compute average validation loss."""
    model.eval()
    total_val_loss = 0

    with torch.no_grad():
        for batch in val_dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            total_val_loss += outputs.loss.item()

    return total_val_loss / len(val_dataloader)

def plot_training_curves(train_losses, val_losses, model_names):
    """Plot train and val loss on the same figure."""
    gpt2_train, gpt2_val = train_losses[0], val_losses[0]
    gemma_train, gemma_val = train_losses[1], val_losses[1]
    epochs_gpt2 = range(1, len(gpt2_train) + 1)
    epochs_gemma = range(1, len(gemma_train) + 1)

    # Create a figure with 1 row and 2 columns
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    max_epochs = max(len(epochs_gpt2), len(epochs_gemma))
    x_ticks = range(1, max_epochs + 1)

    # --- Subplot 1: Training Loss ---
    ax1.plot(epochs_gpt2, gpt2_train, label=model_names[0], color='blue', marker='o', linestyle='-')
    ax1.plot(epochs_gemma, gemma_train, label=model_names[1], color='red', marker='^', linestyle='-')

    ax1.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Cross-Entropy Loss', fontsize=12)
    ax1.set_xticks(x_ticks)
    ax1.legend(fontsize=11)
    ax1.grid(True, linestyle=':', alpha=0.7)

    # --- Subplot 2: Validation Loss ---
    ax2.plot(epochs_gpt2, gpt2_val, label=model_names[0], color='blue', marker='o', linestyle='--')
    ax2.plot(epochs_gemma, gemma_val, label=model_names[1], color='red', marker='^', linestyle='--')

    ax2.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Cross-Entropy Loss', fontsize=12)
    ax2.set_xticks(x_ticks)
    ax2.legend(fontsize=11)
    ax2.grid(True, linestyle=':', alpha=0.7)

    # Adjust layout so the plots don't overlap
    plt.tight_layout()
    plt.show()

def generate_response(model, tokenizer, prompt, max_new_tokens=200, temperature=0.7):
    """Generate a single response given a prompt."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    formatted_prompt = f"### Prompt:\n{prompt}\n\n### Response:\n"
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1
        )

    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = full_output.split("### Response:\n")[-1].strip()
    return response


def compare_models(gpt2_model, gpt2_tokenizer, gemma_model, gemma_tokenizer, prompts):
    """Generate and display responses from both models side by side."""
    print("MODEL COMPARISON: GPT-2 Medium vs Gemma 3 270M (SFT)".center(80))

    for i, prompt in enumerate(prompts, 1):
        print(f"\n[Prompt {i}]: {prompt}\n")

        gpt2_res = generate_response(gpt2_model, gpt2_tokenizer, prompt)
        gemma_res = generate_response(gemma_model, gemma_tokenizer, prompt)

        print("-" * 80)
        print("GPT-2 Medium:")
        print(f"{gpt2_res}")
        print("-" * 80)
        print("Gemma 3 270M:")
        print(f"{gemma_res}")
        print("=" * 80)

def save_sft_checkpoint(model, tokenizer, save_path):
    """Save LoRA model and tokenizer to disk."""
    os.makedirs(save_path, exist_ok=True)

    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)