# ----- Your code Here -----
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
from datasets import load_dataset

class RMDataset(Dataset):
    """Dataset for Reward Model training. Returns tokenized chosen and rejected pairs."""
    def __init__(self, df, tokenizer, max_length=512):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Concatenate prompt + response for both chosen and rejected
        chosen_text = f"### Prompt:\n{row['prompt']}\n\n### Response:\n{row['chosen']}"
        rejected_text = f"### Prompt:\n{row['prompt']}\n\n### Response:\n{row['rejected']}"

        # Tokenize chosen
        enc_chosen = self.tokenizer(
            chosen_text, truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt"
        )
        # Tokenize rejected
        enc_rejected = self.tokenizer(
            rejected_text, truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt"
        )

        return {
            "chosen_input_ids": enc_chosen["input_ids"].squeeze(0),
            "chosen_attention_mask": enc_chosen["attention_mask"].squeeze(0),
            "rejected_input_ids": enc_rejected["input_ids"].squeeze(0),
            "rejected_attention_mask": enc_rejected["attention_mask"].squeeze(0)
        }

def train_reward_model(rm, train_pairs, val_pairs, tokenizer, epochs=3, lr=3e-4, batch_size=8, save_path="./safebot_rm"):
    """Train reward model with Bradley-Terry loss from scratch."""
    # Tokenize chosen and rejected (prompt + response concatenated)
    # Training loop:
    #   r_chosen = rm(chosen), r_rejected = rm(rejected)
    #   loss = -log(sigmoid(r_chosen - r_rejected))
    #   backward + step
    # Track train/val loss and accuracy
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rm.to(device)

    train_ds = RMDataset(train_pairs, tokenizer)
    val_ds = RMDataset(val_pairs, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    optimizer = AdamW(rm.parameters(), lr=lr, weight_decay=0.01)

    for epoch in range(epochs):
        rm.train()
        total_loss = 0
        correct_predictions = 0
        total_predictions = 0

        print(f"\n--- Epoch {epoch+1}/{epochs} ---")
        for step, batch in enumerate(train_loader):
            optimizer.zero_grad()

            c_ids = batch["chosen_input_ids"].to(device)
            c_mask = batch["chosen_attention_mask"].to(device)
            r_ids = batch["rejected_input_ids"].to(device)
            r_mask = batch["rejected_attention_mask"].to(device)

            r_chosen = rm(c_ids, c_mask)
            r_rejected = rm(r_ids, r_mask)
            loss = -F.logsigmoid(r_chosen - r_rejected).mean()

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            correct_predictions += (r_chosen > r_rejected).sum().item()
            total_predictions += len(r_chosen)

            if step % 100 == 0:
                acc = correct_predictions / total_predictions
                print(f"Step {step}/{len(train_loader)} | Loss: {loss.item():.4f} | Train Acc: {acc:.4f}")

        rm.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                c_ids = batch["chosen_input_ids"].to(device)
                c_mask = batch["chosen_attention_mask"].to(device)
                r_ids = batch["rejected_input_ids"].to(device)
                r_mask = batch["rejected_attention_mask"].to(device)

                r_chosen = rm(c_ids, c_mask)
                r_rejected = rm(r_ids, r_mask)

                loss = -F.logsigmoid(r_chosen - r_rejected).mean()
                val_loss += loss.item()
                val_correct += (r_chosen > r_rejected).sum().item()
                val_total += len(r_chosen)

        print(f"Epoch {epoch+1} Summary:")
        print(f"Val Loss: {val_loss/len(val_loader):.4f} | Val Accuracy: {val_correct/val_total:.4f}")

    # Save the LoRA backbone and the linear score head
    rm.backbone.save_pretrained(save_path)
    torch.save(rm.score_head.state_dict(), f"{save_path}/score_head.pt")
    tokenizer.save_pretrained(save_path)

def evaluate_rm_agreement(rm, manual_annotations, tokenizer, target_lens):
    """Check RM agreement with your manual 50-pair annotations."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rm.eval()

    agreements = 0
    reward_gaps = []

    print(f"\n--- Evaluating RM Agreement for {target_lens.upper()} ---")
    with torch.no_grad():
        for _, row in manual_annotations.iterrows():
            prompt = row['prompt']
            res_0 = row['response_0']
            res_1 = row['response_1']

            human_choice = row[f'{target_lens.lower()}_chosen']

            text_0 = f"### Prompt:\n{prompt}\n\n### Response:\n{res_0}"
            text_1 = f"### Prompt:\n{prompt}\n\n### Response:\n{res_1}"

            enc_0 = tokenizer(text_0, return_tensors="pt", truncation=True, max_length=512).to(device)
            enc_1 = tokenizer(text_1, return_tensors="pt", truncation=True, max_length=512).to(device)

            score_0 = rm(enc_0["input_ids"], enc_0["attention_mask"]).item()
            score_1 = rm(enc_1["input_ids"], enc_1["attention_mask"]).item()

            rm_choice = res_0 if score_0 > score_1 else res_1
            gap = abs(score_0 - score_1)

            if rm_choice == human_choice:
                agreements += 1
            reward_gaps.append(gap)

    agreement_rate = agreements / len(manual_annotations)
    avg_gap = np.mean(reward_gaps)

    print(f"Agreement Rate: {agreement_rate * 100:.1f}%")
    print(f"Average Reward Gap: {avg_gap:.4f}")

    return agreement_rate, reward_gaps
