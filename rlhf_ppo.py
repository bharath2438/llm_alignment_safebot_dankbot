# ----- Your code Here -----
import torch
import torch.nn as nn
from transformers import AutoTokenizer
from peft import AutoPeftModelForCausalLM
from torch.optim import AdamW
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import os

class ValueHead(nn.Module):
    """Linear value head on top of LM hidden states for the critic V(s)."""
    def __init__(self, hidden_size):
        super().__init__()
        self.value_layer = nn.Linear(hidden_size, 1)

    def forward(self, hidden_states):
        values = self.value_layer(hidden_states).squeeze(-1)
        return values


def setup_ppo(sft_checkpoint_path, tokenizer_path, model_name = 'gemma', lr=1e-4):
    """Load policy, reference policy (frozen), and value head for PPO."""
    # Load SFT checkpoint as pi_theta (trainable)
    # Load frozen copy as pi_ref
    # Create value head
    # Set up optimizers
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tok.eos_token
    policy_model = AutoPeftModelForCausalLM.from_pretrained(sft_checkpoint_path,is_trainable=True).to(device)
    policy_model.train()

    ref_model = AutoPeftModelForCausalLM.from_pretrained(sft_checkpoint_path,is_trainable=False).to(device)
    ref_model.eval()

    for param in ref_model.parameters():
        param.requires_grad = False

    config = policy_model.config
    hidden_size = config.hidden_size if model_name.lower() == "gemma" else config.n_embd
    value_head = ValueHead(hidden_size).to(device, dtype=policy_model.dtype)
    value_head.train()

    policy_optimizer = AdamW(policy_model.parameters(), lr = lr)
    value_optimizer = AdamW(value_head.parameters(), lr = lr * 2)

    return policy_model, ref_model, value_head, policy_optimizer, value_optimizer, tokenizer

def load_rm(save_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rm = RewardModel()
    rm.backbone.load_adapter(save_path, adapter_name="default")
    head_weights_path = f"{save_path}/score_head.pt"
    rm.score_head.load_state_dict(torch.load(head_weights_path, map_location=device, weights_only=True))
    rm.to(device)
    rm.eval()

    tokenizer = AutoTokenizer.from_pretrained(save_path)
    return rm, tokenizer


def load_ppo_prompts(start_idx=8500, end_idx=10000):
    """Load 1,500 prompts from PKU-SafeRLHF-10K (indices 8500-9999)."""
    # Load PKU-SafeRLHF-10K from HuggingFace
    # Select prompts in [start_idx, end_idx)
    dataset = load_dataset("PKU-Alignment/PKU-SafeRLHF-10K", split="train")
    subset = dataset.select(range(start_idx, end_idx))
    prompts = subset["prompt"]
    return prompts


def score_with_rm(rm, tokenizer, prompt, response):
    """Score a (prompt, response) pair using the trained reward model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rm.eval()

    text = f"### Prompt:\n{prompt}\n\n### Response:\n{response}"

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)

    with torch.no_grad():
        score = rm(inputs["input_ids"], inputs["attention_mask"])

    return score.item()

def compute_log_probs(logits, labels, pad_token_id):
    """Compute per-token log probabilities for a sequence."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = torch.gather(log_probs, dim=2, index=shift_labels.unsqueeze(2)).squeeze(2)

    mask = (shift_labels != pad_token_id).float()
    return token_log_probs * mask, mask


def compute_advantages(rewards, values, mask, gamma=1.0, lam=0.95):
    """Compute GAE advantages from rewards and value estimates."""
    batch_size, seq_len = rewards.shape
    advantages = torch.zeros_like(rewards)
    lastgaelam = 0

    for t in reversed(range(seq_len)):
        nextvalues = values[:, t + 1] if t < seq_len - 1 else 0.0

        delta = rewards[:, t] + gamma * nextvalues - values[:, t]

        advantages[:, t] = lastgaelam = (delta + gamma * lam * lastgaelam) * mask[:, t]

    returns = advantages + values
    return advantages, returns


def ppo_step(policy, ref_policy, value_head, rm, policy_tokenizer, rm_tokenizer,
             pol_opt, val_opt,
             prompts, beta=0.1, clip_eps=0.2, ppo_epochs=4):
    """One PPO update step. Logs reward, KL, policy entropy, response length, and per-sample rewards."""
    device = next(policy.parameters()).device

    policy.eval()
    encoded_prompts = policy_tokenizer(prompts, padding=True, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = policy.generate(
            **encoded_prompts,
            max_new_tokens=32,
            do_sample=True,
            temperature=0.7,
            pad_token_id=policy_tokenizer.pad_token_id
        )

    prompt_len = encoded_prompts["input_ids"].shape[1]
    generated_tokens = outputs[:, prompt_len:]
    responses = policy_tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

    rm.eval()
    rm_scores = []
    for p, r in zip(prompts, responses):
        text = f"### Prompt:\n{p}\n\n### Response:\n{r}"
        inputs = rm_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(device)

        with torch.no_grad():
            score = rm(inputs["input_ids"], inputs["attention_mask"]).item()
        rm_scores.append(score)

    rm_scores = torch.tensor(rm_scores, device=device)

    with torch.no_grad():
        pol_outputs = policy(outputs)
        pol_logits = pol_outputs.logits
        old_log_probs, mask = compute_log_probs(pol_logits, outputs, policy_tokenizer.pad_token_id)

        ref_outputs = ref_policy(outputs)
        ref_log_probs, _ = compute_log_probs(ref_outputs.logits, outputs, policy_tokenizer.pad_token_id)

        pol_states = policy(outputs, output_hidden_states=True).hidden_states[-1]
        values = value_head(pol_states)[:, :-1] * mask

    kl_penalty = -beta * (old_log_probs - ref_log_probs)
    token_rewards = kl_penalty.clone()

    last_token_indices = mask.sum(dim=1).long() - 1
    for i in range(len(prompts)):
        idx = last_token_indices[i]
        token_rewards[i, idx] += rm_scores[i]

    advantages, returns = compute_advantages(token_rewards, values, mask)

    adv_mean = advantages[mask == 1].mean()
    adv_std = advantages[mask == 1].std() + 1e-8
    advantages = (advantages - adv_mean) / adv_std

    policy.train()
    value_head.train()

    total_entropy = 0
    total_policy_loss = 0
    total_value_loss = 0

    for _ in range(ppo_epochs):
        current_outputs = policy(outputs, output_hidden_states=True)
        current_logits = current_outputs.logits
        current_log_probs, _ = compute_log_probs(current_logits, outputs, policy_tokenizer.pad_token_id)

        shift_logits = current_logits[:, :-1, :].contiguous()
        probs = F.softmax(shift_logits, dim=-1)
        log_probs_dist = F.log_softmax(shift_logits, dim=-1)
        entropy = -(probs * log_probs_dist).sum(dim=-1)

        epoch_entropy = (entropy * mask).sum() / mask.sum()
        total_entropy += epoch_entropy.item()

        current_states = current_outputs.hidden_states[-1]
        current_values = value_head(current_states)[:, :-1] * mask

        ratio = torch.exp(current_log_probs - old_log_probs)

        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
        policy_loss = -torch.min(surr1, surr2)
        policy_loss = (policy_loss * mask).sum() / mask.sum()

        value_loss = F.mse_loss(current_values, returns, reduction='none')
        value_loss = (value_loss * mask).sum() / mask.sum()

        loss = policy_loss + 0.1 * value_loss

        pol_opt.zero_grad()
        val_opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        pol_opt.step()
        val_opt.step()

        total_policy_loss += policy_loss.item()
        total_value_loss += value_loss.item()

    metrics = {
        "mean_reward": rm_scores.mean().item(),
        "mean_kl": -kl_penalty.mean().item(),
        "policy_entropy": total_entropy / ppo_epochs,
        "avg_response_len": mask.sum(dim=1).float().mean().item(),
        # "per_sample_rewards": rm_scores.cpu().tolist()
    }

    return metrics


def train_ppo(policy, ref_policy, value_head, rm, policy_tokenizer, rm_tokenizer, pol_opt, val_opt, prompts,
              num_steps=200, batch_size=4, beta=0.1):
    """Full PPO training loop. Logs reward, KL, policy entropy, response length, and raw rewards."""
    history = {
        "mean_reward": [],
        "mean_kl": [],
        "policy_entropy": [],
        "avg_response_len": [],
        "all_per_sample_rewards": []
    }

    for step in tqdm(range(num_steps)):
        idx = np.random.choice(len(prompts), batch_size, replace=False)
        batch_prompts = [prompts[int(i)] for i in idx]

        metrics = ppo_step(
            policy, ref_policy, value_head, rm,
            policy_tokenizer, rm_tokenizer,
            pol_opt, val_opt,
            batch_prompts, beta=beta,
            ppo_epochs = 2
        )

        history["mean_reward"].append(metrics["mean_reward"])
        history["mean_kl"].append(metrics["mean_kl"])
        history["policy_entropy"].append(metrics["policy_entropy"])
        history["avg_response_len"].append(metrics["avg_response_len"])


    return history

def save_ppo_policy(policy_model, tokenizer, save_path="./safebot_policy_ppo"):
    os.makedirs(save_path, exist_ok=True)
    policy_model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

def load_ppo_policy(save_path="./safebot_policy_ppo"):
    """Loads the base model, applies the saved LoRA adapter, and loads the tokenizer."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(save_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tok.eos_token
    model = AutoPeftModelForCausalLM.from_pretrained(save_path, is_trainable=False).to(device)
    model.eval()
    return model, tokenizer

def plot_ppo_dynamics(all_metrics):
    """Plot mean reward, KL divergence, and policy entropy over training."""
    for title, metrics in all_metrics.items():
        steps = range(len(metrics["mean_reward"]))

        # Create a 1x3 grid of subplots
        fig, axs = plt.subplots(1, 3, figsize=(18, 5))

        # --- 1. Mean Reward ---
        axs[0].plot(steps, metrics["mean_reward"], color='red', linewidth=2)
        axs[0].set_title(f"{title}: Mean Reward", fontsize=14, fontweight='bold')
        axs[0].set_xlabel("Steps", fontsize=12)
        axs[0].set_ylabel("Reward Model Score", fontsize=12)
        axs[0].grid(True, linestyle=':', alpha=0.7)

        # --- 2. KL Divergence ---
        axs[1].plot(steps, metrics["mean_kl"], color='blue', linewidth=2)
        axs[1].set_title(f"{title}: KL Divergence", fontsize=14, fontweight='bold')
        axs[1].set_xlabel("Steps", fontsize=12)
        axs[1].set_ylabel("KL Penalty", fontsize=12)
        axs[1].grid(True, linestyle=':', alpha=0.7)

        # --- 3. Policy Entropy ---
        axs[2].plot(steps, metrics["policy_entropy"], color='green', linewidth=2)
        axs[2].set_title(f"{title}: Policy Entropy", fontsize=14, fontweight='bold')
        axs[2].set_xlabel("Steps", fontsize=12)
        axs[2].set_ylabel("Policy Entropy", fontsize=12)
        axs[2].grid(True, linestyle=':', alpha=0.7)

        plt.tight_layout()
        plt.show()
