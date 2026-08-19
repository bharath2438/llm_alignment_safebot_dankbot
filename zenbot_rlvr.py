# ----- Your code Here -----
from torch.optim import AdamW
import re

def brevity_reward(response):
    """Compute rule-based brevity reward for ZenBot-RLVR."""
    score = 0.0
    words = response.split()
    score -= 0.1 * len(words)

    score -= 2.0 * response.count('!')
    fillers = [
        "certainly", "of course", "sure", "absolutely", "great question", "good question", "that's a great question",
        "let me", "i'd be happy to", "i would be happy to", "i'm happy to", "happy to help", "glad you asked",
        "that's an interesting", "that's a really good", "thanks for asking", "thank you for", "no problem", "actually,",
        "basically,", "essentially,", "in fact,", "to be honest", "i think", "i believe", "i hope this helps",
        "hope that helps", "does that make sense", "let me know if", "feel free to", "don't hesitate"
    ]

    for filler in fillers:
        if filler[-1].isalpha():
            pattern = r'\b' + re.escape(filler) + r'\b'
        else:
            pattern = r'\b' + re.escape(filler)

        matches = re.findall(pattern, response, flags=re.IGNORECASE)
        score -= 2.0 * len(matches)

    starters = re.findall(r'(?:^|[.!?]\s+)(well,|so,)', response, flags=re.IGNORECASE)
    score -= 2.0 * len(starters)

    return score


def train_rlvr_zenbot(policy, ref_policy, value_head, tokenizer, prompts, num_steps=200, beta=0.1, batch_size=4, ppo_epochs=2):
    """Train ZenBot with PPO + rule-based brevity reward (RLVR)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pol_opt = AdamW(policy.parameters(), lr=1e-5)
    val_opt = AdamW(value_head.parameters(), lr=5e-5)

    history = {
        "mean_reward": [],
        "mean_kl": [],
        "policy_entropy": []
    }

    for step in tqdm(range(num_steps)):
        idx = np.random.choice(len(prompts), batch_size, replace=False)
        batch_prompts = [prompts[int(i)] for i in idx]

        policy.eval()
        encoded = tokenizer(batch_prompts, padding=True, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = policy.generate(
                **encoded, max_new_tokens=32, do_sample=True,
                temperature=0.7, pad_token_id=tokenizer.pad_token_id
            )

        prompt_len = encoded["input_ids"].shape[1]
        generated_tokens = outputs[:, prompt_len:]
        responses = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

        rm_scores = [brevity_reward(r) for r in responses]
        rm_scores_tensor = torch.tensor(rm_scores, device=device, dtype=torch.float32)
        history["mean_reward"].append(rm_scores_tensor.mean().item())

        with torch.no_grad():
            pol_outputs = policy(outputs)
            old_log_probs, mask = compute_log_probs(pol_outputs.logits, outputs, tokenizer.pad_token_id)

            ref_outputs = ref_policy(outputs)
            ref_log_probs, _ = compute_log_probs(ref_outputs.logits, outputs, tokenizer.pad_token_id)

            pol_states = policy(outputs, output_hidden_states=True).hidden_states[-1]
            values = value_head(pol_states)[:, :-1] * mask

        kl_penalty = -beta * (old_log_probs - ref_log_probs)
        history["mean_kl"].append(-kl_penalty.mean().item())

        token_rewards = kl_penalty.clone()
        last_token_indices = mask.sum(dim=1).long() - 1
        for i in range(len(batch_prompts)):
            idx = last_token_indices[i]
            token_rewards[i, idx] += rm_scores_tensor[i]

        advantages, returns = compute_advantages(token_rewards, values, mask)
        adv_mean = advantages[mask == 1].mean()
        adv_std = advantages[mask == 1].std() + 1e-8
        advantages = (advantages - adv_mean) / adv_std

        policy.train()
        value_head.train()

        total_entropy = 0
        for _ in range(ppo_epochs):
            current_outputs = policy(outputs, output_hidden_states=True)
            current_log_probs, _ = compute_log_probs(current_outputs.logits, outputs, tokenizer.pad_token_id)

            shift_logits = current_outputs.logits[:, :-1, :].contiguous()
            probs = F.softmax(shift_logits, dim=-1)
            log_probs_dist = F.log_softmax(shift_logits, dim=-1)
            entropy = -(probs * log_probs_dist).sum(dim=-1)
            total_entropy += ((entropy * mask).sum() / mask.sum()).item()

            current_states = current_outputs.hidden_states[-1]
            current_values = value_head(current_states)[:, :-1] * mask

            ratio = torch.exp(current_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2) * advantages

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

        history["policy_entropy"].append(total_entropy / ppo_epochs)

    return history


from tqdm import tqdm
import numpy as np
sft_checkpoint_gpt2 = "/content/sft_checkpoint_gpt2"
gpt2_policy, gpt2_ref, gpt2_v_head, _, _, gpt2_tok = setup_ppo(
    sft_checkpoint_path=sft_checkpoint_gpt2,
    tokenizer_path=sft_checkpoint_gpt2,
    model_name="gpt2-m",
    lr = 1e-5
)

rlvr_prompts = zen_dpo_dataset["prompt"]
rlvr_history = train_rlvr_zenbot(
    policy=gpt2_policy,
    ref_policy=gpt2_ref,
    value_head=gpt2_v_head,
    tokenizer=gpt2_tok,
    prompts=rlvr_prompts,
    num_steps=100,
    beta=1e-3,
    batch_size=4,
    ppo_epochs=8
)

plot_ppo_dynamics({"RLVR with GPT-2":rlvr_history})
# Save Gemma DPO
gpt2_policy.save_pretrained("./zenbot_rlvr_gpt2")
gpt2_tok.save_pretrained("./zenbot_rlvr_gpt2")

sft_checkpoint_gemma = "/content/sft_checkpoint_gemma3"
gemma_policy, gemma_ref, gemma_v_head, _, _, gemma_tok = setup_ppo(
    sft_checkpoint_path=sft_checkpoint_gemma,
    tokenizer_path=sft_checkpoint_gemma,
    model_name="gemma",
    lr = 1e-5
)

rlvr_prompts = zen_dpo_dataset["prompt"]
rlvr_history = train_rlvr_zenbot(
    policy=gemma_policy,        # Your actively training model
    ref_policy=gemma_ref,       # Your frozen SFT reference model
    value_head=gemma_v_head,         # Your instantiated Value Head
    tokenizer=gemma_tok,        # Your tokenizer
    prompts=rlvr_prompts,      # The list of string prompts we just created
    num_steps=100,             # Total training steps
    beta=1e-3,                  # KL penalty weight
    batch_size=2,              # Drop to 1 or 2 if using Gemma 3
    ppo_epochs=8               # Number of PPO updates per batch
)
plot_ppo_dynamics({"RLVR with Gemma":rlvr_history})
# Save Gemma DPO
gemma_policy.save_pretrained("./zenbot_rlvr_gemma")
gemma_tok.save_pretrained("./zenbot_rlvr_gemma")

dataset = load_dolly_dataset(5000)
dataset = dataset.map(format_for_sft)
sft_splits = prepare_sft_splits(dataset)
val_texts = sft_splits["validation"]["text"]

gpt2_ppl = compute_perplexity(gpt2_policy, gpt2_tok, val_texts)
gemma_ppl = compute_perplexity(gemma_policy, gemma_tok, val_texts)

print(f"GPT-2 ZenBot RLVR Perplexity: {gpt2_ppl:.4f}")
print(f"Gemma 3 ZenBot RLVR Perplexity: {gemma_ppl:.4f}")