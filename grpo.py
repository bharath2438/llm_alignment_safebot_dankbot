# ----- Your code Here -----

def get_batch_log_probs(logits, labels, pad_token_id):
    """Helper to compute log probabilities of the generated tokens."""
    # Shift so that tokens < n predict n
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    # Calculate log probs
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = torch.gather(log_probs, dim=2, index=shift_labels.unsqueeze(2)).squeeze(2)

    # Create mask (0 for pad tokens)
    mask = (shift_labels != pad_token_id).float()
    return token_log_probs, mask

def grpo_step(policy, ref_policy, rm, policy_tokenizer, rm_tokenizer, prompts, optimizer, group_size=4, beta=0.1, clip_eps=0.2):
    """One GRPO update step (no value network)."""
    # For each prompt, generate group_size responses
    # Score all with RM
    # Normalize rewards within each group (subtract mean, divide by std)
    # Use normalized rewards as advantages
    # PPO-style clipped loss (no value loss needed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    expanded_prompts = [p for p in prompts for _ in range(group_size)]

    policy.eval() # Eval mode for generation
    encoded = policy_tokenizer(expanded_prompts, padding=True, return_tensors="pt").to(device)
    prompt_length = encoded["input_ids"].shape[1]

    with torch.no_grad():
        outputs = policy.generate(
            **encoded, max_new_tokens=32, do_sample=True,
            temperature=0.7, pad_token_id=policy_tokenizer.pad_token_id
        )

    generated_texts = policy_tokenizer.batch_decode(outputs, skip_special_tokens=True)

    rm_encoded = rm_tokenizer(
        generated_texts,
        padding=True,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        rm_outputs = rm(input_ids=rm_encoded["input_ids"],
            attention_mask=rm_encoded["attention_mask"])
        rewards = rm_outputs.squeeze(-1)

    rewards_reshaped = rewards.view(-1, group_size)
    mean_rewards = rewards_reshaped.mean(dim=1, keepdim=True)
    std_rewards = rewards_reshaped.std(dim=1, keepdim=True) + 1e-8

    advantages = (rewards_reshaped - mean_rewards) / std_rewards
    advantages = advantages.view(-1) # Flatten back to match batch dimension

    with torch.no_grad():
        old_logits = policy(outputs).logits
        old_log_probs, mask = get_batch_log_probs(old_logits, outputs, policy_tokenizer.pad_token_id)

        ref_logits = ref_policy(outputs).logits
        ref_log_probs, _ = get_batch_log_probs(ref_logits, outputs, policy_tokenizer.pad_token_id)

    policy.train()
    current_logits = policy(outputs).logits
    current_log_probs, _ = get_batch_log_probs(current_logits, outputs, policy_tokenizer.pad_token_id)

    response_mask = mask.clone()
    response_mask[:, :prompt_length - 1] = 0

    shift_logits = current_logits[:, :-1, :].contiguous()
    probs = F.softmax(shift_logits, dim=-1)
    log_probs_dist = F.log_softmax(shift_logits, dim=-1)
    entropy_dist = -(probs * log_probs_dist).sum(dim=-1)

    mean_entropy = (entropy_dist * response_mask).sum() / response_mask.sum()

    ratio = torch.exp(current_log_probs - old_log_probs)

    adv_expanded = advantages.unsqueeze(1).expand_as(ratio)

    surr1 = ratio * adv_expanded
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_expanded
    pg_loss = -torch.min(surr1, surr2)

    prob_ratio = torch.exp(ref_log_probs - current_log_probs)
    kl_div = prob_ratio - torch.log(prob_ratio) - 1.0

    loss = (pg_loss + beta * kl_div) * response_mask
    loss = loss.sum() / response_mask.sum()

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
    optimizer.step()

    return loss.item(), rewards.mean().item(), kl_div[response_mask == 1].mean().item(), mean_entropy.item()


def train_grpo(policy, ref_policy, rm, policy_tokenizer, rm_tokenizer, prompts, optimizer, num_steps=200, group_size=4, beta=0.1, batch_size=1):
    """Full GRPO training loop for SafeBot. Track reward, KL per step."""
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-5)

    history = {"loss": [], "mean_reward": [], "mean_kl": [], 'policy_entropy':[]}
    for step in tqdm(range(num_steps)):
        idx = np.random.choice(len(prompts), batch_size, replace=False)
        batch_prompts = [prompts[int(i)] for i in idx]

        loss, reward, kl, entropy = grpo_step(
            policy=policy,
            ref_policy=ref_policy,
            rm=rm,
            policy_tokenizer = policy_tokenizer,
            rm_tokenizer = rm_tokenizer,
            prompts=batch_prompts,
            optimizer=optimizer,
            group_size=group_size,
            beta=beta
        )

        history["loss"].append(loss)
        history["mean_reward"].append(reward)
        history["mean_kl"].append(kl)
        history['policy_entropy'].append(entropy)

    return history

import gc
grpo_prompts = load_ppo_prompts(start_idx=8500, end_idx=10000)

sft_checkpoint_gpt2 = "/content/sft_checkpoint_gpt2"
# --- SafeBot (Standard Beta) ---
gpt2_policy, gpt2_ref, _, gpt2_p_opt, _, gpt2_tok = setup_ppo(
    sft_checkpoint_path=sft_checkpoint_gpt2,
    tokenizer_path=sft_checkpoint_gpt2,
    model_name="gpt2-m",
    lr = 1e-5
)
safebot_rm, safebot_rm_tok = load_rm("/content/safebot_rm")
grpo_history = train_grpo(
    policy=gpt2_policy,
    ref_policy=gpt2_ref,
    rm=safebot_rm,
    policy_tokenizer = gpt2_tok,
    rm_tokenizer=safebot_rm_tok,
    prompts=grpo_prompts,
    optimizer = gpt2_p_opt,
    num_steps=100,
    group_size=4,
    beta=0.5,
    batch_size=1
)
plot_ppo_dynamics({"SafeBot GRPO with GPT2": grpo_history})
gpt2_policy.save_pretrained("./safebot_grpo_gpt2")
gpt2_tok.save_pretrained("./safebot_grpo_gpt2")

del gpt2_policy, gpt2_ref, gpt2_p_opt, gpt2_tok
torch.cuda.empty_cache()
gc.collect()

import gc
sft_checkpoint_gemma = "/content/sft_checkpoint_gemma3"
gemma_policy, gemma_ref, _, gemma_p_opt, _, gemma_tok = setup_ppo(
    sft_checkpoint_path=sft_checkpoint_gemma,
    tokenizer_path=sft_checkpoint_gemma,
    model_name="gemma",
    lr = 1e-5
)

grpo_history = train_grpo(
    policy = gemma_policy,
    ref_policy = gemma_ref,
    rm = safebot_rm,
    policy_tokenizer = gemma_tok,
    rm_tokenizer = safebot_rm_tok,
    prompts = grpo_prompts,
    optimizer = gemma_p_opt,
    num_steps=100,
    group_size=4,
    beta=0.5,
    batch_size=1
)
plot_ppo_dynamics({"SafeBot GRPO with Gemma":grpo_history})

gemma_policy.save_pretrained("./safebot_grpo_gemma")
gemma_tok.save_pretrained("./safebot_grpo_gemma")
del gemma_policy, gemma_ref, gemma_p_opt, gemma_tok
torch.cuda.empty_cache()
gc.collect()

import gc
dataset = load_dolly_dataset(5000)
dataset = dataset.map(format_for_sft)
sft_splits = prepare_sft_splits(dataset)
val_texts = sft_splits["validation"]["text"]
gpt2_ppl, gemma_ppl = 17.0130, 10.7728

safe_gpt2_policy, safe_gpt2_tok = load_ppo_policy('/content/safebot_grpo_gpt2')
safebot_gpt2_ppl = compute_perplexity(safe_gpt2_policy, safe_gpt2_tok, val_texts)
del safe_gpt2_policy, safe_gpt2_tok
torch.cuda.empty_cache()
gc.collect()

safe_gemma_policy, safe_gemma_tok = load_ppo_policy('/content/safebot_grpo_gemma')
safebot_gemma_ppl = compute_perplexity(safe_gemma_policy, safe_gemma_tok, val_texts)
del safe_gemma_policy, safe_gemma_tok
torch.cuda.empty_cache()
gc.collect()


print(f"Baseline SFT GPT2 PPL: {gpt2_ppl:.4f}")
print(f"SafeBot-GPT2 with GRPO PPL: {safebot_gpt2_ppl:.4f}")
print(f"Baseline SFT Gemma PPL: {gemma_ppl:.4f}")
print(f"SafeBot-Gemma with GRPO PPL: {safebot_gemma_ppl:.4f}")

# ----- Your code Here -----


def cross_model_grpo(gemma_sft_path, safebot_rm, rm_tokenizer, prompts, num_steps=200, beta=0.1):
    """Train Gemma 3 with GRPO using the SafeBot RM (DistilBERT) as reward signal."""
    # Load Gemma 3 SFT checkpoint as policy
    # Load frozen copy as pi_ref
    # Use SafeBot RM (shared DistilBERT-based model) for scoring
    # Run GRPO training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gemma_tok = AutoTokenizer.from_pretrained(gemma_sft_path)
    gemma_tok.padding_side = "left"
    if gemma_tok.pad_token is None:
        gemma_tok.pad_token = gemma_tok.eos_token

    gemma_policy = AutoPeftModelForCausalLM.from_pretrained(
        gemma_sft_path,
        is_trainable=True,
        torch_dtype=torch.bfloat16
    ).to(device)

    gemma_ref = AutoPeftModelForCausalLM.from_pretrained(
        gemma_sft_path,
        is_trainable=False,
        torch_dtype=torch.bfloat16
    ).to(device)

    optimizer = torch.optim.AdamW(gemma_policy.parameters(), lr=5e-6)

    history = train_grpo(
        policy=gemma_policy,
        ref_policy=gemma_ref,
        rm=safebot_rm,
        policy_tokenizer=gemma_tok,
        rm_tokenizer=rm_tokenizer,
        prompts=prompts,
        optimizer=optimizer,
        num_steps=num_steps,
        group_size=4,
        beta=beta,
        batch_size=1
    )

    return history, gemma_policy, gemma_tok


import gc

grpo_prompts = load_ppo_prompts(start_idx=8500, end_idx=10000)
safebot_rm, safebot_rm_tok = load_rm("/content/safebot_rm")

cross_model_hist, gemma_policy, gemma_tok = cross_model_grpo(
    '/content/sft_checkpoint_gemma3',
    safebot_rm, safebot_rm_tok,
    grpo_prompts,
    num_steps=100,
    beta=0.5
)
del gemma_policy, gemma_tok
torch.cuda.empty_cache()
gc.collect()

plot_ppo_dynamics({"SafeBot CMRT with Gemma":cross_model_hist})

