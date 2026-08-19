import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model


def load_gpt2_with_lora(lora_rank=8):
    """Load GPT-2 Medium with LoRA applied to attention layers."""
    # Load tokenizer, set pad token
    # Load model
    # Create LoraConfig targeting c_attn, c_proj
    # Apply LoRA with get_peft_model
    # Print trainable vs total params
    model_id = "gpt2-medium"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_id)

    config = LoraConfig(
        r = lora_rank,
        lora_alpha = 32,
        target_modules = ["c_attn", "c_proj"],
        lora_dropout = 0.05,
        bias = "none",
        task_type = "CAUSAL_LM"
    )

    model = get_peft_model(model, config)

    # Print trainable vs total params
    print("GPT-2 Medium LoRA Parameters:")
    print_trainable_params(model)

    # Save the model
    model.save_pretrained("./gpt2_lora_weights")
    tokenizer.save_pretrained("./gpt2_lora_weights")

    return model, tokenizer


def load_gemma3_with_lora(lora_rank=8):
    """Load Gemma 3 270M with LoRA. Check model arch for target modules."""
    # Load tokenizer
    # Load model
    # Create LoraConfig (find correct target modules for Gemma 3)
    # Apply LoRA with get_peft_model
    # Print trainable vs total params
    model_id = "google/gemma-3-270m"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)

    config = LoraConfig(
        r=lora_rank,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, config)

    print("\nGemma 3 270M LoRA Parameters:")
    print_trainable_params(model)

    model.save_pretrained("./gemma3_270m_lora_weights")
    tokenizer.save_pretrained("./gemma3_270m_lora_weights")

    return model, tokenizer


def print_trainable_params(model):
    """Print trainable vs total parameter counts."""
    trainable_params = 0
    all_params = 0
    for _, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    print(f"Total Parameters: {all_params}")
    print(f"Trainable parameters: {trainable_params}")
    print(f"Trainable Percentage: {100 * trainable_params / all_params:.4f} %")
