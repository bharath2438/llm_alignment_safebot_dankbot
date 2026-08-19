# ----- Your code Here -----

import torch.nn as nn
from transformers import AutoModel
from peft import LoraConfig, get_peft_model


class RewardModel(nn.Module):
    """Reward model using DistilBERT backbone with LoRA and a scalar head."""

    def __init__(self, model_name="distilbert-base-uncased", lora_rank = 8):
        super().__init__()
        # Load pretrained encoder
        # Apply LoRA to make training feasible
        # Add linear head: hidden_size -> 1
        # Load pretrained encoder
        self.backbone = AutoModel.from_pretrained(model_name)

        lora_config = LoraConfig(
            r = lora_rank,
            lora_alpha = lora_rank * 4,
            target_modules = ["q_lin", "k_lin", "v_lin", "out_lin"],
            lora_dropout = 0.05,
            bias = "none",
            task_type = "FEATURE_EXTRACTION"
        )
        self.backbone = get_peft_model(self.backbone, lora_config)
        hidden_size = self.backbone.config.hidden_size
        self.score_head = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        # Get encoder outputs
        # Pool (e.g., CLS token or mean pooling)
        # Pass through scalar head
        # Return reward score
        # Get encoder outputs
        outputs = self.backbone(input_ids = input_ids, attention_mask = attention_mask)

        last_hidden_state = outputs.last_hidden_state
        cls_embedding = last_hidden_state[:, 0, :]
        reward = self.score_head(cls_embedding)
        return reward.squeeze(-1)
