#!/usr/bin/env python3

"""
implement transfer learning using an LLM that is used by all like Mistral or Claude with a small dataset for a chosen task
"""

from unsloth import FastLanguageModel
import torch
import gc
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import Dataset

# 1. Load Model
max_seq_length = 512
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/mistral-7b-v0.3-bnb-4bit",
    max_seq_length = max_seq_length,
    load_in_4bit = True,
)

# 2. Domain Adaptation
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
)

# 3. Small "Log Specialist" Dataset
log_data = {
    "log": [
        "ERROR: [auth] 401 Unauthorized for user 'admin' at 192.168.1.1",
        "CRITICAL: [db] Connection timeout after 3000ms. Pool exhausted.",
        "WARN: [disk] Usage at 92%. Mount point /var/logs",
        "ERROR: [api] 500 Internal Server Error - NullPointerException at line 42",
        "DEBUG: [mem] GC cycle started. 450MB reclaimed."
    ],
    "explanation": [
        "A user tried to log in with the wrong password from a local network IP.",
        "The database is overloaded. Too many people are trying to connect at once.",
        "The server is running out of space for logs. Cleanup is required soon.",
        "The application code crashed because it tried to access data that doesn't exist.",
        "System maintenance: The server is cleaning up unused memory to keep things fast."
    ]
}

def format_transfer_data(examples):
    texts = [f"<s>[INST] Explain this log: {l} [/INST] {e} </s>" 
             for l, e in zip(examples["log"], examples["explanation"])]
    return tokenizer(texts, truncation=True, max_length=max_seq_length, padding="max_length")

dataset = Dataset.from_dict(log_data).map(format_transfer_data, batched=True)

# 4. Training (Transferring knowledge to the Log domain)
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    max_seq_length = max_seq_length,
    args = TrainingArguments(
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 4,
        max_steps = 20, # Very fast for a small dataset
        learning_rate = 2e-4,
        bf16 = True,
        logging_steps = 1,
        output_dir = "log_specialist_weights",
        optim = "adamw_8bit",
    ),
)

trainer.train()

# 5. Clean Memory and Export
model.save_pretrained("log_lora_weights")
del model, trainer, dataset
gc.collect()
torch.cuda.empty_cache()

# 6. Re-load for GGUF Export
model, tokenizer = FastLanguageModel.from_pretrained(model_name="log_lora_weights", load_in_4bit=True)
model.save_pretrained_gguf("log_specialist_gguf", tokenizer, quantization_method="q4_k_m")