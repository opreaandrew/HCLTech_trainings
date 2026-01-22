#!/usr/bin/env python3

"""
Implement fine tuning using an LLM that is used by all like Mistral or Claude with a small dataset for a chosen task.
"""

from unsloth import FastLanguageModel
import gc
import torch
from trl import SFTTrainer
from datasets import load_dataset
from transformers import TrainingArguments

# 1. Configuration (Running on 8GB VRAM)
max_seq_length = 512 
model_name = "unsloth/mistral-7b-v0.3-bnb-4bit" 

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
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

# 3. Load and Format Dataset
dataset = load_dataset("lavita/ChatDoctor-iCliniq", split="train[:500]")

def format_medical_prompt(examples):
    texts = [f"<s>[INST] {i} [/INST] {r} </s>" for i, r in zip(examples["input"], examples["answer_chatdoctor"])]
    return tokenizer(
        texts,
        truncation = True,
        max_length = max_seq_length,
        padding = "max_length",
    )

dataset = dataset.map(format_medical_prompt, batched = True)

# 4. Training Loop
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    max_seq_length = max_seq_length,
    args = TrainingArguments(
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 8,
        warmup_steps = 5,
        max_steps = 60, 
        learning_rate = 2e-4,
        bf16 = True,
        logging_steps = 1,
        output_dir = "outputs",
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
    ),
)

print("--- Starting Training (Check nvidia-smi in other window) ---")
trainer.train()
print("--- Training complete. Cleaning VRAM for Export... ---")

# 5. Clear memory and save LoRA weights
model.save_pretrained("medical_lora_model")
tokenizer.save_pretrained("medical_lora_model")

# Completely delete the objects from RAM/VRAM
del model
del trainer
del dataset
gc.collect()           # Python garbage collection
torch.cuda.empty_cache() # Clear GPU cache
torch.cuda.synchronize() # Wait for GPU to finish clearing

# 6. Reload and Export for Ollama
print("--- Exporting to GGUF... ---")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "medical_lora_model",
    max_seq_length = max_seq_length,
    load_in_4bit = True,
)

model.save_pretrained_gguf(
    "medical_model_gguf", 
    tokenizer, 
    quantization_method = "q4_k_m"
)
print("--- Finished! You can now use the Modelfile with Ollama. ---")