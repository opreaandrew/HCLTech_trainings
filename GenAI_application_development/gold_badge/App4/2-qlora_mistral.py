#!/usr/bin/env python3

"""
Implement QLoRA fine tuning of a model from scratch preferably a commercial LLM like mistral or Claude
"""

import torch
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    BitsAndBytesConfig, 
    TrainingArguments, 
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset

model_id = "mistralai/Mistral-7B-v0.3"

# 1. 4-BIT QUANTIZATION CONFIG
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

# 2. LOAD MODEL & TOKENIZER
model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    quantization_config=bnb_config, 
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

# 3. PREPARE FOR LORA
model = prepare_model_for_kbit_training(model)
lora_config = LoraConfig(
    r=16, 
    lora_alpha=32, 
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], # Mistral layers
    lora_dropout=0.05, 
    bias="none", 
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

# 4. DATASET (Small slice of medical data)
dataset = load_dataset("lavita/ChatDoctor-iCliniq", split="train[:200]")
def format_func(example):
    return tokenizer(f"Patient: {example['input']}\nDoctor: {example['answer_chatdoctor']}", truncation=True, max_length=512)

tokenized_dataset = dataset.map(format_func, batched=False)

# 5. TRAINING ARGS (Optimized for 8GB VRAM)
training_args = TrainingArguments(
    output_dir="./mistral_qlora_results",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    max_steps=50,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=1,
    optim="paged_adamw_32bit"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)

print("Starting QLoRA Fine-tuning...")
trainer.train()

# 6. SAVE ADAPTERS ONLY
model.save_pretrained("./mistral_medical_adapter")
print("Training complete. Adapter saved.")