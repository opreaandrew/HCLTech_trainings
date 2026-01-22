#!/usr/bin/env python3

"""
perform training of an LLM built from scratch using transformer library which is of reasonably sized using a suitable dataset such as Wikipedia text and test the LLM
"""

from datasets import load_dataset
from transformers import (
    GPT2Config, 
    GPT2LMHeadModel, 
    GPT2TokenizerFast, 
    DataCollatorForLanguageModeling, 
    Trainer, 
    TrainingArguments
)

# 1. MODEL CONFIGURATION
config = GPT2Config(
    vocab_size=50257,
    n_positions=512,
    n_embd=256,
    n_layer=6,
    n_head=8,
    bos_token_id=50256,
    eos_token_id=50256,
)

# Initialize model from scratch
model = GPT2LMHeadModel(config)

# Use the standard GPT2 tokenizer as our base vocabulary
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# 2. LOAD AND TOKENIZE DATASET
print("Loading Wikipedia (Wikitext-2)...")
dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=512)

tokenized_datasets = dataset.map(
    tokenize_function, 
    batched=True, 
    num_proc=4, 
    remove_columns=["text"]
)

# Filter out empty lines
tokenized_datasets = tokenized_datasets.filter(lambda x: len(x["input_ids"]) > 0)

# 3. TRAINING ARGUMENTS
training_args = TrainingArguments(
    output_dir="./scratch_wiki_model",
    overwrite_output_dir=True,
    num_train_epochs=5,
    per_device_train_batch_size=12,
    gradient_accumulation_steps=2,
    save_steps=500,
    save_total_limit=2,
    fp16=True,
    logging_steps=50,
    learning_rate=5e-4,
    weight_decay=0.01,
)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=tokenized_datasets,
)

# 4. TRAINING LOOP
print("Starting training from scratch. Initial loss should be around 10.8...")
trainer.train()

# Save the final model
model.save_pretrained("./my_wiki_llm")
tokenizer.save_pretrained("./my_wiki_llm")
print("Model saved to ./my_wiki_llm")