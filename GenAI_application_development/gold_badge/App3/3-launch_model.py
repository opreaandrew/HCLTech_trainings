from transformers import GPT2LMHeadModel, GPT2TokenizerFast
import torch

# 1. Load the model and tokenizer from your saved folder
model_path = "./my_wiki_llm"
model = GPT2LMHeadModel.from_pretrained(model_path)
tokenizer = GPT2TokenizerFast.from_pretrained(model_path)

# Move model to GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

print(f"Model loaded on {device}. Type 'exit' to quit.")

while True:
    # 2. Get user input
    user_prompt = input("\nEnter prompt: ")
    if user_prompt.lower() in ["exit", "quit"]:
        break

    # 3. Process input (Text -> Numbers)
    input_ids = tokenizer.encode(user_prompt, return_tensors="pt").to(device)

    # 4. Generate response
    output = model.generate(
        input_ids, 
        max_length=50, 
        do_sample=True,      # Let the model be creative
        top_k=50,            # Only look at top 50 likely words
        top_p=0.95,          # Cumulative probability filter
        temperature=0.8,     # Controls 'randomness' (1.0 = wild, 0.1 = rigid)
        pad_token_id=tokenizer.eos_token_id
    )

    # 5. Output response (Numbers -> Text)
    generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
    print(f"\n--- Model Output ---\n{generated_text}")