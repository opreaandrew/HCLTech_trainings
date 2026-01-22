import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

base_model_id = "mistralai/Mistral-7B-v0.3"
adapter_path = "./mistral_medical_adapter"

# 1. Load Base Model in 4-bit (Same as training)
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
base_model = AutoModelForCausalLM.from_pretrained(base_model_id, quantization_config=bnb_config, device_map="auto")

# 2. Load the Adapter on top
model = PeftModel.from_pretrained(base_model, adapter_path)
tokenizer = AutoTokenizer.from_pretrained(base_model_id)

# 3. Chat Loop
print("\nMistral QLoRA Medical Assistant ready.")
while True:
    q = input("\nPatient Question: ")
    if q.lower() in ['exit', 'quit']: break
    
    inputs = tokenizer(f"Patient: {q}\nDoctor: ", return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens=100, temperature=0.7)
    
    print("\n--- Response ---")
    print(tokenizer.decode(outputs[0], skip_special_tokens=True).split("Doctor: ")[-1])