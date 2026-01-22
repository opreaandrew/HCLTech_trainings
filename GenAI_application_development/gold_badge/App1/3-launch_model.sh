#!/bin/bash

# Define paths
GGUF_DIR="medical_model_gguf"
GGUF_FILE="mistral-7b-v0.3.Q4_K_M.gguf"
MODEL_NAME="medical-expert"

echo "--- 1. Checking for GGUF file ---"
if [ ! -f "$GGUF_FILE" ]; then
    echo "Error: $GGUF_FILE not found in root!"
fi

echo "--- 2. Creating Modelfile ---"
cat << EOF > Modelfile
FROM ./$GGUF_FILE
PARAMETER temperature 0.3
SYSTEM "You are a specialized Medical AI assistant fine-tuned on clinical datasets. Provide professional, concise advice and always recommend consulting a doctor."
TEMPLATE """{{ if .System }}<s>[INST] {{ .System }} {{ .Prompt }} [/INST] {{ .Response }} </s>{{ end }}"""
EOF

echo "--- 3. Registering model with Ollama ---"
# This will overwrite the model if it already exists
ollama create $MODEL_NAME -f Modelfile

echo "--- 4. Launching Medical AI ---"
echo "Ask your medical question below (Ctrl+C to exit):"
ollama run $MODEL_NAME