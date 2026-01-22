#!/bin/bash
GGUF_FILE="mistral-7b-v0.3.Q4_K_M.gguf"

# Create Modelfile
cat << EOF > Modelfile
FROM ./$GGUF_FILE
PARAMETER stop "</s>"
PARAMETER stop "[INST]"
PARAMETER stop "[/INST]"
SYSTEM "You are a DevOps Log Specialist. Your job is to translate complex server logs into simple, human explanations for junior developers."
TEMPLATE """{{- if .System }}<s>[INST] {{ .System }} {{ .Prompt }} [/INST] {{- else }}<s>[INST] {{ .Prompt }} [/INST] {{- end }}"""
EOF

# Create and Run
ollama create log-expert -f Modelfile
ollama run log-expert