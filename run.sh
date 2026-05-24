#!/bin/bash

echo "========================================"
echo "  JIIT Chatbot with Ollama"
echo "========================================"

# Check if Ollama is running
if ! curl -s http://localhost:11434/api/tags > /dev/null; then
    echo "Starting Ollama..."
    ollama serve &
    sleep 5
fi

# Activate virtual environment
source venv/bin/activate

# Run chatbot
python src/chatbot.py