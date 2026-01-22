# Assignment 3: Voice Translator App

## Overview
Speech-to-speech translation app supporting 5 languages:
- English (en)
- Spanish (es)
- French (fr)
- Romanian (ro)
- Hindi (hi)

## Features
- Voice input via microphone
- Speech recognition (Google Speech API - free)
- Translation (Google Translate API or Ollama Local LLM)
- Text-to-speech output
- Automatic audio playback
- Saves audio to `translation_output.mp3` in the project folder

## Prerequisites

### System Requirements
- Microphone for voice input
- Speakers/headphones for audio output

### Linux (Ubuntu/Debian):
```bash
sudo apt-get install portaudio19-dev ffmpeg
pip install -r requirements.txt
```

### macOS:
```bash
brew install portaudio ffmpeg
pip install -r requirements.txt
```

### Windows:
```bash
# Install ffmpeg from https://ffmpeg.org/download.html and add to PATH
pip install -r requirements.txt
```

## Usage

```bash
python project3.py --input_lang hi --output_lang en
```

### Options:
- `--input_lang`: Input language code (default: hi)
- `--output_lang`: Output language code (default: en)
- `--no-play`: Don't play output audio (save only)
- `--use-ollama`: Use local LLM (Ollama) for translation
- `--model`: Ollama model to use (default: gemma3:270m)

### Examples:

**Hindi to English (Default):**
```bash
python project3.py
```

**English to Spanish (Google Translate):**
```bash
python project3.py --input_lang en --output_lang es
```

**English to French (Ollama Local LLM):**
```bash
python project3.py --input_lang en --output_lang fr --use-ollama --model gemma3:270m
```

**French to Romanian:**
```bash
python project3.py --input_lang fr --output_lang ro
```

## How It Works

1. **Voice Input**: Captures speech from microphone
2. **Speech Recognition**: Converts speech to text using Google Speech Recognition
3. **Translation**: Translates text using Google Translate or Ollama
4. **Text-to-Speech**: Generates audio of translated text
5. **Playback**: Plays translated audio

## Supported Languages

| Code | Language |
|------|----------|
| en   | English  |
| es   | Spanish  |
| fr   | French   |
| ro   | Romanian |
| hi   | Hindi    |

## Troubleshooting

**No microphone detected:**
- Check microphone permissions
- Test with: `python -m speech_recognition`

**PyAudio installation fails:**
- Linux: `sudo apt-get install portaudio19-dev`
- Mac: `brew install portaudio`
- Windows: Download precompiled wheel

**Audio playback issues:**
- Install ffmpeg: `sudo apt-get install ffmpeg`
- Check system audio settings

## Notes

- Requires internet connection (uses Google APIs for recognition and default translation)
- Free tier has usage limits
- First run may download language models if using Ollama
- Microphone must be configured as default input device
