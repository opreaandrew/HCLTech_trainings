# Assignment 2: Audio Similarity Finder

## Overview

Find similar audio files using **Wav2Vec2** deep learning model and **FAISS** vector search. This implementation follows the reference notebook `GenAI/Speech-and-Video/latest_speech_video/similar_audio_files.ipynb`.

## Technology Stack

- **Wav2Vec2**: Facebook's pretrained audio model (`facebook/wav2vec2-base-960h`)
- **FAISS**: Facebook AI Similarity Search for efficient vector similarity
- **Librosa**: Audio loading and preprocessing at 16kHz
- **PyTorch**: Deep learning framework
- **Transformers**: Hugging Face library for Wav2Vec2

## How It Works

1. **Audio Loading**: Load audio files at 16kHz sampling rate using librosa
2. **Embedding Extraction**: Use Wav2Vec2 model to convert audio to 768-dimensional embeddings via mean pooling
3. **Index Building**: Create FAISS IndexFlatL2 from all audio embeddings
4. **Similarity Search**: Find nearest neighbors using L2 distance
5. **Results Display**: Show similarity percentages with visual progress bars

## Prerequisites

### GPU (Optional but Recommended)

The model will automatically use CUDA if available, otherwise falls back to CPU.

### Install Dependencies

```bash
pip install -r requirements.txt
```

Dependencies:
- `torch` - PyTorch for deep learning
- `transformers` - Hugging Face Wav2Vec2 model
- `faiss-cpu` - Vector similarity search
- `librosa` - Audio loading and preprocessing
- `numpy` - Numerical operations
- `soundfile` - Audio file I/O backend

## Setup

1. Ensure audio files are in `audio_samples/` directory:
   ```bash
   ls audio_samples/
   ```

2. On first run, the Wav2Vec2 model (~360MB) will be downloaded automatically from Hugging Face

## Usage

### Basic Usage

```bash
python project2.py --upload your_audio.mp3
```

This will:
- Download Wav2Vec2 model (first time only)
- Build FAISS index from `audio_samples/` directory
- Find and display top 5 similar audio files with similarity percentages

### Advanced Options

```bash
# Specify custom audio library
python project2.py --upload test.wav --audio-dir /path/to/audio/library

# Show top 10 results
python project2.py --upload test.wav --top-k 10

# Force rebuild of index (after adding new audio files)
python project2.py --upload test.wav --rebuild-index

# Use different Wav2Vec2 model
python project2.py --upload test.wav --model-name facebook/wav2vec2-large

# Custom index location
python project2.py --upload test.wav --index-file ./my_index.faiss
```

### Full Help

```bash
python project2.py --help
```

## Example Output

```
============================================================
AUDIO SIMILARITY FINDER
Using Wav2Vec2 + FAISS
============================================================

Using device: cuda
Loading model: facebook/wav2vec2-base-960h
[OK] Model loaded

============================================================
BUILDING AUDIO INDEX
============================================================
Found 9 audio files

Embedding audio files...
  [1/9] diabara-drum-ensemble-296697.mp3
  [2/9] gertep-rigta-sample-429455.mp3
  ...
  [9/9] cat-meow-9-fx-306185.mp3

Creating FAISS index with dimension 768...
[OK] Index built successfully with 9 audio files

Saving FAISS index to: ./audio_index.faiss
[OK] Index saved

============================================================
QUERY AUDIO: cat-meow-7-fx-306186.mp3
============================================================

Searching for similar audio...

============================================================
TOP 5 SIMILAR AUDIO FILES
============================================================

1. santur-guitar-melody-with-delay-315261.mp3
   Similarity: 100.00% [##################################################]
   L2 Distance: 2.1046

2. cat-meow-14-fx-306189.mp3
   Similarity: 78.83% [#######################################-----------]
   L2 Distance: 2.4243

3. sunflower-street-drumloop-85bpm-163900.mp3
   Similarity: 34.20% [#################---------------------------------]
   L2 Distance: 3.2883

4. diabara-drum-ensemble-296697.mp3
   Similarity: 4.76% [##------------------------------------------------]
   L2 Distance: 4.3333

5. cat-meow-8-fx-306184.mp3
   Similarity: 0.00% [--------------------------------------------------]
   L2 Distance: 4.9553

============================================================
```

## Similarity Scoring

The implementation uses an intelligent similarity scoring algorithm:

```python
# Normalize L2 distances to 0-1 range within current results
normalized = (distance - min_distance) / distance_range

# Apply exponential scaling for better visual differentiation
similarity = 100 * (1 - normalized) ** 2
```

This approach:
- Shows the best match as 100%
- Applies exponential decay (squared) for better visual spread
- Maintains correct ranking by L2 distance
- Provides intuitive percentage-based understanding

## Performance

- **First Run (Index Building)**: ~3-5 seconds per audio file on CUDA, ~10-15 seconds on CPU
- **Subsequent Runs (Index Loading)**: <1 second
- **Model Download**: ~360MB (one-time, automatic)
- **Model Memory**: ~400MB RAM when loaded
- **Dependencies**: ~2GB total (PyTorch + transformers + FAISS)

## How Wav2Vec2 Works

Wav2Vec2 is a self-supervised model pretrained on 960 hours of English speech:

1. **Input**: Raw audio waveform at 16kHz
2. **Context Encoder**: CNN + Transformer processes the waveform
3. **Output**: 768-dimensional embeddings per time step
4. **Mean Pooling**: Average across time to get fixed-size vector

The embeddings capture:
- Acoustic features (pitch, timbre, tone)
- Temporal patterns (rhythm, cadence)
- Semantic content (for speech)
- Audio texture and quality

## Why Wav2Vec2 + FAISS?

### Advantages

| Feature | Traditional MFCC | Wav2Vec2 |
|---------|-----------------|----------|
| **Learning** | Hand-crafted | Deep learned from data |
| **Dimensions** | ~40 | 768 |
| **Semantic Understanding** | Low | High |
| **Robustness** | Brittle to noise | Robust |
| **Generalization** | Limited | Generalizes well |
| **GenAI Native** | No | Yes |

### Benefits of FAISS

- **Exact Search**: IndexFlatL2 provides exact nearest neighbor search
- **Efficiency**: Optimized C++ implementation
- **Scalability**: Handles thousands of audio files easily
- **Persistence**: Save/load index from disk

## Supported Audio Formats

- WAV (.wav)
- MP3 (.mp3)
- FLAC (.flac)
- OGG (.ogg)
- M4A (.m4a)

All formats are loaded at 16kHz mono for consistency.

## Troubleshooting

### "CUDA out of memory"

```bash
# Force CPU usage
CUDA_VISIBLE_DEVICES="" python project2.py --upload test.wav
```

### "Model download failed"

```bash
# Manually download model
python -c "from transformers import Wav2Vec2Model; Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base-960h')"
```

### "No audio files found"

```bash
# Create directory and add files
mkdir -p audio_samples
cp /path/to/audio/*.mp3 audio_samples/
```

### "Some weights not initialized" warning

This is normal. The model works fine for embedding extraction without fine-tuning.

## Implementation Details

### Key Functions

**`get_audio_embedding(audio_path, processor, model, device)`**
- Loads audio at 16kHz using librosa
- Processes with Wav2Vec2Processor
- Extracts embeddings via model forward pass
- Applies mean pooling over time dimension
- Returns 768-dimensional numpy array

**`build_audio_index(audio_dir, processor, model, device)`**
- Finds all audio files (multiple formats)
- Generates embeddings for each file
- Creates FAISS IndexFlatL2 index
- Returns index and file path list

**`search_similar_audio(query_path, index, audio_paths, processor, model, device, top_k)`**
- Embeds query audio
- Searches FAISS index for top-k neighbors
- Filters out query file itself
- Returns results with L2 distances

### Index Persistence

The implementation saves two files:
- `audio_index.faiss` - FAISS binary index
- `audio_index.faiss.paths` - Text file with audio file paths (one per line)

On subsequent runs, if index exists and `--rebuild-index` is not specified, the cached index is loaded for instant search.

## Extending This Project

**Ideas:**
- Add audio visualization (spectrograms, waveforms using matplotlib)
- Implement audio clustering (k-means on embeddings)
- Build web UI with Gradio or Streamlit
- Support batch search queries
- Add audio preprocessing (noise reduction using noisereduce)
- Fine-tune Wav2Vec2 on specific audio domain
- Add support for audio metadata search
- Implement duration and quality filters

## Credits

- **Wav2Vec2**: Facebook AI Research (FAIR)
- **FAISS**: Facebook AI Research (FAIR)
- **Transformers**: Hugging Face
- **Librosa**: Audio analysis library

## Citation

```bibtex
@article{baevski2020wav2vec,
  title={wav2vec 2.0: A framework for self-supervised learning of speech representations},
  author={Baevski, Alexei and Zhou, Yuhao and Mohamed, Abdelrahman and Auli, Michael},
  journal={Advances in Neural Information Processing Systems},
  volume={33},
  pages={12449--12460},
  year={2020}
}
```
