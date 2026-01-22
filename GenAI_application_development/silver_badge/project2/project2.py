"""
Assignment 2:
write a python program to find similar audio files to the one you upload.
Store many audio files and compare the one you upload with the stored ones. Using torchaudio framework or any other appropriate framework
"""

import os, argparse, torch, librosa, faiss
import numpy as np
from pathlib import Path
from typing import List, Tuple
from transformers import Wav2Vec2Model, Wav2Vec2Processor

def get_audio_embedding(audio_path: str, processor, model, device: str) -> np.ndarray:
    try:
        waveform, sr = librosa.load(audio_path, sr=16000)
        inputs = processor(waveform, sampling_rate=16000, return_tensors="pt", padding=True).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            hidden_states = outputs.last_hidden_state
            embedding = hidden_states.mean(dim=1).squeeze().cpu().numpy()
        
        return embedding
        
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None

def build_audio_index(audio_dir: str, processor, model, device: str) -> Tuple[faiss.Index, List[str]]:
    print(f"\n{'='*60}")
    print("BUILDING AUDIO INDEX")
    print(f"{'='*60}")
    
    audio_extensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
    audio_files = []
    for ext in audio_extensions:
        audio_files.extend(Path(audio_dir).glob(f'*{ext}'))
        audio_files.extend(Path(audio_dir).glob(f'*{ext.upper()}'))
    
    if not audio_files:
        print(f"No audio files found in {audio_dir}")
        return None, []
    
    print(f"Found {len(audio_files)} audio files")
    
    embeddings = []
    valid_paths = []
    
    print("\nEmbedding audio files...")
    for i, audio_file in enumerate(audio_files, 1):
        print(f"  [{i}/{len(audio_files)}] {audio_file.name}")
        
        vec = get_audio_embedding(str(audio_file), processor, model, device)
        if vec is not None:
            embeddings.append(vec)
            valid_paths.append(str(audio_file))
    
    if not embeddings:
        print("No valid audio files could be processed")
        return None, []
    
    embeddings = np.stack(embeddings).astype("float32")
    
    dimension = embeddings.shape[1]
    print(f"\nCreating FAISS index with dimension {dimension}...")
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    
    print(f"[OK] Index built successfully with {len(valid_paths)} audio files")
    
    return index, valid_paths

def search_similar_audio(
    query_path: str,
    index: faiss.Index,
    audio_paths: List[str],
    processor,
    model,
    device: str,
    top_k: int = 5
) -> List[Tuple[str, float]]:
    print(f"\n{'='*60}")
    print(f"QUERY AUDIO: {Path(query_path).name}")
    print(f"{'='*60}")
    
    query_vec = get_audio_embedding(query_path, processor, model, device)
    if query_vec is None:
        print("Failed to extract embedding from query audio")
        return []
    
    query_vec = query_vec.astype("float32").reshape(1, -1)
    
    print("\nSearching for similar audio...")
    distances, indices = index.search(query_vec, top_k + 5)
    
    results = []
    for idx, dist in zip(indices[0], distances[0]):
        filepath = audio_paths[idx]
        
        if os.path.abspath(filepath) == os.path.abspath(query_path):
            continue
        
        results.append((Path(filepath).name, float(dist)))
        
        if len(results) >= top_k:
            break
    
    return results

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Audio Similarity Finder using Wav2Vec2 and FAISS'
    )
    parser.add_argument('--upload', required=True, help='Path to audio file to compare')
    parser.add_argument('--audio-dir', default='./audio_samples',
                       help='Directory with stored audio files (default: ./audio_samples)')
    parser.add_argument('--top-k', type=int, default=5,
                       help='Number of similar files to show (default: 5)')
    parser.add_argument('--model-name', default='facebook/wav2vec2-base-960h',
                       help='Wav2Vec2 model to use (default: facebook/wav2vec2-base-960h)')
    parser.add_argument('--rebuild-index', action='store_true',
                       help='Force rebuild of the FAISS index')
    parser.add_argument('--index-file', default='./audio_index.faiss',
                       help='FAISS index file path (default: ./audio_index.faiss)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.upload):
        print(f"Error: Upload file not found: {args.upload}")
        return
    
    if not os.path.exists(args.audio_dir):
        print(f"Error: Audio directory not found: {args.audio_dir}")
        return
    
    print(f"\n{'='*60}")
    print("AUDIO SIMILARITY FINDER")
    print("Using Wav2Vec2 + FAISS")
    print(f"{'='*60}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")
    
    print(f"Loading model: {args.model_name}")
    processor = Wav2Vec2Processor.from_pretrained(args.model_name)
    model = Wav2Vec2Model.from_pretrained(args.model_name).to(device)
    print("[OK] Model loaded")
    
    index = None
    audio_paths = []
    
    if os.path.exists(args.index_file) and not args.rebuild_index:
        print(f"\nLoading existing FAISS index from: {args.index_file}")
        try:
            index = faiss.read_index(args.index_file)
            with open(args.index_file + '.paths', 'r') as f:
                audio_paths = [line.strip() for line in f.readlines()]
            print(f"[OK] Loaded index with {len(audio_paths)} audio files")
        except Exception as e:
            print(f"Failed to load index: {e}")
            index = None
    
    if index is None:
        index, audio_paths = build_audio_index(args.audio_dir, processor, model, device)
        
        if index is None:
            return
        
        print(f"\nSaving FAISS index to: {args.index_file}")
        faiss.write_index(index, args.index_file)
        with open(args.index_file + '.paths', 'w') as f:
            f.writelines([p + '\n' for p in audio_paths])
        print("[OK] Index saved")
    
    similar_files = search_similar_audio(
        query_path=args.upload,
        index=index,
        audio_paths=audio_paths,
        processor=processor,
        model=model,
        device=device,
        top_k=args.top_k
    )
    
    if not similar_files:
        print("\nNo similar files found")
        return
    
    print(f"\n{'='*60}")
    print(f"TOP {len(similar_files)} SIMILAR AUDIO FILES")
    print(f"{'='*60}\n")
    
    # Calculate similarity percentages with better differentiation
    max_distance = max(dist for _, dist in similar_files)
    min_distance = min(dist for _, dist in similar_files)
    distance_range = max_distance - min_distance if max_distance != min_distance else 1.0
    
    for idx, (filename, distance) in enumerate(similar_files, 1):
        # Normalize distance to 0-100 scale with better spread
        # Use exponential function for better visual differentiation
        if distance_range > 0:
            normalized = (distance - min_distance) / distance_range
            similarity = 100 * (1 - normalized) ** 2  # Squared for more spread
        else:
            similarity = 100.0
        
        bar_length = int(similarity / 2)
        bar = "#" * bar_length + "-" * (50 - bar_length)
        
        print(f"{idx}. {filename}")
        print(f"   Similarity: {similarity:.2f}% [{bar}]")
        print(f"   L2 Distance: {distance:.4f}")
        print()
    
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()
