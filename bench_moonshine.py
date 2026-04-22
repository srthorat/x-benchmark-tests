#!/usr/bin/env python3
"""Benchmark Moonshine Streaming Medium on L4 GPU.

Model: UsefulSensors/moonshine-streaming-medium (245M params)
Architecture: Sliding-window Transformer encoder + autoregressive decoder
WER: 6.65% (OpenASR average, beats Whisper Large v3's 7.44%)
License: MIT
"""

import time
import torch
import numpy as np
import soundfile as sf
import librosa
from transformers import MoonshineStreamingForConditionalGeneration, AutoProcessor

AUDIO_DIR = "/home/ubuntu/dev/whisper-stt/scripts/audio"
MODEL_ID = "UsefulSensors/moonshine-streaming-medium"
FILES = [
    ("simplest-short_16k.wav", 12.1),
    ("simple_16k.wav", 29.6),
    ("hard_16k.wav", 32.2),
    ("hindi_16k.wav", 16.1),
]

def load_audio(filepath, target_sr):
    """Load audio file and resample to target sample rate."""
    audio, sr = sf.read(filepath, dtype="float32")
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    return audio

def main():
    device = "cuda:0"
    dtype = torch.float16

    print("=" * 70)
    print(f"Loading model: {MODEL_ID}")
    print("=" * 70)
    
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(MODEL_ID)
    model = model.to(device).to(dtype)
    load_time = time.perf_counter() - t0
    
    sr = processor.feature_extractor.sampling_rate
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    vram_mb = torch.cuda.memory_allocated() / 1024**2
    
    print(f"  Parameters:  {params_m:.0f}M")
    print(f"  VRAM:        {vram_mb:.0f} MB")
    print(f"  Sample rate: {sr} Hz")
    print(f"  Load time:   {load_time:.1f}s")
    print(f"  dtype:       {dtype}")
    print()

    # Token limit factor from model card recommendation
    token_limit_factor = 6.5 / sr

    print("=" * 70)
    print("Quality + Latency Benchmark")
    print("=" * 70)
    print()

    for fname, expected_dur in FILES:
        fpath = f"{AUDIO_DIR}/{fname}"
        audio = load_audio(fpath, sr)
        actual_dur = len(audio) / sr
        
        inputs = processor(audio, return_tensors="pt", sampling_rate=sr)
        inputs = inputs.to(device, dtype)
        
        # Token limit to avoid hallucination
        seq_lens = inputs.attention_mask.sum(dim=-1)
        max_length = int((seq_lens * token_limit_factor).max().item())
        max_length = max(max_length, 10)  # minimum
        
        # Warmup on first file
        if fname == FILES[0][0]:
            with torch.no_grad():
                _ = model.generate(**inputs, max_length=max_length)
            torch.cuda.synchronize()
        
        # Timed run
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_length=max_length)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        
        text = processor.decode(generated_ids[0], skip_special_tokens=True)
        rtfx = actual_dur / elapsed
        
        print(f"--- {fname} ({actual_dur:.1f}s) ---")
        print(f"  Time:  {elapsed*1000:.0f}ms")
        print(f"  RTFx:  {rtfx:.1f}x")
        print(f"  Text:  {text.strip()}")
        print()

    # Repeated runs for consistency
    print("=" * 70)
    print("Repeated runs: simplest-short_16k.wav (5 runs)")
    print("=" * 70)
    
    fpath = f"{AUDIO_DIR}/simplest-short_16k.wav"
    audio = load_audio(fpath, sr)
    actual_dur = len(audio) / sr
    inputs = processor(audio, return_tensors="pt", sampling_rate=sr)
    inputs = inputs.to(device, dtype)
    seq_lens = inputs.attention_mask.sum(dim=-1)
    max_length = int((seq_lens * token_limit_factor).max().item())
    max_length = max(max_length, 10)
    
    times = []
    for i in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_length=max_length)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        print(f"  Run {i+1}: {elapsed*1000:.0f}ms  RTFx={actual_dur/elapsed:.1f}x")
    
    avg = sum(times) / len(times)
    print(f"  Avg:   {avg*1000:.0f}ms  RTFx={actual_dur/avg:.1f}x")
    print()
    
    # Peak VRAM
    peak_vram = torch.cuda.max_memory_allocated() / 1024**2
    print(f"Peak VRAM: {peak_vram:.0f} MB")


if __name__ == "__main__":
    main()
