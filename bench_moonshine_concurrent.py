#!/usr/bin/env python3
"""Benchmark Moonshine Streaming Medium — max concurrent streams on L4 GPU.

Tests 1→N concurrent threads sharing a single model to find the scaling limit.
"""

import time
import torch
import numpy as np
import soundfile as sf
import librosa
import threading
import concurrent.futures
from transformers import MoonshineStreamingForConditionalGeneration, AutoProcessor

AUDIO_DIR = "/home/ubuntu/dev/whisper-stt/scripts/audio"
MODEL_ID = "UsefulSensors/moonshine-streaming-medium"
FILE = f"{AUDIO_DIR}/simplest-short_16k.wav"
DURATION = 12.1


def load_audio(filepath, target_sr):
    audio, sr = sf.read(filepath, dtype="float32")
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    return audio


def main():
    device = "cuda:0"
    dtype = torch.float16

    print("Loading model...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(MODEL_ID)
    model = model.to(device).to(dtype)

    sr = processor.feature_extractor.sampling_rate
    token_limit_factor = 6.5 / sr

    audio = load_audio(FILE, sr)
    actual_dur = len(audio) / sr

    # Pre-build inputs
    inputs = processor(audio, return_tensors="pt", sampling_rate=sr)
    inputs = inputs.to(device, dtype)
    seq_lens = inputs.attention_mask.sum(dim=-1)
    max_length = max(int((seq_lens * token_limit_factor).max().item()), 10)

    # Warmup
    with torch.no_grad():
        _ = model.generate(**inputs, max_length=max_length)
    torch.cuda.synchronize()

    vram_after_warmup = torch.cuda.max_memory_allocated() / 1024**2
    print(f"VRAM after warmup: {vram_after_warmup:.0f} MB")
    print(f"Audio: simplest-short_16k.wav ({actual_dur:.1f}s)")
    print()

    lock = threading.Lock()

    def transcribe_one(idx):
        """Single transcription — serialize on GPU lock."""
        # Each thread builds its own input copy
        inp = processor(audio, return_tensors="pt", sampling_rate=sr)
        inp = inp.to(device, dtype)
        sl = inp.attention_mask.sum(dim=-1)
        ml = max(int((sl * token_limit_factor).max().item()), 10)

        with lock:
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.no_grad():
                out = model.generate(**inp, max_length=ml)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

        text = processor.decode(out[0], skip_special_tokens=True)
        return idx, elapsed, len(text)

    def transcribe_unlocked(idx):
        """Single transcription — no lock, true concurrent GPU access."""
        inp = processor(audio, return_tensors="pt", sampling_rate=sr)
        inp = inp.to(device, dtype)
        sl = inp.attention_mask.sum(dim=-1)
        ml = max(int((sl * token_limit_factor).max().item()), 10)

        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inp, max_length=ml)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        text = processor.decode(out[0], skip_special_tokens=True)
        return idx, elapsed, len(text)

    # ── Test 1: Serialized (lock) — baseline throughput ──
    print("=" * 70)
    print("Serialized (locked) — measures per-request latency")
    print("=" * 70)

    for n in [1, 2, 3, 4, 5, 8, 10]:
        torch.cuda.reset_peak_memory_stats()
        wall_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            futs = [pool.submit(transcribe_one, i) for i in range(n)]
            results = [f.result() for f in futs]
        wall_time = time.perf_counter() - wall_start
        peak = torch.cuda.max_memory_allocated() / 1024**2

        times = [r[1] for r in results]
        total_audio = actual_dur * n
        throughput = total_audio / wall_time

        print(f"  {n:2d} streams: wall={wall_time*1000:.0f}ms  "
              f"avg_per={sum(times)/len(times)*1000:.0f}ms  "
              f"throughput={throughput:.1f}x  "
              f"peak_vram={peak:.0f}MB")

    # ── Test 2: Unlocked — test true concurrent GPU kernels ──
    print()
    print("=" * 70)
    print("Unlocked (concurrent GPU) — can GPU handle parallel inference?")
    print("=" * 70)

    for n in [1, 2, 3, 4, 5, 8, 10]:
        torch.cuda.reset_peak_memory_stats()
        try:
            wall_start = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
                futs = [pool.submit(transcribe_unlocked, i) for i in range(n)]
                results = [f.result() for f in futs]
            wall_time = time.perf_counter() - wall_start
            peak = torch.cuda.max_memory_allocated() / 1024**2

            times = [r[1] for r in results]
            total_audio = actual_dur * n
            throughput = total_audio / wall_time

            print(f"  {n:2d} streams: wall={wall_time*1000:.0f}ms  "
                  f"avg_per={sum(times)/len(times)*1000:.0f}ms  "
                  f"throughput={throughput:.1f}x  "
                  f"peak_vram={peak:.0f}MB")
        except Exception as e:
            print(f"  {n:2d} streams: FAILED — {type(e).__name__}: {e}")
            break

    # ── Test 3: Batched — if processor supports batch ──
    print()
    print("=" * 70)
    print("Batched inference — single forward pass with batch>1")
    print("=" * 70)

    for batch_size in [1, 2, 4, 8]:
        try:
            torch.cuda.reset_peak_memory_stats()
            # Build batched input
            batch_audio = [audio] * batch_size
            batch_inputs = processor(
                batch_audio,
                return_tensors="pt",
                sampling_rate=sr,
                padding=True,
            )
            batch_inputs = batch_inputs.to(device, dtype)

            sl = batch_inputs.attention_mask.sum(dim=-1)
            ml = max(int(sl.max().item() * token_limit_factor), 10)

            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.no_grad():
                out = model.generate(**batch_inputs, max_length=ml)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated() / 1024**2

            total_audio = actual_dur * batch_size
            throughput = total_audio / elapsed

            # Decode all
            texts = processor.batch_decode(out, skip_special_tokens=True)
            ok = all(len(t.strip()) > 20 for t in texts)

            print(f"  batch={batch_size:2d}: time={elapsed*1000:.0f}ms  "
                  f"throughput={throughput:.1f}x  "
                  f"peak_vram={peak:.0f}MB  "
                  f"text_ok={ok}")
        except Exception as e:
            print(f"  batch={batch_size:2d}: FAILED — {type(e).__name__}: {str(e)[:100]}")

    print()
    print("Final peak VRAM:", f"{torch.cuda.max_memory_allocated()/1024**2:.0f} MB")


if __name__ == "__main__":
    main()
