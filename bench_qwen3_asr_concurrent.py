#!/usr/bin/env python3
"""Qwen3-ASR-0.6B concurrent real-time stream test (transformers backend).

Simulates N concurrent streams feeding chunks to the model.
Since the transformers backend doesn't support true streaming,
we test: "can the model keep up with N files submitted concurrently?"
"""

import os
import sys
import time
import threading
import queue
import numpy as np
import soundfile as sf
import torch

AUDIO_DIR = "/home/ubuntu/dev/whisper-stt/scripts/audio"
AUDIO_FILES = [
    os.path.join(AUDIO_DIR, "simplest-short_16k.wav"),
    os.path.join(AUDIO_DIR, "simple_16k.wav"),
    os.path.join(AUDIO_DIR, "hard_16k.wav"),
]


def nvidia_smi_used_mb():
    import subprocess
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    return int(r.stdout.strip())


def main():
    from qwen_asr import Qwen3ASRModel

    print("Loading Qwen3-ASR-0.6B (transformers backend)...")
    model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-0.6B",
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_new_tokens=512,
    )

    # Warmup
    model.transcribe(audio=AUDIO_FILES[0], language=None)

    # Get audio durations
    durations = {}
    for f in AUDIO_FILES:
        samples, sr = sf.read(f)
        if samples.ndim > 1:
            samples = samples[:, 0]
        durations[f] = len(samples) / sr

    print(f"\nTest files: {[os.path.basename(f) for f in AUDIO_FILES]}")
    print(f"Durations: {[f'{durations[f]:.1f}s' for f in AUDIO_FILES]}")

    # Test: batch submission simulating concurrent streams
    # Each "concurrent stream" submits one file. We batch them all at once.
    print("\n" + "="*70)
    print("  CONCURRENT BATCH TEST (simulates N simultaneous requests)")
    print("="*70)

    for n_streams in [1, 2, 4, 8, 12, 16, 20, 24, 30]:
        # Round-robin assign audio files to streams
        batch_files = [AUDIO_FILES[i % len(AUDIO_FILES)] for i in range(n_streams)]
        total_audio = sum(durations[f] for f in batch_files)

        try:
            t0 = time.perf_counter()
            results = model.transcribe(audio=batch_files, language=None)
            elapsed = time.perf_counter() - t0

            # Find the slowest file ratio (for real-time check)
            max_ratio = max(elapsed / durations[f] for f in batch_files)
            is_rt = max_ratio < 1.0

            vram = nvidia_smi_used_mb()
            rtfx = total_audio / elapsed

            print(f"  streams={n_streams:3d}: {elapsed:.3f}s, RTFx={rtfx:.1f}x, "
                  f"max_wait_ratio={max_ratio:.2f}, RT={'YES' if is_rt else 'NO'}, "
                  f"VRAM={vram}MB")
        except Exception as e:
            print(f"  streams={n_streams:3d}: FAILED - {e}")
            break

    # Test with ONLY short files (12.1s) - more uniform
    print("\n" + "="*70)
    print("  UNIFORM CONCURRENT TEST (simplest-short only)")
    print("="*70)

    short_file = AUDIO_FILES[0]
    short_dur = durations[short_file]

    for n_streams in [1, 2, 4, 8, 16, 32, 48, 64]:
        batch_files = [short_file] * n_streams
        total_audio = short_dur * n_streams

        try:
            t0 = time.perf_counter()
            results = model.transcribe(audio=batch_files, language=None)
            elapsed = time.perf_counter() - t0

            is_rt = elapsed < short_dur
            rtfx = total_audio / elapsed

            print(f"  streams={n_streams:3d}: {elapsed:.3f}s, RTFx={rtfx:.1f}x, "
                  f"latency={elapsed:.2f}s vs audio={short_dur:.1f}s, "
                  f"RT={'YES' if is_rt else 'NO'}, VRAM={nvidia_smi_used_mb()}MB")
        except Exception as e:
            print(f"  streams={n_streams:3d}: FAILED - {e}")
            break

    # Real-time stream capacity estimation
    print("\n" + "="*70)
    print("  REAL-TIME CAPACITY ANALYSIS")
    print("="*70)

    # Test: what's the largest batch where elapsed < audio_duration?
    # For the short file (12.1s), find max N where batch processing time < 12.1s
    max_rt = 0
    for n in range(1, 100):
        batch_files = [short_file] * n
        t0 = time.perf_counter()
        results = model.transcribe(audio=batch_files, language=None)
        elapsed = time.perf_counter() - t0

        if elapsed < short_dur:
            max_rt = n
            print(f"  N={n:3d}: {elapsed:.3f}s < {short_dur:.1f}s => REAL-TIME OK")
        else:
            print(f"  N={n:3d}: {elapsed:.3f}s >= {short_dur:.1f}s => EXCEEDED")
            break

    print(f"\n  Max real-time concurrent streams: ~{max_rt}")
    print(f"  Final VRAM: {nvidia_smi_used_mb()} MB")


if __name__ == "__main__":
    main()
