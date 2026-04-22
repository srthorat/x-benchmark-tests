#!/usr/bin/env python3
"""Benchmark Qwen3-ASR-0.6B on L4 GPU.

Tests:
1. Model loading + VRAM
2. Quality on all test audio files
3. Speed (single file, batch)
4. Language detection
"""

import os
import sys
import time
import gc

import numpy as np
import soundfile as sf
import torch

AUDIO_DIR = "/home/ubuntu/dev/whisper-stt/scripts/audio"
AUDIO_FILES = {
    "simplest-short": os.path.join(AUDIO_DIR, "simplest-short_16k.wav"),
    "simple": os.path.join(AUDIO_DIR, "simple_16k.wav"),
    "hard": os.path.join(AUDIO_DIR, "hard_16k.wav"),
    "hindi": os.path.join(AUDIO_DIR, "hindi_16k.wav"),
}


def nvidia_smi_used_mb():
    import subprocess
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True
        )
        return int(result.stdout.strip())
    except:
        return 0


def get_gpu_mem_mb():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return torch.cuda.memory_allocated() / 1024 / 1024
    return 0


def main():
    from qwen_asr import Qwen3ASRModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()}")

    # ---- 1. Model Loading & VRAM ----
    print("\n" + "="*70)
    print("  MODEL LOADING & VRAM")
    print("="*70)

    mem_before = get_gpu_mem_mb()
    smi_before = nvidia_smi_used_mb()

    load_start = time.perf_counter()
    model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-0.6B",
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_new_tokens=512,
    )
    load_time = time.perf_counter() - load_start

    mem_after = get_gpu_mem_mb()
    smi_after = nvidia_smi_used_mb()

    print(f"  Load time:          {load_time:.2f}s")
    print(f"  VRAM (torch alloc): {mem_after - mem_before:.0f} MB")
    print(f"  VRAM (nvidia-smi):  {smi_after - smi_before:.0f} MB")
    print(f"  Total GPU used:     {smi_after} MB")

    # ---- 2. Warmup ----
    print("\n  Warming up...")
    results = model.transcribe(
        audio=AUDIO_FILES["simplest-short"],
        language=None,
    )
    print(f"  Warmup done. Detected: {results[0].language}")

    # ---- 3. Quality + Speed Benchmark ----
    print("\n" + "="*70)
    print("  SINGLE-FILE QUALITY & SPEED")
    print("="*70)

    all_results = {}
    for name, path in AUDIO_FILES.items():
        samples, sr = sf.read(path)
        if samples.ndim > 1:
            samples = samples[:, 0]
        audio_dur = len(samples) / sr

        # Warmup this file
        model.transcribe(audio=path, language=None)

        # Timed runs (3x average)
        times = []
        text = ""
        lang = ""
        for _ in range(3):
            t0 = time.perf_counter()
            res = model.transcribe(audio=path, language=None)
            elapsed = time.perf_counter() - t0
            times.append(elapsed)
            text = res[0].text
            lang = res[0].language

        avg_time = np.mean(times)
        rtfx = audio_dur / avg_time

        print(f"\n  {name} ({audio_dur:.1f}s):")
        print(f"    Language: {lang}")
        print(f"    Avg time: {avg_time:.3f}s | RTFx: {rtfx:.1f}x")
        print(f"    Text: {text[:200]}")

        all_results[name] = {
            "duration": audio_dur,
            "time": avg_time,
            "rtfx": rtfx,
            "text": text,
            "language": lang,
        }

    # ---- 4. Batch inference (all files at once) ----
    print("\n" + "="*70)
    print("  BATCH INFERENCE (all 4 files at once)")
    print("="*70)

    all_paths = list(AUDIO_FILES.values())
    all_names = list(AUDIO_FILES.keys())
    total_audio_dur = sum(v["duration"] for v in all_results.values())

    # Warmup batch
    model.transcribe(audio=all_paths, language=None)

    times_batch = []
    for _ in range(3):
        t0 = time.perf_counter()
        batch_res = model.transcribe(audio=all_paths, language=None)
        elapsed = time.perf_counter() - t0
        times_batch.append(elapsed)

    avg_batch = np.mean(times_batch)
    batch_rtfx = total_audio_dur / avg_batch
    print(f"  Total audio: {total_audio_dur:.1f}s")
    print(f"  Batch time:  {avg_batch:.3f}s | RTFx: {batch_rtfx:.1f}x")
    for i, name in enumerate(all_names):
        print(f"    {name}: [{batch_res[i].language}] {batch_res[i].text[:120]}")

    # ---- 5. Throughput test: repeat same file N times ----
    print("\n" + "="*70)
    print("  THROUGHPUT TEST (simplest-short × N)")
    print("="*70)

    test_path = AUDIO_FILES["simplest-short"]
    test_dur = all_results["simplest-short"]["duration"]

    for n in [1, 4, 8, 16, 32]:
        batch_paths = [test_path] * n
        total_dur = test_dur * n

        # Warmup at this batch size
        model.transcribe(audio=batch_paths, language=None)

        t0 = time.perf_counter()
        res = model.transcribe(audio=batch_paths, language=None)
        elapsed = time.perf_counter() - t0
        rtfx = total_dur / elapsed
        print(f"  batch={n:3d}: {elapsed:.3f}s, RTFx={rtfx:.1f}x, total_audio={total_dur:.0f}s")

    # ---- 6. Language-forced comparison ----
    print("\n" + "="*70)
    print("  LANGUAGE FORCING TEST")
    print("="*70)

    for name, path in AUDIO_FILES.items():
        # Auto-detect vs forced English
        res_auto = model.transcribe(audio=path, language=None)
        res_en = model.transcribe(audio=path, language="English")
        print(f"\n  {name}:")
        print(f"    Auto [{res_auto[0].language}]: {res_auto[0].text[:120]}")
        print(f"    English:  {res_en[0].text[:120]}")
        if name == "hindi":
            res_hi = model.transcribe(audio=path, language="Hindi")
            print(f"    Hindi:    {res_hi[0].text[:120]}")

    # ---- SUMMARY ----
    print("\n" + "="*70)
    print("  FINAL SUMMARY")
    print("="*70)

    print(f"\n  {'File':<20} {'Duration':>8} {'RTFx':>8} {'Language':>10}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*10}")
    for name in AUDIO_FILES:
        r = all_results[name]
        print(f"  {name:<20} {r['duration']:>7.1f}s {r['rtfx']:>7.1f}x {r['language']:>10}")

    print(f"\n  VRAM: {smi_after - smi_before} MB")
    print(f"  Batch RTFx (4 files): {batch_rtfx:.1f}x")
    print(f"  Final GPU: {nvidia_smi_used_mb()} MB")


if __name__ == "__main__":
    main()
