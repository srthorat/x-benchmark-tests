#!/usr/bin/env python3
"""Benchmark Qwen3-ASR-0.6B with FlashAttention 2 vs without.

Compares attn_implementation="flash_attention_2" vs default (sdpa).
"""

import os
import time
import numpy as np
import soundfile as sf
import torch
import subprocess

AUDIO_DIR = "/home/ubuntu/dev/whisper-stt/scripts/audio"
AUDIO_FILES = {
    "simplest-short": os.path.join(AUDIO_DIR, "simplest-short_16k.wav"),
    "simple": os.path.join(AUDIO_DIR, "simple_16k.wav"),
    "hard": os.path.join(AUDIO_DIR, "hard_16k.wav"),
    "hindi": os.path.join(AUDIO_DIR, "hindi_16k.wav"),
}


def smi():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    return int(r.stdout.strip())


def get_durations():
    durations = {}
    for name, path in AUDIO_FILES.items():
        samples, sr = sf.read(path)
        if samples.ndim > 1:
            samples = samples[:, 0]
        durations[name] = len(samples) / sr
    return durations


def bench_single(model, durations, label):
    print(f"\n{'='*70}")
    print(f"  SINGLE-FILE BENCHMARK ({label})")
    print(f"{'='*70}")

    results = {}
    for name, path in AUDIO_FILES.items():
        # Warmup
        model.transcribe(audio=path, language=None)

        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            res = model.transcribe(audio=path, language=None)
            elapsed = time.perf_counter() - t0
            times.append(elapsed)

        avg = np.mean(times)
        rtfx = durations[name] / avg
        results[name] = {"time": avg, "rtfx": rtfx, "text": res[0].text[:80]}
        print(f"  {name:20s}: {avg:.3f}s | RTFx={rtfx:.1f}x | {res[0].language}")

    return results


def bench_batch(model, durations, label):
    print(f"\n{'='*70}")
    print(f"  BATCH THROUGHPUT ({label})")
    print(f"{'='*70}")

    short_path = AUDIO_FILES["simplest-short"]
    short_dur = durations["simplest-short"]

    # Warmup
    model.transcribe(audio=[short_path] * 4, language=None)

    results = {}
    for n in [1, 4, 8, 16, 32, 64, 128]:
        batch = [short_path] * n
        total = short_dur * n

        t0 = time.perf_counter()
        res = model.transcribe(audio=batch, language=None)
        elapsed = time.perf_counter() - t0
        rtfx = total / elapsed
        vram = smi()
        results[n] = {"time": elapsed, "rtfx": rtfx, "vram": vram}
        print(f"  batch={n:4d}: {elapsed:.3f}s, RTFx={rtfx:.1f}x, VRAM={vram}MB")

    return results


def bench_concurrent_rt(model, durations, label):
    print(f"\n{'='*70}")
    print(f"  CONCURRENT RT CAPACITY ({label})")
    print(f"{'='*70}")

    short_path = AUDIO_FILES["simplest-short"]
    short_dur = durations["simplest-short"]

    # Warmup
    model.transcribe(audio=[short_path] * 4, language=None)

    max_rt = 0
    for n in [10, 20, 30, 40, 50, 60, 70, 80, 90, 99]:
        batch = [short_path] * n
        t0 = time.perf_counter()
        res = model.transcribe(audio=batch, language=None)
        elapsed = time.perf_counter() - t0
        is_rt = elapsed < short_dur
        rtfx = (short_dur * n) / elapsed
        if is_rt:
            max_rt = n
        print(f"  N={n:3d}: {elapsed:.3f}s vs {short_dur:.1f}s => {'RT OK' if is_rt else 'EXCEEDED'}, RTFx={rtfx:.1f}x, VRAM={smi()}MB")

    return max_rt


def main():
    from qwen_asr import Qwen3ASRModel

    durations = get_durations()

    print(f"PyTorch: {torch.__version__}")
    print(f"GPU: {torch.cuda.get_device_name()}")

    # Check flash_attn
    try:
        import flash_attn
        print(f"flash-attn: {flash_attn.__version__}")
    except ImportError:
        print("flash-attn: NOT INSTALLED")
        return

    # ---- Test with flash_attention_2 ----
    print("\n" + "#"*70)
    print("  LOADING MODEL WITH flash_attention_2")
    print("#"*70)

    mem_before = smi()
    t0 = time.perf_counter()
    model_fa = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-0.6B",
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="flash_attention_2",
        max_new_tokens=512,
    )
    load_time = time.perf_counter() - t0
    mem_after = smi()
    print(f"  Load time: {load_time:.2f}s")
    print(f"  VRAM: {mem_after - mem_before} MB (total {mem_after} MB)")

    fa_single = bench_single(model_fa, durations, "flash_attention_2")
    fa_batch = bench_batch(model_fa, durations, "flash_attention_2")
    fa_rt = bench_concurrent_rt(model_fa, durations, "flash_attention_2")

    # Free model
    del model_fa
    torch.cuda.empty_cache()
    import gc; gc.collect()
    time.sleep(2)

    # ---- Test with default (sdpa) ----
    print("\n" + "#"*70)
    print("  LOADING MODEL WITH default (sdpa)")
    print("#"*70)

    mem_before = smi()
    t0 = time.perf_counter()
    model_sdpa = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-0.6B",
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_new_tokens=512,
    )
    load_time = time.perf_counter() - t0
    mem_after = smi()
    print(f"  Load time: {load_time:.2f}s")
    print(f"  VRAM: {mem_after - mem_before} MB (total {mem_after} MB)")

    sdpa_single = bench_single(model_sdpa, durations, "sdpa (default)")
    sdpa_batch = bench_batch(model_sdpa, durations, "sdpa (default)")
    sdpa_rt = bench_concurrent_rt(model_sdpa, durations, "sdpa (default)")

    # ---- COMPARISON ----
    print("\n" + "="*70)
    print("  COMPARISON: flash_attention_2 vs sdpa (default)")
    print("="*70)

    print(f"\n  {'File':<20} {'FA2 RTFx':>10} {'SDPA RTFx':>10} {'Speedup':>10}")
    print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*10}")
    for name in AUDIO_FILES:
        fa_r = fa_single[name]["rtfx"]
        sd_r = sdpa_single[name]["rtfx"]
        speedup = fa_r / sd_r
        print(f"  {name:<20} {fa_r:>9.1f}x {sd_r:>9.1f}x {speedup:>9.2f}x")

    print(f"\n  {'Batch':<20} {'FA2 RTFx':>10} {'SDPA RTFx':>10} {'Speedup':>10}")
    print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*10}")
    for n in [1, 8, 32, 64, 128]:
        if n in fa_batch and n in sdpa_batch:
            fa_r = fa_batch[n]["rtfx"]
            sd_r = sdpa_batch[n]["rtfx"]
            speedup = fa_r / sd_r
            fa_v = fa_batch[n]["vram"]
            sd_v = sdpa_batch[n]["vram"]
            print(f"  batch={n:<14d} {fa_r:>9.1f}x {sd_r:>9.1f}x {speedup:>9.2f}x  (VRAM: {fa_v} vs {sd_v} MB)")

    print(f"\n  Max RT concurrent streams:")
    print(f"    flash_attention_2: {fa_rt}")
    print(f"    sdpa (default):    {sdpa_rt}")


if __name__ == "__main__":
    main()
