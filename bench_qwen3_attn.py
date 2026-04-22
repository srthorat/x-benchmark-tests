#!/usr/bin/env python3
"""Qwen3-ASR-0.6B: SDPA (with Flash kernels) vs Eager attention comparison.

PyTorch 2.10 includes Flash Attention via SDPA by default.
This benchmark compares attn_implementation="sdpa" vs "eager".
"""

import os, time, subprocess, gc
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

def smi():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return int(r.stdout.strip())

def get_durations():
    d = {}
    for name, path in AUDIO_FILES.items():
        samples, sr = sf.read(path)
        if samples.ndim > 1: samples = samples[:, 0]
        d[name] = len(samples) / sr
    return d

def run_bench(model, durations, label):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")

    short = AUDIO_FILES["simplest-short"]
    short_dur = durations["simplest-short"]

    # --- Single file ---
    print(f"\n  Single-file:")
    single_results = {}
    for name, path in AUDIO_FILES.items():
        model.transcribe(audio=path, language=None)  # warmup
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            res = model.transcribe(audio=path, language=None)
            times.append(time.perf_counter() - t0)
        avg = np.mean(times)
        rtfx = durations[name] / avg
        single_results[name] = rtfx
        print(f"    {name:20s}: {avg:.3f}s | RTFx={rtfx:.1f}x")

    # --- Batch ---
    print(f"\n  Batch throughput:")
    model.transcribe(audio=[short]*4, language=None)  # warmup
    batch_results = {}
    for n in [1, 8, 32, 64, 128]:
        t0 = time.perf_counter()
        model.transcribe(audio=[short]*n, language=None)
        elapsed = time.perf_counter() - t0
        rtfx = (short_dur * n) / elapsed
        v = smi()
        batch_results[n] = {"rtfx": rtfx, "vram": v}
        print(f"    batch={n:4d}: {elapsed:.3f}s, RTFx={rtfx:.1f}x, VRAM={v}MB")

    # --- Concurrent RT capacity ---
    print(f"\n  Max concurrent RT (uniform {short_dur:.1f}s):")
    max_rt = 0
    for n in [20, 40, 60, 80, 99]:
        t0 = time.perf_counter()
        model.transcribe(audio=[short]*n, language=None)
        elapsed = time.perf_counter() - t0
        ok = elapsed < short_dur
        if ok: max_rt = n
        print(f"    N={n:3d}: {elapsed:.3f}s {'OK' if ok else 'EXCEEDED'}")
    print(f"    Max RT: >= {max_rt}")

    return single_results, batch_results, max_rt

def main():
    from qwen_asr import Qwen3ASRModel
    durations = get_durations()

    print(f"PyTorch {torch.__version__} | GPU: {torch.cuda.get_device_name()}")
    print(f"Flash SDP enabled: {torch.backends.cuda.flash_sdp_enabled()}")

    configs = [
        ("sdpa (default — includes Flash kernels)", "sdpa"),
        ("eager (no Flash, standard matmul attention)", "eager"),
    ]

    all_results = {}
    for label, attn_impl in configs:
        torch.cuda.empty_cache(); gc.collect(); time.sleep(2)
        mem_before = smi()

        t0 = time.perf_counter()
        model = Qwen3ASRModel.from_pretrained(
            "Qwen/Qwen3-ASR-0.6B",
            dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation=attn_impl,
            max_new_tokens=512,
        )
        load_time = time.perf_counter() - t0
        mem_after = smi()
        print(f"\n  Loaded [{attn_impl}] in {load_time:.1f}s, VRAM={mem_after - mem_before}MB")

        single, batch, max_rt = run_bench(model, durations, label)
        all_results[attn_impl] = {"single": single, "batch": batch, "max_rt": max_rt}

        del model; torch.cuda.empty_cache(); gc.collect()

    # --- COMPARISON ---
    print("\n" + "="*60)
    print("  COMPARISON: sdpa vs eager")
    print("="*60)

    print(f"\n  {'File':<20} {'SDPA RTFx':>10} {'Eager RTFx':>10} {'Speedup':>10}")
    print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*10}")
    for name in AUDIO_FILES:
        s = all_results["sdpa"]["single"][name]
        e = all_results["eager"]["single"][name]
        print(f"  {name:<20} {s:>9.1f}x {e:>9.1f}x {s/e:>9.2f}x")

    print(f"\n  {'Batch':<20} {'SDPA RTFx':>10} {'Eager RTFx':>10} {'Speedup':>10} {'VRAM diff':>12}")
    print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*10} {'-'*12}")
    for n in [1, 8, 32, 64, 128]:
        s = all_results["sdpa"]["batch"][n]
        e = all_results["eager"]["batch"][n]
        print(f"  batch={n:<14d} {s['rtfx']:>9.1f}x {e['rtfx']:>9.1f}x {s['rtfx']/e['rtfx']:>9.2f}x  {s['vram']-e['vram']:>+8d}MB")

    print(f"\n  Max concurrent RT streams:")
    print(f"    sdpa:  >= {all_results['sdpa']['max_rt']}")
    print(f"    eager: >= {all_results['eager']['max_rt']}")

if __name__ == "__main__":
    main()
