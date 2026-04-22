#!/usr/bin/env python3
"""
Multi-worker Whisper turbo benchmark.

Tests: can N WhisperModel instances on the same GPU actually run
concurrent inference and improve throughput?

Key question: GPU has a single compute pipeline. Multiple models
sharing it will time-slice, not truly parallel. But they CAN overlap
CPU↔GPU transfers and Whisper's encoder/decoder stages.
"""

import os
import time
import wave
import struct
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from faster_whisper import WhisperModel

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

AUDIO_DIR = "/home/ubuntu/dev/whisper-stt/scripts/audio"
AUDIO_FILES = {
    "simplest-short": f"{AUDIO_DIR}/simplest-short_16k.wav",
    "hard":           f"{AUDIO_DIR}/hard_16k.wav",
    "simple":         f"{AUDIO_DIR}/simple_16k.wav",
}


def load_wav(path: str) -> tuple[np.ndarray, float]:
    with wave.open(path, "rb") as wf:
        n = wf.getnframes()
        sr = wf.getframerate()
        raw = wf.readframes(n)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, n / sr


def gpu_mem():
    import subprocess
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    return int(r.stdout.strip())


def transcribe_one(model: WhisperModel, audio: np.ndarray, model_id: int) -> dict:
    """Run a single transcription, return timing + text."""
    t0 = time.perf_counter()
    segments, info = model.transcribe(
        audio,
        beam_size=1,
        language="en",
        vad_filter=False,
        word_timestamps=True,
        temperature=0.0,
        condition_on_previous_text=False,
    )
    text = " ".join(seg.text.strip() for seg in segments)
    elapsed = time.perf_counter() - t0
    return {"model_id": model_id, "elapsed": elapsed, "text": text}


def benchmark_single_model():
    """Baseline: 1 model, sequential transcriptions."""
    print("=" * 70)
    print("  BASELINE: 1 model, sequential")
    print("=" * 70)

    model = WhisperModel("turbo", device="cuda", compute_type="int8_float16")
    print(f"  VRAM: {gpu_mem()} MiB")

    total_audio = 0.0
    total_time = 0.0

    for name, path in AUDIO_FILES.items():
        audio, duration = load_wav(path)
        total_audio += duration
        r = transcribe_one(model, audio, 0)
        total_time += r["elapsed"]
        rtfx = duration / r["elapsed"]
        print(f"  {name}: {duration:.1f}s audio → {r['elapsed']*1000:.0f}ms = {rtfx:.1f}x RTFx")
        print(f"    {r['text'][:100]}...")

    print(f"\n  Total: {total_audio:.1f}s audio in {total_time*1000:.0f}ms = {total_audio/total_time:.1f}x RTFx")
    del model
    return total_audio, total_time


def benchmark_multi_model_concurrent(n_models: int, n_streams: int):
    """N models, N streams running truly concurrently via threads."""
    print(f"\n{'='*70}")
    print(f"  {n_models} MODELS, {n_streams} CONCURRENT STREAMS")
    print(f"{'='*70}")

    # Load models
    models = []
    for i in range(n_models):
        m = WhisperModel("turbo", device="cuda", compute_type="int8_float16")
        models.append(m)
    print(f"  VRAM: {gpu_mem()} MiB")

    # Load all audio files
    audios = {}
    for name, path in AUDIO_FILES.items():
        audio, duration = load_wav(path)
        audios[name] = (audio, duration)

    # Create work items: each stream transcribes all 3 files
    # Distribute streams round-robin across models
    work_items = []
    for stream_idx in range(n_streams):
        model_idx = stream_idx % n_models
        for name in AUDIO_FILES:
            work_items.append((stream_idx, model_idx, name))

    total_audio_per_stream = sum(d for _, d in audios.values())
    total_audio = total_audio_per_stream * n_streams

    # Run all concurrently
    results = []
    t_wall_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=n_streams) as pool:
        futures = {}
        for stream_idx, model_idx, name in work_items:
            audio, duration = audios[name]
            f = pool.submit(transcribe_one, models[model_idx], audio, model_idx)
            futures[f] = (stream_idx, name, duration)

        for f in as_completed(futures):
            stream_idx, name, duration = futures[f]
            r = f.result()
            r["stream_idx"] = stream_idx
            r["name"] = name
            r["duration"] = duration
            results.append(r)

    t_wall = time.perf_counter() - t_wall_start

    # Analyze
    per_stream_times = {}
    for r in results:
        sid = r["stream_idx"]
        if sid not in per_stream_times:
            per_stream_times[sid] = 0.0
        per_stream_times[sid] += r["elapsed"]

    avg_stream_time = np.mean(list(per_stream_times.values()))
    max_stream_time = max(per_stream_times.values())

    throughput_rtfx = total_audio / t_wall
    per_stream_rtfx = total_audio_per_stream / max_stream_time

    print(f"  Wall time: {t_wall:.2f}s")
    print(f"  Total audio processed: {total_audio:.1f}s ({n_streams} × {total_audio_per_stream:.1f}s)")
    print(f"  Throughput RTFx: {throughput_rtfx:.1f}x")
    print(f"  Per-stream RTFx (worst): {per_stream_rtfx:.1f}x")
    print(f"  Avg stream completion: {avg_stream_time:.2f}s")

    # Show per-model breakdown
    per_model_times = {}
    for r in results:
        mid = r["model_id"]
        if mid not in per_model_times:
            per_model_times[mid] = []
        per_model_times[mid].append(r["elapsed"])

    for mid in sorted(per_model_times):
        times = per_model_times[mid]
        total = sum(times)
        avg = np.mean(times)
        print(f"    Model {mid}: {len(times)} jobs, total={total:.2f}s, avg={avg*1000:.0f}ms per job")

    # Cleanup
    for m in models:
        del m

    return total_audio, t_wall, throughput_rtfx


def benchmark_multi_model_serialized_per_model(n_models: int):
    """
    N models, each handling its own stream sequentially.
    All models run in parallel threads (one thread per model).
    This is the realistic architecture: each worker handles one stream at a time.
    """
    print(f"\n{'='*70}")
    print(f"  {n_models} MODELS, SERIALIZED-PER-MODEL (1 stream per worker)")
    print(f"{'='*70}")

    models = []
    for i in range(n_models):
        m = WhisperModel("turbo", device="cuda", compute_type="int8_float16")
        models.append(m)
    print(f"  VRAM: {gpu_mem()} MiB")

    # Each model processes all files sequentially
    audios = {}
    for name, path in AUDIO_FILES.items():
        audio, duration = load_wav(path)
        audios[name] = (audio, duration)

    total_audio_per_worker = sum(d for _, d in audios.values())

    def worker_fn(model_idx):
        model = models[model_idx]
        worker_results = []
        for name in AUDIO_FILES:
            audio, duration = audios[name]
            r = transcribe_one(model, audio, model_idx)
            r["name"] = name
            r["duration"] = duration
            worker_results.append(r)
        return worker_results

    t_start = time.perf_counter()
    all_worker_results = []
    with ThreadPoolExecutor(max_workers=n_models) as pool:
        futures = [pool.submit(worker_fn, i) for i in range(n_models)]
        for f in futures:
            all_worker_results.append(f.result())
    t_wall = time.perf_counter() - t_start

    total_audio = total_audio_per_worker * n_models
    throughput_rtfx = total_audio / t_wall

    print(f"  Wall time: {t_wall:.2f}s")
    print(f"  Total audio: {total_audio:.1f}s ({n_models} workers × {total_audio_per_worker:.1f}s)")
    print(f"  Throughput RTFx: {throughput_rtfx:.1f}x")

    for i, wr in enumerate(all_worker_results):
        worker_time = sum(r["elapsed"] for r in wr)
        worker_rtfx = total_audio_per_worker / worker_time
        print(f"    Worker {i}: {worker_time:.2f}s ({worker_rtfx:.1f}x per-stream RTFx)")
        for r in wr:
            rtfx = r["duration"] / r["elapsed"]
            print(f"      {r['name']}: {r['elapsed']*1000:.0f}ms = {rtfx:.1f}x RTFx")

    for m in models:
        del m

    return total_audio, t_wall, throughput_rtfx


def main():
    print("=" * 70)
    print("  MULTI-WORKER WHISPER TURBO BENCHMARK")
    print(f"  GPU VRAM: {gpu_mem()} MiB available")
    print("=" * 70)

    # Baseline: 1 model
    base_audio, base_time = benchmark_single_model()
    base_rtfx = base_audio / base_time

    # Multi-model: serialized per model (realistic worker pool)
    summary = []
    for n in [1, 2, 3, 4, 5]:
        _, t_wall, throughput = benchmark_multi_model_serialized_per_model(n)
        summary.append((n, t_wall, throughput))

    # Summary
    print(f"\n{'='*70}")
    print(f"  SUMMARY — Worker Pool Architecture")
    print(f"{'='*70}")
    print(f"  Baseline (1 model, sequential): {base_rtfx:.1f}x RTFx")
    print(f"\n  {'Workers':>7} {'Wall(s)':>8} {'Throughput':>10} {'vs Base':>8}")
    for n, t_wall, throughput in summary:
        speedup = throughput / base_rtfx
        print(f"  {n:>7} {t_wall:>7.2f}s {throughput:>9.1f}x {speedup:>7.1f}x")


if __name__ == "__main__":
    main()
