#!/usr/bin/env python3
"""Benchmark SenseVoice Small concurrent streaming capacity.

Tests how many simultaneous streams the L4 GPU can handle,
simulating real-time audio feeds at 100ms chunk intervals.
"""

import sys
import os
import time
import threading
import queue

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, "/home/ubuntu/dev/streaming-sensevoice")

AUDIO_FILE = "/home/ubuntu/dev/whisper-stt/scripts/audio/simplest-short_16k.wav"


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


def run_stream(model_factory, stream_id, audio_samples, sr, results_q):
    """Run one streaming transcription, simulating real-time feed."""
    try:
        model = model_factory()

        step = int(0.1 * sr)  # 100ms chunks
        samples_int = (audio_samples * 32768).tolist()
        audio_duration = len(audio_samples) / sr

        first_text_time = None
        final_text = ""
        n_results = 0

        start = time.perf_counter()
        for i in range(0, len(samples_int), step):
            is_last = i + step >= len(samples_int)
            chunk = samples_int[i: i + step]
            for res in model.streaming_inference(chunk, is_last):
                n_results += 1
                if res["text"].strip() and first_text_time is None:
                    first_text_time = time.perf_counter() - start
                final_text = res["text"]
        elapsed = time.perf_counter() - start
        rtfx = audio_duration / elapsed

        results_q.put({
            "stream_id": stream_id,
            "success": True,
            "elapsed": elapsed,
            "rtfx": rtfx,
            "ttft": first_text_time,
            "final_text": final_text,
            "n_results": n_results,
            "realtime": rtfx >= 1.0,
        })
    except Exception as e:
        results_q.put({
            "stream_id": stream_id,
            "success": False,
            "error": str(e),
        })


def test_concurrent(n_streams, audio_samples, sr, device):
    """Test n concurrent streams, each with its own model instance."""
    from streaming_sensevoice import StreamingSenseVoice

    # Each stream gets its own StreamingSenseVoice instance
    # but they share the underlying SenseVoiceSmall model (cached via sensevoice_models dict)
    def model_factory():
        return StreamingSenseVoice(
            language="auto",
            beam_size=1,
            device=device,
        )

    results_q = queue.Queue()
    threads = []

    wall_start = time.perf_counter()
    for i in range(n_streams):
        t = threading.Thread(target=run_stream, args=(model_factory, i, audio_samples, sr, results_q))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()
    wall_time = time.perf_counter() - wall_start

    results = []
    while not results_q.empty():
        results.append(results_q.get())

    successes = [r for r in results if r.get("success")]
    errors = [r for r in results if not r.get("success")]

    if successes:
        rtfxs = [r["rtfx"] for r in successes]
        ttfts = [r["ttft"] for r in successes if r["ttft"] is not None]
        realtime_count = sum(1 for r in successes if r["realtime"])

        print(f"\n  {n_streams:3d} streams: "
              f"success={len(successes)}/{n_streams}, "
              f"errors={len(errors)}, "
              f"RTFx min/med/max={min(rtfxs):.1f}/{np.median(rtfxs):.1f}/{max(rtfxs):.1f}, "
              f"TTFT med={np.median(ttfts)*1000:.0f}ms, "
              f"wall={wall_time:.1f}s, "
              f"realtime={realtime_count}/{n_streams}, "
              f"VRAM={nvidia_smi_used_mb()}MB")

        # Throughput: total audio processed / wall time
        total_audio = sum(r["elapsed"] * r["rtfx"] for r in successes)
        throughput_rtfx = total_audio / wall_time
        print(f"           throughput={throughput_rtfx:.1f}x RTFx aggregate")
    else:
        print(f"\n  {n_streams:3d} streams: ALL FAILED")
        for e in errors:
            print(f"    Error: {e['error']}")

    return results


def main():
    from streaming_sensevoice import StreamingSenseVoice

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"GPU: {torch.cuda.get_device_name()}" if device == "cuda" else "")

    # Load audio
    samples, sr = sf.read(AUDIO_FILE)
    if samples.ndim > 1:
        samples = samples[:, 0]
    audio_duration = len(samples) / sr
    print(f"Audio: {audio_duration:.1f}s")

    # Pre-load model (shared across instances)
    print("\nLoading model (shared)...")
    warmup = StreamingSenseVoice(language="auto", beam_size=1, device=device)
    samples_int = (samples * 32768).tolist()
    step = int(0.1 * sr)
    warmup.reset()
    for i in range(0, len(samples_int), step):
        is_last = i + step >= len(samples_int)
        for res in warmup.streaming_inference(samples_int[i:i+step], is_last):
            pass
    print(f"Model loaded. VRAM: {nvidia_smi_used_mb()} MB")

    # Test concurrent streams
    print("\n" + "="*70)
    print("  CONCURRENT STREAMING TEST")
    print("="*70)

    for n in [1, 2, 3, 5, 8, 10, 15, 20]:
        test_concurrent(n, samples, sr, device)

    print("\n" + "="*70)
    print("  SEQUENTIAL BATCH THROUGHPUT TEST")
    print("="*70)

    # Also test: how fast can we process N files sequentially (no concurrency)?
    model = StreamingSenseVoice(language="auto", beam_size=1, device=device)
    n_sequential = 10
    start = time.perf_counter()
    for _ in range(n_sequential):
        model.reset()
        for i in range(0, len(samples_int), step):
            is_last = i + step >= len(samples_int)
            for res in model.streaming_inference(samples_int[i:i+step], is_last):
                pass
    elapsed = time.perf_counter() - start
    total_audio = audio_duration * n_sequential
    print(f"\n  {n_sequential} sequential runs: {elapsed:.2f}s total, "
          f"{total_audio/elapsed:.1f}x RTFx throughput")


if __name__ == "__main__":
    main()
