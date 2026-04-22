#!/usr/bin/env python3
"""Benchmark vLLM concurrent transcription via /v1/audio/transcriptions.

Tests 1, 2, 3 concurrent streams to measure throughput scaling.
"""

import time
import requests
import concurrent.futures
import sys

AUDIO_DIR = "/home/ubuntu/dev/whisper-stt/scripts/audio"
BASE_URL = "http://localhost:8000"
MODEL = "mistralai/Voxtral-Mini-4B-Realtime-2602"
FILE = f"{AUDIO_DIR}/simplest-short_16k.wav"
DURATION = 12.1  # seconds


def transcribe_one(idx):
    """Transcribe a single file and return (idx, elapsed_ms, text)."""
    with open(FILE, "rb") as f:
        start = time.perf_counter()
        resp = requests.post(
            f"{BASE_URL}/v1/audio/transcriptions",
            files={"file": f},
            data={"model": MODEL, "temperature": "0.0"},
        )
        elapsed = time.perf_counter() - start
    resp.raise_for_status()
    text = resp.json().get("text", "")
    return idx, elapsed, text


def benchmark_concurrent(n_streams):
    """Run n_streams concurrent transcriptions."""
    wall_start = time.perf_counter()
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_streams) as pool:
        futures = [pool.submit(transcribe_one, i) for i in range(n_streams)]
        results = [f.result() for f in futures]
    
    wall_time = time.perf_counter() - wall_start
    
    individual_times = [r[1] for r in results]
    total_audio = DURATION * n_streams
    throughput_rtfx = total_audio / wall_time
    
    return results, wall_time, individual_times, throughput_rtfx


def main():
    print("=" * 70)
    print("vLLM Concurrency Benchmark")
    print(f"File: simplest-short_16k.wav ({DURATION}s)")
    print("=" * 70)
    print()

    # Warmup
    print("Warmup...")
    transcribe_one(0)
    print()

    for n in [1, 2, 3]:
        print(f"--- {n} concurrent stream(s) ---")
        results, wall_time, times, throughput = benchmark_concurrent(n)
        
        avg_time = sum(times) / len(times)
        max_time = max(times)
        
        for idx, elapsed, text in sorted(results):
            print(f"  Stream {idx}: {elapsed*1000:.0f}ms  RTFx={DURATION/elapsed:.2f}x")
        
        print(f"  Wall time:       {wall_time*1000:.0f}ms")
        print(f"  Avg individual:  {avg_time*1000:.0f}ms")
        print(f"  Total audio:     {DURATION*n:.1f}s in {wall_time:.1f}s")
        print(f"  Throughput RTFx: {throughput:.2f}x")
        print()


if __name__ == "__main__":
    main()
