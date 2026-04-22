#!/usr/bin/env python3
"""Benchmark Voxtral Realtime 4B via vLLM /v1/audio/transcriptions endpoint."""

import time
import requests
import sys

AUDIO_DIR = "/home/ubuntu/dev/whisper-stt/scripts/audio"
FILES = [
    ("simplest-short_16k.wav", 12.1),
    ("simple_16k.wav", 29.6),
    ("hard_16k.wav", 32.2),
    ("hindi_16k.wav", 16.1),
]

BASE_URL = "http://localhost:8000"
MODEL = "mistralai/Voxtral-Mini-4B-Realtime-2602"

def transcribe(filepath):
    with open(filepath, "rb") as f:
        start = time.perf_counter()
        resp = requests.post(
            f"{BASE_URL}/v1/audio/transcriptions",
            files={"file": f},
            data={"model": MODEL, "temperature": "0.0"},
        )
        elapsed = time.perf_counter() - start
    resp.raise_for_status()
    return resp.json(), elapsed

def main():
    print("=" * 70)
    print("vLLM Nightly - Voxtral Realtime 4B Benchmark")
    print("Endpoint: /v1/audio/transcriptions")
    print("=" * 70)
    print()

    for fname, duration in FILES:
        fpath = f"{AUDIO_DIR}/{fname}"
        print(f"--- {fname} ({duration}s) ---")
        result, elapsed = transcribe(fpath)
        text = result.get("text", "")
        rtfx = duration / elapsed
        print(f"  Time:  {elapsed*1000:.0f}ms")
        print(f"  RTFx:  {rtfx:.2f}x")
        print(f"  Text:  {text.strip()}")
        print()

    # Run 3x on simplest-short for warmup-excluded average
    print("=" * 70)
    print("Repeated runs on simplest-short_16k.wav (3 runs)")
    print("=" * 70)
    fpath = f"{AUDIO_DIR}/simplest-short_16k.wav"
    times = []
    for i in range(3):
        _, elapsed = transcribe(fpath)
        times.append(elapsed)
        print(f"  Run {i+1}: {elapsed*1000:.0f}ms  RTFx={12.1/elapsed:.2f}x")
    avg = sum(times) / len(times)
    print(f"  Avg:   {avg*1000:.0f}ms  RTFx={12.1/avg:.2f}x")

if __name__ == "__main__":
    main()
