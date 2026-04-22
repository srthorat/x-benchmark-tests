#!/usr/bin/env python3
"""Benchmark Voxtral Realtime via vLLM - latency + concurrency."""

import time
import json
import base64
import subprocess
import concurrent.futures
import requests
import wave
import struct

VLLM_BASE = "http://localhost:8000"
MODEL = "mistralai/Voxtral-Mini-4B-Realtime-2602"
AUDIO_DIR = "/home/ubuntu/dev/whisper-stt/scripts/audio"

def get_vram():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True)
    return int(r.stdout.strip())

def get_duration(path):
    with wave.open(path, 'rb') as w:
        return w.getnframes() / w.getframerate()

def audio_to_data_uri(path):
    """Convert wav file to base64 data URI for chat completions."""
    with open(path, 'rb') as f:
        data = f.read()
    b64 = base64.b64encode(data).decode('utf-8')
    return f"data:audio/wav;base64,{b64}"

def transcribe_via_chat(path, language="en"):
    """Use /v1/chat/completions with audio input for transcription."""
    data_uri = audio_to_data_uri(path)
    
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "audio_url",
                        "audio_url": {"url": data_uri}
                    }
                ]
            }
        ],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    
    t0 = time.perf_counter()
    resp = requests.post(
        f"{VLLM_BASE}/v1/chat/completions",
        json=payload,
        timeout=120,
    )
    elapsed = time.perf_counter() - t0
    
    if resp.status_code == 200:
        rj = resp.json()
        text = rj["choices"][0]["message"]["content"]
        usage = rj.get("usage", {})
        return elapsed, text, usage
    else:
        return elapsed, f"ERROR {resp.status_code}: {resp.text[:200]}", {}

def transcribe_via_audio_endpoint(path):
    """Use /v1/audio/transcriptions endpoint."""
    t0 = time.perf_counter()
    with open(path, 'rb') as f:
        resp = requests.post(
            f"{VLLM_BASE}/v1/audio/transcriptions",
            files={"file": (path.split("/")[-1], f, "audio/wav")},
            data={"model": MODEL, "temperature": "0.0"},
            timeout=120,
        )
    elapsed = time.perf_counter() - t0
    
    if resp.status_code == 200:
        rj = resp.json()
        text = rj.get("text", str(rj))
        return elapsed, text
    else:
        return elapsed, f"ERROR {resp.status_code}: {resp.text[:200]}"


# ===== Main =====

print("="*60)
print("Voxtral Mini 4B Realtime - vLLM Benchmark on L4")
print("="*60)

# Health check
try:
    r = requests.get(f"{VLLM_BASE}/health", timeout=5)
    print(f"Server: OK (status={r.status_code})")
except:
    print("Server not responding!")
    exit(1)

vram = get_vram()
print(f"VRAM: {vram} MB")

# ===== Part 1: Single-stream latency via chat completions =====
print(f"\n{'='*60}")
print("Part 1: Single-stream latency + quality (chat completions)")
print(f"{'='*60}")

files = [
    ("simplest-short_16k.wav", "Short simple English"),
    ("simple_16k.wav",         "Simple English"),
    ("hard_16k.wav",           "Hard names English"),
    ("hindi_16k.wav",          "Hindi speech"),
]

results = []
for fname, label in files:
    path = f"{AUDIO_DIR}/{fname}"
    dur = get_duration(path)
    
    # Warmup
    transcribe_via_chat(path)
    
    # Timed runs
    times = []
    text = ""
    for _ in range(3):
        elapsed, text, usage = transcribe_via_chat(path)
        times.append(elapsed)
    
    avg = sum(times) / len(times)
    rtfx = dur / avg if avg > 0 else 0
    
    print(f"\n  [{label}] {fname}")
    print(f"  Duration: {dur:.1f}s | Latency: {avg*1000:.0f}ms | RTFx: {rtfx:.1f}")
    print(f"  Tokens: {usage}")
    print(f"  Transcript: {text[:250]}")
    results.append({"label": label, "duration": dur, "latency_ms": avg*1000, "rtfx": rtfx, "text": text})

# ===== Part 2: Concurrent requests =====
print(f"\n{'='*60}")
print("Part 2: Concurrent batch throughput")
print(f"{'='*60}")

# Use shortest file for concurrency test
test_file = f"{AUDIO_DIR}/simplest-short_16k.wav"
test_dur = get_duration(test_file)
print(f"Test file: simplest-short_16k.wav ({test_dur:.1f}s)")

def single_request():
    t0 = time.perf_counter()
    elapsed, text, usage = transcribe_via_chat(test_file)
    return elapsed, True if "ERROR" not in text else False, text[:50]

for n in [1, 2, 3, 5, 8, 10]:
    vram_before = get_vram()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        wall_t0 = time.perf_counter()
        futures = [pool.submit(single_request) for _ in range(n)]
        done = [f.result() for f in concurrent.futures.as_completed(futures)]
        wall_time = time.perf_counter() - wall_t0
    
    vram_after = get_vram()
    latencies = [d[0] for d in done]
    success = sum(1 for d in done if d[1])
    avg_lat = sum(latencies) / len(latencies)
    throughput = (n * test_dur) / wall_time
    
    print(f"  N={n:2d}: wall={wall_time:.1f}s avg_lat={avg_lat*1000:.0f}ms "
          f"throughput={throughput:.1f}x ok={success}/{n} VRAM={vram_after}MB")
    
    if success < n:
        print(f"    WARNING: {n-success} requests failed")
        # Print first failure
        for d in done:
            if not d[1]:
                print(f"    Error: {d[2]}")
                break
    
    time.sleep(2)  # Cool down

# ===== Part 3: Audio transcriptions endpoint =====
print(f"\n{'='*60}")
print("Part 3: /v1/audio/transcriptions endpoint test")
print(f"{'='*60}")

test_path = f"{AUDIO_DIR}/simplest-short_16k.wav"
elapsed, text = transcribe_via_audio_endpoint(test_path)
print(f"  Latency: {elapsed*1000:.0f}ms")
print(f"  Result: {text[:250]}")

# ===== Summary =====
print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
print(f"Model: {MODEL}")
print(f"VRAM: {vram} MB / 23034 MB")
print(f"\nSingle-stream via /v1/chat/completions:")
for r in results:
    print(f"  {r['label']:25s} {r['duration']:5.1f}s -> {r['latency_ms']:7.0f}ms  RTFx={r['rtfx']:5.1f}")
