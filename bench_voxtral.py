#!/usr/bin/env python3
"""Benchmark Voxtral Mini 4B Realtime on L4 GPU via vLLM."""

import time
import json
import asyncio
import base64
import wave
import struct
import subprocess
import sys

import requests

VLLM_BASE = "http://localhost:8000"
MODEL = "mistralai/Voxtral-Mini-4B-Realtime-2602"

AUDIO_DIR = "/home/ubuntu/dev/whisper-stt/scripts/audio"
AUDIO_FILES = {
    "simplest-short_16k.wav": "Short simple English",
    "simple_16k.wav": "Simple English",
    "hard_16k.wav": "Hard names English",
    "hindi_16k.wav": "Hindi speech",
    "response_call_60s.wav": "60s stereo call",
}

# ---------- helpers ----------

def get_audio_duration(path):
    with wave.open(path, 'rb') as w:
        return w.getnframes() / w.getframerate()

def read_audio_bytes(path):
    with open(path, 'rb') as f:
        return f.read()

def get_vram():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    )
    return int(r.stdout.strip())

# ---------- 1. Batch transcription via /v1/audio/transcriptions ----------

def bench_batch_transcription(wav_path, label, runs=3):
    """Benchmark using OpenAI-compatible audio transcription endpoint."""
    duration = get_audio_duration(wav_path)
    
    times = []
    transcript = ""
    for i in range(runs):
        t0 = time.perf_counter()
        with open(wav_path, 'rb') as f:
            resp = requests.post(
                f"{VLLM_BASE}/v1/audio/transcriptions",
                files={"file": (wav_path.split("/")[-1], f, "audio/wav")},
                data={"model": MODEL, "language": "en", "temperature": 0.0},
                timeout=120,
            )
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        if resp.status_code == 200:
            rj = resp.json()
            transcript = rj.get("text", str(rj))
        else:
            transcript = f"ERROR {resp.status_code}: {resp.text[:200]}"
            break

    avg = sum(times) / len(times)
    rtfx = duration / avg if avg > 0 else 0
    print(f"\n  [{label}] {wav_path.split('/')[-1]}")
    print(f"  Duration: {duration:.1f}s | Avg latency: {avg*1000:.0f}ms | RTFx: {rtfx:.1f}")
    print(f"  Transcript: {transcript[:200]}")
    return {"file": label, "duration": duration, "latency_ms": avg*1000, "rtfx": rtfx, "text": transcript}

# ---------- 2. Realtime WebSocket streaming ----------

async def bench_realtime_stream(wav_path, label, delay_ms=480):
    """Benchmark using /v1/realtime WebSocket endpoint."""
    try:
        import websockets
    except ImportError:
        print("  Installing websockets...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "websockets", "-q"])
        import websockets

    duration = get_audio_duration(wav_path)

    # Read raw PCM from wav
    with wave.open(wav_path, 'rb') as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        frames = w.readframes(w.getnframes())

    # If stereo, take left channel
    if nch == 2:
        samples = struct.unpack(f"<{len(frames)//2}h", frames)
        mono = samples[0::2]
        frames = struct.pack(f"<{len(mono)}h", *mono)
        nch = 1

    # Chunk into 480ms segments (matching default delay)
    chunk_samples = int(sr * 0.48)  # 480ms
    chunk_bytes = chunk_samples * sw * nch
    chunks = []
    for i in range(0, len(frames), chunk_bytes):
        chunks.append(frames[i:i+chunk_bytes])

    uri = f"ws://localhost:8000/v1/realtime"
    transcripts = []
    first_token_time = None
    t0 = time.perf_counter()

    try:
        async with websockets.connect(uri, max_size=10*1024*1024) as ws:
            # Send config
            config = {
                "type": "session.update",
                "session": {
                    "input_audio_format": "pcm16",
                    "sample_rate": sr,
                    "model": MODEL,
                    "temperature": 0.0,
                }
            }
            await ws.send(json.dumps(config))

            # Send audio chunks with real-time pacing
            async def send_audio():
                for chunk in chunks:
                    b64 = base64.b64encode(chunk).decode()
                    msg = {
                        "type": "input_audio_buffer.append",
                        "audio": b64,
                    }
                    await ws.send(json.dumps(msg))
                    await asyncio.sleep(0.02)  # fast send for benchmark
                # Signal end
                await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
                await asyncio.sleep(0.5)
                await ws.send(json.dumps({"type": "response.create"}))

            async def receive_transcripts():
                nonlocal first_token_time
                try:
                    while True:
                        msg = await asyncio.wait_for(ws.recv(), timeout=30)
                        data = json.loads(msg)
                        etype = data.get("type", "")
                        if "transcript" in str(data).lower() or "text" in data or "delta" in str(etype).lower():
                            if first_token_time is None:
                                first_token_time = time.perf_counter()
                            text = data.get("text", data.get("delta", ""))
                            if text:
                                transcripts.append(text)
                        if etype in ("response.done", "response.audio_transcript.done", "done"):
                            break
                except asyncio.TimeoutError:
                    pass
                except websockets.exceptions.ConnectionClosed:
                    pass

            await asyncio.gather(send_audio(), receive_transcripts())

    except Exception as e:
        print(f"  WebSocket error: {e}")
        return None

    total_time = time.perf_counter() - t0
    ttft = (first_token_time - t0) if first_token_time else None
    full_text = " ".join(transcripts)

    print(f"\n  [{label}] Realtime stream")
    print(f"  Duration: {duration:.1f}s | Total time: {total_time:.1f}s | TTFT: {ttft*1000:.0f}ms" if ttft else f"  Duration: {duration:.1f}s | Total time: {total_time:.1f}s | TTFT: N/A")
    print(f"  Transcript: {full_text[:200]}")
    return {"duration": duration, "total_time": total_time, "ttft_ms": ttft*1000 if ttft else None, "text": full_text}

# ---------- 3. Concurrent batch requests ----------

def bench_concurrent_batch(wav_path, concurrency_levels=[1,2,3,5,8]):
    """Test concurrent batch transcription requests."""
    import concurrent.futures
    duration = get_audio_duration(wav_path)

    def single_request():
        t0 = time.perf_counter()
        with open(wav_path, 'rb') as f:
            resp = requests.post(
                f"{VLLM_BASE}/v1/audio/transcriptions",
                files={"file": (wav_path.split("/")[-1], f, "audio/wav")},
                data={"model": MODEL, "language": "en", "temperature": 0.0},
                timeout=120,
            )
        elapsed = time.perf_counter() - t0
        ok = resp.status_code == 200
        text = resp.json().get("text", "")[:80] if ok else f"ERR:{resp.status_code}"
        return elapsed, ok, text

    print(f"\n{'='*60}")
    print(f"Concurrent batch transcription: {wav_path.split('/')[-1]} ({duration:.1f}s)")
    print(f"{'='*60}")

    results = []
    for n in concurrency_levels:
        vram_before = get_vram()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            t0 = time.perf_counter()
            futures = [pool.submit(single_request) for _ in range(n)]
            done = [f.result() for f in concurrent.futures.as_completed(futures)]
            wall_time = time.perf_counter() - t0

        vram_after = get_vram()
        latencies = [d[0] for d in done]
        success = sum(1 for d in done if d[1])
        avg_lat = sum(latencies) / len(latencies)
        throughput = n * duration / wall_time  # audio seconds processed per wall second

        print(f"\n  Concurrent={n}: wall={wall_time:.1f}s avg_lat={avg_lat*1000:.0f}ms "
              f"throughput={throughput:.1f}x ok={success}/{n} VRAM={vram_after}MB")
        results.append({
            "concurrency": n, "wall_time": wall_time, "avg_latency_ms": avg_lat*1000,
            "throughput_rtfx": throughput, "success": success, "vram_mb": vram_after
        })

    return results


# ---------- main ----------

def main():
    print("="*60)
    print("Voxtral Mini 4B Realtime Benchmark on NVIDIA L4")
    print("="*60)

    # Check server
    try:
        r = requests.get(f"{VLLM_BASE}/health", timeout=5)
        print(f"Server health: {r.status_code}")
    except:
        print("ERROR: Server not responding!")
        return

    vram_idle = get_vram()
    print(f"VRAM (idle): {vram_idle} MB")

    # --- Part 1: Batch transcription quality + latency ---
    print(f"\n{'='*60}")
    print("Part 1: Batch Transcription (quality + latency)")
    print(f"{'='*60}")

    batch_results = []
    for fname, label in AUDIO_FILES.items():
        path = f"{AUDIO_DIR}/{fname}"
        try:
            r = bench_batch_transcription(path, label, runs=2)
            batch_results.append(r)
        except Exception as e:
            print(f"  ERROR on {fname}: {e}")

    # --- Part 2: Realtime WebSocket streaming ---
    print(f"\n{'='*60}")
    print("Part 2: Realtime WebSocket Streaming")
    print(f"{'='*60}")

    # Test with short file first
    short_file = f"{AUDIO_DIR}/simplest-short_16k.wav"
    try:
        rt_result = asyncio.run(bench_realtime_stream(short_file, "Short English"))
    except Exception as e:
        print(f"  Realtime error: {e}")
        rt_result = None

    # --- Part 3: Concurrent batch throughput ---
    print(f"\n{'='*60}")
    print("Part 3: Concurrent Batch Throughput")
    print(f"{'='*60}")

    # Use the simple_16k.wav (~5s) for concurrency testing
    simple_file = f"{AUDIO_DIR}/simple_16k.wav"
    try:
        conc_results = bench_concurrent_batch(simple_file, [1, 2, 3, 5, 8])
    except Exception as e:
        print(f"  Concurrency error: {e}")
        conc_results = []

    # --- Summary ---
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"VRAM idle: {vram_idle} MB / 23034 MB")
    if batch_results:
        print(f"\nBatch latency:")
        for r in batch_results:
            print(f"  {r['file']:25s} {r['duration']:5.1f}s -> {r['latency_ms']:6.0f}ms  RTFx={r['rtfx']:.1f}")
    if conc_results:
        print(f"\nConcurrency scaling:")
        for r in conc_results:
            print(f"  N={r['concurrency']:2d}: wall={r['wall_time']:.1f}s  throughput={r['throughput_rtfx']:.1f}x  VRAM={r['vram_mb']}MB")


if __name__ == "__main__":
    main()
