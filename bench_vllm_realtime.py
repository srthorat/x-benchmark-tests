#!/usr/bin/env python3
"""Test Voxtral Realtime via vLLM /v1/realtime WebSocket streaming endpoint.

Based on model card example: streams audio chunks and receives partial transcripts in real-time.
"""

import asyncio
import json
import time
import wave
import struct
import base64
import sys

try:
    import websockets
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "websockets"])
    import websockets

AUDIO_DIR = "/home/ubuntu/dev/whisper-stt/scripts/audio"
BASE_URL = "ws://localhost:8000"
MODEL = "mistralai/Voxtral-Mini-4B-Realtime-2602"

def read_wav_pcm16(filepath):
    """Read WAV file and return raw PCM16 bytes at original sample rate."""
    with wave.open(filepath, 'rb') as wf:
        assert wf.getsampwidth() == 2, f"Expected 16-bit PCM, got {wf.getsampwidth()*8}-bit"
        assert wf.getnchannels() == 1, f"Expected mono, got {wf.getnchannels()} channels"
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
        duration = wf.getnframes() / sr
    return frames, sr, duration


async def stream_realtime(filepath, chunk_duration_ms=480):
    """Stream audio to /v1/realtime and collect transcription events."""
    pcm_data, sr, duration = read_wav_pcm16(filepath)

    chunk_samples = int(sr * chunk_duration_ms / 1000)
    chunk_bytes = chunk_samples * 2  # 16-bit = 2 bytes per sample

    url = f"{BASE_URL}/v1/realtime"
    print(f"  Connecting to {url}...")
    
    events = []
    first_text_time = None
    start_time = time.perf_counter()

    async with websockets.connect(url) as ws:
        # Send session configuration
        session_config = {
            "type": "session.update",
            "session": {
                "model": MODEL,
                "input_audio_format": "pcm16",
                "input_audio_sample_rate": sr,
                "turn_detection": None,  # We'll handle turn detection ourselves
                "transcription_delay_ms": 480,
                "temperature": 0.0,
            }
        }
        await ws.send(json.dumps(session_config))
        print(f"  Sent session config (sr={sr}, chunk={chunk_duration_ms}ms)")

        # Read session.created / session.updated responses
        async def receive_events():
            nonlocal first_text_time
            try:
                async for msg in ws:
                    event = json.loads(msg)
                    event_type = event.get("type", "unknown")
                    
                    if event_type == "transcription.text.delta":
                        text = event.get("delta", "")
                        if text and first_text_time is None:
                            first_text_time = time.perf_counter() - start_time
                        events.append(("delta", time.perf_counter() - start_time, text))
                    elif event_type == "transcription.text.done":
                        text = event.get("text", "")
                        events.append(("done", time.perf_counter() - start_time, text))
                    elif event_type == "error":
                        events.append(("error", time.perf_counter() - start_time, str(event)))
                        print(f"  ERROR: {event}")
                    elif event_type in ("session.created", "session.updated"):
                        events.append((event_type, time.perf_counter() - start_time, ""))
                        print(f"  Received: {event_type}")
                    else:
                        events.append((event_type, time.perf_counter() - start_time, str(event)[:100]))
            except websockets.exceptions.ConnectionClosed:
                pass

        recv_task = asyncio.create_task(receive_events())

        # Give server a moment to process session config
        await asyncio.sleep(0.1)

        # Stream audio chunks
        offset = 0
        chunks_sent = 0
        while offset < len(pcm_data):
            chunk = pcm_data[offset:offset + chunk_bytes]
            audio_b64 = base64.b64encode(chunk).decode("ascii")
            
            msg = {
                "type": "input_audio_buffer.append",
                "audio": audio_b64,
            }
            await ws.send(json.dumps(msg))
            chunks_sent += 1
            offset += chunk_bytes
            
            # Simulate real-time streaming pace
            await asyncio.sleep(chunk_duration_ms / 1000.0)

        # Signal end of audio
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        print(f"  Sent {chunks_sent} chunks ({duration:.1f}s audio)")

        # Wait for final transcription
        await asyncio.sleep(3.0)
        
        # Close connection
        await ws.close()
        recv_task.cancel()
        try:
            await recv_task
        except asyncio.CancelledError:
            pass

    total_time = time.perf_counter() - start_time

    return events, total_time, duration, first_text_time


async def main():
    files = [
        ("simplest-short_16k.wav", 12.1),
    ]

    print("=" * 70)
    print("vLLM /v1/realtime WebSocket Streaming Test")
    print("=" * 70)
    print()

    for fname, expected_dur in files:
        fpath = f"{AUDIO_DIR}/{fname}"
        print(f"--- {fname} ({expected_dur}s) ---")
        
        try:
            events, total_time, duration, first_text_time = await stream_realtime(fpath)
            
            print(f"  Total wall time: {total_time*1000:.0f}ms")
            print(f"  Audio duration:  {duration:.1f}s")
            if first_text_time:
                print(f"  First text at:   {first_text_time*1000:.0f}ms")
            
            # Show text deltas
            full_text = ""
            for etype, t, text in events:
                if etype == "delta":
                    full_text += text
                    print(f"  [{t*1000:7.0f}ms] delta: {repr(text)}")
                elif etype == "done":
                    print(f"  [{t*1000:7.0f}ms] DONE: {text[:80]}")
                elif etype == "error":
                    print(f"  [{t*1000:7.0f}ms] ERROR: {text[:200]}")
                elif etype not in ("session.created", "session.updated"):
                    print(f"  [{t*1000:7.0f}ms] {etype}: {text[:80]}")
            
            if full_text:
                print(f"\n  Full transcript: {full_text.strip()}")
            print()
            
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}")
            print()


if __name__ == "__main__":
    asyncio.run(main())
