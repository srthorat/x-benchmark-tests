#!/usr/bin/env python3
"""Benchmark Voxtral Realtime via vLLM /v1/realtime WebSocket — fast send mode.

Sends all audio chunks as fast as possible (not real-time paced) to measure
actual processing throughput and first-token latency.
"""

import asyncio
import json
import time
import wave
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
    with wave.open(filepath, 'rb') as wf:
        assert wf.getsampwidth() == 2
        assert wf.getnchannels() == 1
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
        duration = wf.getnframes() / sr
    return frames, sr, duration


async def stream_realtime(filepath, chunk_duration_ms=480, realtime_pace=False):
    pcm_data, sr, duration = read_wav_pcm16(filepath)
    chunk_samples = int(sr * chunk_duration_ms / 1000)
    chunk_bytes = chunk_samples * 2

    url = f"{BASE_URL}/v1/realtime"
    
    events = []
    first_text_time = None
    full_text = ""
    start_time = time.perf_counter()

    async with websockets.connect(url, max_size=100 * 1024 * 1024) as ws:
        # Wait for session.created
        msg = json.loads(await ws.recv())
        assert msg["type"] == "session.created", f"Expected session.created, got {msg['type']}"

        # Send session update (model is auto-detected by server)
        session_config = {
            "type": "session.update",
            "session": {
                "input_audio_format": "pcm16",
                "input_audio_sample_rate": sr,
                "turn_detection": None,
                "transcription_delay_ms": 480,
                "temperature": 0.0,
            }
        }
        await ws.send(json.dumps(session_config))
        
        # Wait for session.updated
        msg = json.loads(await ws.recv())
        # May get an error about model; continue anyway

        # Receiver task  
        done_event = asyncio.Event()
        
        async def receive_events():
            nonlocal first_text_time, full_text
            try:
                async for raw in ws:
                    event = json.loads(raw)
                    etype = event.get("type", "unknown")
                    t = time.perf_counter() - start_time
                    
                    if etype == "transcription.text.delta":
                        delta = event.get("delta", "")
                        if delta and first_text_time is None:
                            first_text_time = t
                        full_text += delta
                        events.append(("delta", t, delta))
                    elif etype == "transcription.text.done":
                        events.append(("done", t, event.get("text", "")))
                        done_event.set()
                    elif etype == "error":
                        events.append(("error", t, event.get("error", "")))
                    elif etype == "transcription.delta":
                        # Alternative event name
                        delta = event.get("delta", "")
                        if delta and first_text_time is None:
                            first_text_time = t
                        full_text += delta
                        events.append(("delta", t, delta))
                    else:
                        events.append((etype, t, ""))
            except websockets.exceptions.ConnectionClosed:
                pass
            except Exception as e:
                events.append(("recv_error", time.perf_counter() - start_time, str(e)))

        recv_task = asyncio.create_task(receive_events())
        await asyncio.sleep(0.05)

        # Stream audio chunks
        send_start = time.perf_counter()
        offset = 0
        chunks_sent = 0
        while offset < len(pcm_data):
            chunk = pcm_data[offset:offset + chunk_bytes]
            audio_b64 = base64.b64encode(chunk).decode("ascii")
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                "audio": audio_b64,
            }))
            chunks_sent += 1
            offset += chunk_bytes
            if realtime_pace:
                await asyncio.sleep(chunk_duration_ms / 1000.0)
            else:
                # Tiny yield to let receiver process
                if chunks_sent % 10 == 0:
                    await asyncio.sleep(0.001)

        send_time = time.perf_counter() - send_start

        # Commit audio
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

        # Wait for completion or timeout
        try:
            await asyncio.wait_for(done_event.wait(), timeout=30.0)
        except asyncio.TimeoutError:
            pass

        # Extra time for remaining deltas
        await asyncio.sleep(1.0)
        
        await ws.close()
        recv_task.cancel()
        try:
            await recv_task
        except asyncio.CancelledError:
            pass

    total_time = time.perf_counter() - start_time
    return events, total_time, duration, first_text_time, send_time, chunks_sent


async def main():
    files = [
        ("simplest-short_16k.wav", 12.1),
        ("simple_16k.wav", 29.6),
        ("hard_16k.wav", 32.2),
        ("hindi_16k.wav", 16.1),
    ]

    print("=" * 70)
    print("vLLM /v1/realtime WebSocket Benchmark (fast send)")
    print("=" * 70)

    for fname, expected_dur in files:
        fpath = f"{AUDIO_DIR}/{fname}"
        print(f"\n--- {fname} ({expected_dur}s) ---")
        
        try:
            events, total_time, duration, first_text_time, send_time, chunks = \
                await stream_realtime(fpath, realtime_pace=False)
            
            # Count text deltas with actual content
            text_deltas = [(t, d) for etype, t, d in events if etype == "delta" and d]
            errors = [(t, d) for etype, t, d in events if etype == "error"]
            
            print(f"  Send time:       {send_time*1000:.0f}ms ({chunks} chunks)")
            print(f"  Total wall time: {total_time*1000:.0f}ms")
            print(f"  Audio duration:  {duration:.1f}s")
            if first_text_time is not None:
                print(f"  First text at:   {first_text_time*1000:.0f}ms")
            if text_deltas:
                last_text_time = text_deltas[-1][0]
                processing_time = last_text_time - send_time
                rtfx = duration / processing_time if processing_time > 0 else 0
                print(f"  Last text at:    {last_text_time*1000:.0f}ms")
                print(f"  Processing time: {processing_time*1000:.0f}ms (after send)")
                print(f"  RTFx:            {rtfx:.2f}x")
            for t, msg in errors[:3]:
                print(f"  Error [{t*1000:.0f}ms]:  {msg[:100]}")
            
            # Full text
            full = "".join(d for _, d in text_deltas)
            if full:
                print(f"  Transcript:      {full.strip()[:120]}...")
            print()

        except Exception as e:
            import traceback
            print(f"  FAILED: {type(e).__name__}: {e}")
            traceback.print_exc()
            print()


if __name__ == "__main__":
    asyncio.run(main())
