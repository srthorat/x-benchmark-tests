#!/usr/bin/env python3
"""
Concurrent real-time streaming stress test for whisper-stt server.

Opens N WebSocket connections, each streaming audio in real-time (20ms chunks).
Measures per-stream latency, transcript quality, and whether the server
can keep up with real-time at various concurrency levels.
"""

import asyncio
import json
import time
import wave
import sys
import statistics
from dataclasses import dataclass, field

import websockets


AUDIO_DIR = "/home/ubuntu/dev/whisper-stt/scripts/audio"
# Use simplest-short (12.1s) for fast iteration
AUDIO_FILE = f"{AUDIO_DIR}/simplest-short_16k.wav"
SERVER_URL = "ws://127.0.0.1:8000"
FRAME_MS = 20  # 20ms chunks — realistic real-time


@dataclass
class StreamResult:
    stream_id: int
    call_id: str
    connected_at: float = 0.0
    first_audio_at: float = 0.0
    first_final_at: float = 0.0
    last_final_at: float = 0.0
    done_at: float = 0.0
    finals: list = field(default_factory=list)
    interims: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    final_text: str = ""
    wall_time: float = 0.0
    ttft: float = 0.0  # time to first "final" text


def load_audio_frames(wav_path: str, frame_ms: int) -> tuple[list[bytes], int, int, float]:
    """Load WAV and split into frame_ms sized chunks. Returns (frames, sr, channels, duration)."""
    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    samples_per_frame = int(sr * (frame_ms / 1000.0))
    bytes_per_frame = samples_per_frame * ch * sw
    duration = n_frames / sr

    frames = []
    for i in range(0, len(raw), bytes_per_frame):
        chunk = raw[i : i + bytes_per_frame]
        if chunk:
            frames.append(chunk)

    return frames, sr, ch, duration


async def run_stream(
    stream_id: int,
    frames: list[bytes],
    sr: int,
    channels: int,
    audio_duration: float,
    start_barrier: asyncio.Event,
) -> StreamResult:
    """Run a single streaming session."""
    call_id = f"stress-{stream_id:03d}"
    result = StreamResult(stream_id=stream_id, call_id=call_id)

    try:
        async with websockets.connect(
            f"{SERVER_URL}/ws/call/{call_id}",
            max_size=None,
            open_timeout=10,
            close_timeout=5,
        ) as ws:
            result.connected_at = time.perf_counter()

            # Send start
            start_event = {
                "type": "start",
                "sample_rate": sr,
                "channels": 1,
                "speaker": "caller",
            }
            await ws.send(json.dumps(start_event))

            # Wait for all streams to be ready before sending audio
            await start_barrier.wait()

            # Receiver task
            recv_done = asyncio.Event()

            async def receiver():
                try:
                    async for msg in ws:
                        if isinstance(msg, bytes):
                            continue
                        try:
                            evt = json.loads(msg)
                        except json.JSONDecodeError:
                            continue

                        now = time.perf_counter()
                        etype = evt.get("type", "")

                        if etype == "final":
                            result.finals.append((now, evt.get("text", "")))
                            if result.first_final_at == 0:
                                result.first_final_at = now
                            result.last_final_at = now
                        elif etype == "interim":
                            result.interims.append((now, evt.get("text", "")))
                        elif etype == "error":
                            result.errors.append((now, evt.get("detail", "")))
                except websockets.exceptions.ConnectionClosed:
                    pass
                finally:
                    recv_done.set()

            recv_task = asyncio.create_task(receiver())

            # Stream audio in real-time
            result.first_audio_at = time.perf_counter()
            frame_duration = FRAME_MS / 1000.0

            for i, frame in enumerate(frames):
                await ws.send(frame)
                if i < len(frames) - 1:
                    await asyncio.sleep(frame_duration)

            # Flush + wait for final results
            await ws.send(json.dumps({"type": "flush"}))
            await asyncio.sleep(2.0)

            await ws.send(json.dumps({"type": "stop"}))
            await asyncio.sleep(0.5)

            recv_task.cancel()
            try:
                await recv_task
            except asyncio.CancelledError:
                pass

            result.done_at = time.perf_counter()

    except Exception as e:
        result.errors.append((time.perf_counter(), str(e)))
        result.done_at = time.perf_counter()

    # Summarize
    result.final_text = " ".join(text for _, text in result.finals).strip()
    result.wall_time = result.done_at - (result.first_audio_at or result.connected_at)
    if result.first_final_at > 0 and result.first_audio_at > 0:
        result.ttft = result.first_final_at - result.first_audio_at

    return result


async def run_concurrent_test(n_streams: int, audio_file: str) -> list[StreamResult]:
    """Run N concurrent streaming sessions."""
    frames, sr, channels, duration = load_audio_frames(audio_file, FRAME_MS)

    # If stereo, we need mono for this test
    if channels == 2:
        # Deinterleave to mono (left channel)
        import struct
        import numpy as np
        with wave.open(audio_file, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        samples = np.frombuffer(raw, dtype=np.int16).reshape(-1, 2)
        mono = samples[:, 0]
        # Re-chunk as mono
        samples_per_frame = int(sr * (FRAME_MS / 1000.0))
        frames = []
        mono_bytes = mono.tobytes()
        bytes_per_frame = samples_per_frame * 2  # 16-bit
        for i in range(0, len(mono_bytes), bytes_per_frame):
            chunk = mono_bytes[i : i + bytes_per_frame]
            if chunk:
                frames.append(chunk)
        channels = 1
        duration = len(mono) / sr

    print(f"\n{'='*70}")
    print(f"  CONCURRENT STREAMING TEST: {n_streams} streams")
    print(f"  Audio: {audio_file} ({duration:.1f}s, {len(frames)} frames @ {FRAME_MS}ms)")
    print(f"{'='*70}")

    # Barrier so all streams start sending audio at the same time
    barrier = asyncio.Event()

    # Create all stream tasks
    tasks = [
        asyncio.create_task(
            run_stream(i, frames, sr, channels, duration, barrier)
        )
        for i in range(n_streams)
    ]

    # Give connections time to establish
    await asyncio.sleep(1.0)

    # Release the barrier — all start streaming simultaneously
    t_test_start = time.perf_counter()
    barrier.set()

    # Wait for all to complete
    results = await asyncio.gather(*tasks, return_exceptions=True)

    t_test_wall = time.perf_counter() - t_test_start

    # Filter out exceptions
    good_results = []
    for r in results:
        if isinstance(r, Exception):
            print(f"  EXCEPTION: {r}")
        else:
            good_results.append(r)

    # Print per-stream summary
    print(f"\n  {'Stream':>6} {'TTFT':>8} {'Finals':>6} {'Interims':>8} {'Errors':>6} {'Wall':>8} Text")
    print(f"  {'-'*6} {'-'*8} {'-'*6} {'-'*8} {'-'*6} {'-'*8} {'-'*40}")

    for r in good_results:
        ttft_str = f"{r.ttft*1000:.0f}ms" if r.ttft > 0 else "N/A"
        text_preview = r.final_text[:50] + "..." if len(r.final_text) > 50 else r.final_text
        print(
            f"  {r.stream_id:>6} {ttft_str:>8} {len(r.finals):>6} "
            f"{len(r.interims):>8} {len(r.errors):>6} "
            f"{r.wall_time:>7.1f}s {text_preview}"
        )

    # Aggregate stats
    if good_results:
        ttfts = [r.ttft for r in good_results if r.ttft > 0]
        walls = [r.wall_time for r in good_results]
        n_finals = [len(r.finals) for r in good_results]
        n_errors = sum(len(r.errors) for r in good_results)
        all_have_text = sum(1 for r in good_results if r.final_text.strip())

        print(f"\n  --- Aggregate ---")
        print(f"  Streams with text: {all_have_text}/{len(good_results)}")
        print(f"  Total errors: {n_errors}")
        if ttfts:
            print(f"  TTFT: min={min(ttfts)*1000:.0f}ms, median={statistics.median(ttfts)*1000:.0f}ms, "
                  f"max={max(ttfts)*1000:.0f}ms, p95={sorted(ttfts)[int(len(ttfts)*0.95)]*1000:.0f}ms")
        print(f"  Finals per stream: min={min(n_finals)}, avg={statistics.mean(n_finals):.1f}, max={max(n_finals)}")
        print(f"  Test wall time: {t_test_wall:.1f}s (audio={duration:.1f}s)")

        expected_wall = duration + 3.0  # audio + flush/stop overhead
        can_keep_up = t_test_wall <= expected_wall * 1.1  # 10% tolerance
        print(f"  Real-time capable: {'YES' if can_keep_up else 'NO'} "
              f"(wall={t_test_wall:.1f}s vs expected≈{expected_wall:.0f}s)")

    return good_results


async def main():
    print("=" * 70)
    print("  WHISPER STREAMING SERVER — CONCURRENT STRESS TEST")
    print("  Server: ws://127.0.0.1:8000")
    print(f"  Audio: {AUDIO_FILE}")
    print("=" * 70)

    all_summary = []

    for n in [1, 5, 10, 15, 20, 25, 30]:
        results = await run_concurrent_test(n, AUDIO_FILE)
        good = [r for r in results if r.final_text.strip()]
        ttfts = [r.ttft for r in results if r.ttft > 0]
        errors = sum(len(r.errors) for r in results if isinstance(r, StreamResult))

        all_summary.append({
            "n": n,
            "good": len(good),
            "total": len(results),
            "errors": errors,
            "median_ttft": statistics.median(ttfts) if ttfts else 0,
            "max_ttft": max(ttfts) if ttfts else 0,
            "wall": max(r.wall_time for r in results if isinstance(r, StreamResult)) if results else 0,
        })

        # Brief pause between tests to let server settle
        await asyncio.sleep(3.0)

    # Final summary table
    print(f"\n\n{'='*70}")
    print(f"  FINAL SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Streams':>7} {'Success':>7} {'Errors':>6} {'Med TTFT':>10} {'Max TTFT':>10} {'Wall':>8} {'Realtime?':>9}")
    print(f"  {'-'*7} {'-'*7} {'-'*6} {'-'*10} {'-'*10} {'-'*8} {'-'*9}")
    for s in all_summary:
        med = f"{s['median_ttft']*1000:.0f}ms" if s['median_ttft'] > 0 else "N/A"
        mx = f"{s['max_ttft']*1000:.0f}ms" if s['max_ttft'] > 0 else "N/A"
        rt = "YES" if s['wall'] <= 16.0 else "NO"  # 12.1s audio + 3s overhead + 10% margin
        print(f"  {s['n']:>7} {s['good']:>4}/{s['total']:<2} {s['errors']:>6} "
              f"{med:>10} {mx:>10} {s['wall']:>7.1f}s {rt:>9}")


if __name__ == "__main__":
    asyncio.run(main())
