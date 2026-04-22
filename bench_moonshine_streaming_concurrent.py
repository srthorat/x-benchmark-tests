#!/usr/bin/env python3
"""
Moonshine streaming concurrent streams benchmark.
Tests how many simultaneous streams moonshine-voice can handle on CPU.
"""

import time
import threading
import wave
import struct
import os
import numpy as np

from moonshine_voice.transcriber import (
    Transcriber,
    TranscriptEventListener,
    LineTextChanged,
    LineStarted,
    LineCompleted,
    LineUpdated,
    Error,
)
from moonshine_voice.moonshine_api import ModelArch

MODEL_PATH = os.path.expanduser(
    "~/.cache/moonshine_voice/download.moonshine.ai/model/medium-streaming-en/quantized"
)
MODEL_ARCH = ModelArch.MEDIUM_STREAMING

AUDIO_PATH = "/home/ubuntu/dev/whisper-stt/scripts/audio/simplest-short_16k.wav"
CHUNK_SAMPLES = 1600  # 100ms
SAMPLE_RATE = 16000


def load_wav_as_floats(path):
    with wave.open(path, "rb") as wf:
        n = wf.getnframes()
        raw = wf.readframes(n)
    samples = struct.unpack(f"<{n}h", raw)
    return [s / 32768.0 for s in samples]


class SimpleListener(TranscriptEventListener):
    def __init__(self, stream_id):
        super().__init__()
        self.stream_id = stream_id
        self.first_text_time = None
        self.final_text = ""
        self.text_events = 0
        self.feed_start = None
        self.lock = threading.Lock()

    def on_line_text_changed(self, event):
        with self.lock:
            if self.first_text_time is None and event.line.text.strip():
                self.first_text_time = time.perf_counter()
            self.text_events += 1

    def on_line_completed(self, event):
        with self.lock:
            self.final_text = event.line.text


def benchmark_concurrent(n_streams):
    """Run n_streams transcribers concurrently, each processing the same audio."""
    audio = load_wav_as_floats(AUDIO_PATH)
    audio_duration = len(audio) / SAMPLE_RATE
    n_chunks = (len(audio) + CHUNK_SAMPLES - 1) // CHUNK_SAMPLES

    print(f"\n  Testing {n_streams} concurrent streams...")

    # Create transcribers + listeners
    transcribers = []
    listeners = []
    try:
        for i in range(n_streams):
            t = Transcriber(model_path=MODEL_PATH, model_arch=MODEL_ARCH, update_interval=0.5)
            l = SimpleListener(i)
            t.add_listener(l)
            transcribers.append(t)
            listeners.append(l)
    except Exception as e:
        print(f"    Failed to create transcriber {i}: {e}")
        for t in transcribers:
            try:
                t.close()
            except:
                pass
        return None

    # Start all
    for t in transcribers:
        t.start()

    # Feed audio to all transcribers simultaneously
    t_start = time.perf_counter()
    for l in listeners:
        l.feed_start = t_start

    for i in range(n_chunks):
        start_idx = i * CHUNK_SAMPLES
        end_idx = min(start_idx + CHUNK_SAMPLES, len(audio))
        chunk = audio[start_idx:end_idx]
        for t in transcribers:
            t.add_audio(chunk, SAMPLE_RATE)

    t_feed_done = time.perf_counter()
    feed_wall = t_feed_done - t_start

    # Wait for processing
    time.sleep(2.0)
    for t in transcribers:
        t.update_transcription()
    time.sleep(0.5)

    t_total = time.perf_counter() - t_start

    # Collect results
    results = []
    for l in listeners:
        with l.lock:
            ttft = (l.first_text_time - l.feed_start) if l.first_text_time and l.feed_start else None
            results.append({
                "ttft": ttft,
                "final_text": l.final_text,
                "text_events": l.text_events,
            })

    # Stop + cleanup
    for t in transcribers:
        t.stop()
    time.sleep(0.3)
    for t in transcribers:
        t.close()

    # Print
    rtfx = audio_duration / feed_wall if feed_wall > 0 else 0
    throughput_rtfx = (audio_duration * n_streams) / t_total if t_total > 0 else 0

    print(f"    Feed wall: {feed_wall*1000:.0f}ms | Total wall: {t_total:.1f}s")
    print(f"    RTFx (per-stream): {rtfx:.1f}x")
    print(f"    Throughput RTFx: {throughput_rtfx:.1f}x ({n_streams} × {audio_duration:.1f}s in {t_total:.1f}s)")

    for i, r in enumerate(results):
        ttft_str = f"{r['ttft']*1000:.0f}ms" if r['ttft'] else "N/A"
        text_preview = r['final_text'][:60] + "..." if len(r['final_text']) > 60 else r['final_text']
        print(f"    Stream {i}: TTFT={ttft_str}, events={r['text_events']}, text='{text_preview}'")

    return {
        "n_streams": n_streams,
        "feed_wall": feed_wall,
        "total_wall": t_total,
        "rtfx": rtfx,
        "throughput_rtfx": throughput_rtfx,
        "results": results,
    }


def main():
    print("=" * 70)
    print("  Moonshine Streaming Concurrent Benchmark (CPU-only)")
    print("=" * 70)

    all_results = []
    for n in [1, 2, 4, 8, 16]:
        r = benchmark_concurrent(n)
        if r is None:
            print(f"    FAILED at {n} streams, stopping.")
            break
        all_results.append(r)

    print(f"\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Streams':>7} {'Feed(ms)':>9} {'Total(s)':>9} {'RTFx':>6} {'Throughput':>10}")
    for r in all_results:
        print(f"  {r['n_streams']:>7} {r['feed_wall']*1000:>8.0f} {r['total_wall']:>8.1f} "
              f"{r['rtfx']:>5.1f}x {r['throughput_rtfx']:>9.1f}x")


if __name__ == "__main__":
    main()
