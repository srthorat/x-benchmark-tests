#!/usr/bin/env python3
"""
Moonshine Streaming Medium — native streaming benchmark via moonshine-voice.

Feeds audio in real-time-sized chunks to the Transcriber, measures:
  - Time to first text
  - Per-update latency (last_transcription_latency_ms)
  - Final transcript quality
  - Total wall-clock time vs audio duration (RTFx)

Model: UsefulSensors/moonshine-streaming-medium (ONNX Runtime, quantized)
"""

import time
import threading
import wave
import struct
import sys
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
MODEL_ARCH = ModelArch.MEDIUM_STREAMING  # 5

AUDIO_DIR = "/home/ubuntu/dev/whisper-stt/scripts/audio"
AUDIO_FILES = {
    "simplest-short": f"{AUDIO_DIR}/simplest-short_16k.wav",
    "hard":           f"{AUDIO_DIR}/hard_16k.wav",
    "simple":         f"{AUDIO_DIR}/simple_16k.wav",
}

REFERENCE_TEXTS = {
    "simplest-short": "my name is Thyagarajan Rajagopalan Seshadri and I live at 42 Bougainvillea Lane Indiranagar Bangalore 560038",
    "hard": (
        "Thank you for calling Acme Insurance. My name is Priya Venkatachalam Subramaniam. "
        "I'm calling about policy number Alpha Bravo Charlie dash 9 0 4 7 2 1 slash 2024. "
        "My address is 1742 Rhododendron Boulevard, Apartment 3B, Thiruvananthapuram, Kerala, "
        "pin code 695014. The medication is Esomeprazole Magnesium Trihydrate, 40 milligrams, "
        "and the diagnosis code is Mike 79 dot 3. My date of birth is 14th February 1987, "
        "and the total amount is Rupees 1,47,832.50."
    ),
    "simple": (
        "Hey, so I had a quick question about my recent order. I placed it on June 5th, "
        "and the order number is H Q dash 9 0 1 5 7 4 2 3. I ordered the Bose QuietComfort "
        "Ultra headphones in the Midnight Blue color. The total was $429.99 including tax. "
        "But when I checked the tracking, it says it's being shipped to 1847 Oakridge Boulevard, "
        "Apartment 12C, Brooklyn, New York, 11234. That's my old address. I need it sent to "
        "329 Willowmere Drive, Austin, Texas, 78702. Can you update that before it ships? "
        "My account email is jaylen.mccaffrey@outlook.com and the phone number on the account "
        "is 512-903-4178. Thanks."
    ),
}

# Chunk size: simulate real-time streaming with 100ms chunks (1600 samples at 16kHz)
CHUNK_SAMPLES = 1600  # 100ms at 16kHz
SAMPLE_RATE = 16000


def load_wav_as_floats(path: str) -> list[float]:
    """Load a 16kHz mono WAV file as a list of floats in [-1, 1]."""
    with wave.open(path, "rb") as wf:
        assert wf.getsampwidth() == 2, "Expected 16-bit audio"
        assert wf.getnchannels() == 1, "Expected mono audio"
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)

    samples = struct.unpack(f"<{n}h", raw)
    floats = [s / 32768.0 for s in samples]

    if sr != SAMPLE_RATE:
        # Simple resample via numpy
        floats_np = np.array(floats)
        target_len = int(len(floats_np) * SAMPLE_RATE / sr)
        indices = np.linspace(0, len(floats_np) - 1, target_len)
        floats = np.interp(indices, np.arange(len(floats_np)), floats_np).tolist()

    return floats


class BenchmarkListener(TranscriptEventListener):
    """Collects streaming transcription events with timestamps."""

    def __init__(self):
        super().__init__()
        self.events = []
        self.first_text_time = None
        self.feed_start_time = None
        self.final_text = ""
        self.latencies_ms = []
        self.lock = threading.Lock()

    def on_line_started(self, event: LineStarted):
        t = time.perf_counter()
        line = event.line
        with self.lock:
            self.events.append(("started", t, line.text, line.start_time, line.duration, line.last_transcription_latency_ms))

    def on_line_text_changed(self, event: LineTextChanged):
        t = time.perf_counter()
        line = event.line
        with self.lock:
            if self.first_text_time is None and line.text.strip():
                self.first_text_time = t
            self.latencies_ms.append(line.last_transcription_latency_ms)
            self.events.append(("text_changed", t, line.text, line.start_time, line.duration, line.last_transcription_latency_ms))

    def on_line_completed(self, event: LineCompleted):
        t = time.perf_counter()
        line = event.line
        with self.lock:
            self.events.append(("completed", t, line.text, line.start_time, line.duration, line.last_transcription_latency_ms))
            self.final_text = line.text

    def on_line_updated(self, event: LineUpdated):
        t = time.perf_counter()
        line = event.line
        with self.lock:
            self.latencies_ms.append(line.last_transcription_latency_ms)
            self.events.append(("updated", t, line.text, line.start_time, line.duration, line.last_transcription_latency_ms))

    def on_error(self, event: Error):
        t = time.perf_counter()
        with self.lock:
            self.events.append(("error", t, str(event.error), 0, 0, 0))
            print(f"  ERROR: {event.error}")


def benchmark_streaming(name: str, audio_path: str, update_interval: float = 0.5, realtime: bool = False):
    """
    Run a streaming benchmark.

    Args:
        name: Test name
        audio_path: Path to WAV file
        update_interval: Transcriber update interval in seconds
        realtime: If True, sleep between chunks to simulate real-time. If False, feed as fast as possible.
    """
    print(f"\n{'='*70}")
    print(f"  {name} (update_interval={update_interval}s, {'realtime' if realtime else 'fast-feed'})")
    print(f"{'='*70}")

    # Load audio
    audio = load_wav_as_floats(audio_path)
    audio_duration = len(audio) / SAMPLE_RATE
    print(f"  Audio: {audio_path}")
    print(f"  Duration: {audio_duration:.1f}s ({len(audio)} samples)")

    # Create transcriber
    t_load_start = time.perf_counter()
    transcriber = Transcriber(
        model_path=MODEL_PATH,
        model_arch=MODEL_ARCH,
        update_interval=update_interval,
    )
    t_load = time.perf_counter() - t_load_start
    print(f"  Model load: {t_load*1000:.0f}ms")

    # Add listener
    listener = BenchmarkListener()
    transcriber.add_listener(listener)

    # Start transcriber
    transcriber.start()

    # Feed audio in chunks
    chunk_duration = CHUNK_SAMPLES / SAMPLE_RATE  # 100ms
    n_chunks = (len(audio) + CHUNK_SAMPLES - 1) // CHUNK_SAMPLES

    listener.feed_start_time = time.perf_counter()
    t_feed_start = listener.feed_start_time

    for i in range(n_chunks):
        start = i * CHUNK_SAMPLES
        end = min(start + CHUNK_SAMPLES, len(audio))
        chunk = audio[start:end]

        transcriber.add_audio(chunk, SAMPLE_RATE)

        if realtime and i < n_chunks - 1:
            # Sleep to simulate real-time audio delivery
            actual_chunk_dur = len(chunk) / SAMPLE_RATE
            time.sleep(actual_chunk_dur)

    t_feed_done = time.perf_counter()
    feed_wall = t_feed_done - t_feed_start

    # Wait a bit for final events to fire
    time.sleep(max(update_interval * 2, 1.0))

    # Force a final update
    transcriber.update_transcription()
    time.sleep(0.5)

    # Stop
    transcriber.stop()
    time.sleep(0.3)

    t_total = time.perf_counter() - t_feed_start

    # Collect results
    with listener.lock:
        events = list(listener.events)
        first_text_time = listener.first_text_time
        latencies = list(listener.latencies_ms)
        final_text = listener.final_text

    # Also collect all text from events to build full transcript
    all_completed_texts = []
    all_texts_by_time = []
    for ev_type, ev_time, ev_text, ev_start, ev_dur, ev_lat in events:
        if ev_type == "completed" and ev_text.strip():
            all_completed_texts.append(ev_text.strip())
        if ev_type in ("text_changed", "updated", "completed") and ev_text.strip():
            all_texts_by_time.append((ev_time - t_feed_start, ev_text.strip(), ev_lat))

    full_transcript = " ".join(all_completed_texts) if all_completed_texts else final_text

    # Print results
    print(f"\n  --- Results ---")
    print(f"  Feed wall time: {feed_wall*1000:.0f}ms (audio={audio_duration*1000:.0f}ms)")

    if first_text_time:
        ttft = (first_text_time - t_feed_start) * 1000
        print(f"  Time to first text: {ttft:.0f}ms")
    else:
        print(f"  Time to first text: N/A (no text events)")

    if latencies:
        lat_nonzero = [l for l in latencies if l > 0]
        if lat_nonzero:
            print(f"  Transcription latency (reported): min={min(lat_nonzero)}ms, "
                  f"avg={sum(lat_nonzero)/len(lat_nonzero):.0f}ms, max={max(lat_nonzero)}ms")
        else:
            print(f"  Transcription latency: all reported as 0ms")

    print(f"  Total events: {len(events)}")

    # Print event timeline (condensed)
    n_events_to_show = min(len(all_texts_by_time), 20)
    if all_texts_by_time:
        print(f"\n  --- Event Timeline (showing {n_events_to_show}/{len(all_texts_by_time)}) ---")
        step = max(1, len(all_texts_by_time) // n_events_to_show)
        for idx in range(0, len(all_texts_by_time), step):
            t_rel, text, lat = all_texts_by_time[idx]
            text_preview = text[:80] + "..." if len(text) > 80 else text
            print(f"    [{t_rel:6.2f}s] (lat={lat}ms) {text_preview}")

    print(f"\n  --- Final Transcript ---")
    print(f"  {full_transcript[:200]}{'...' if len(full_transcript) > 200 else ''}")

    if name in REFERENCE_TEXTS:
        ref = REFERENCE_TEXTS[name].lower()
        hyp = full_transcript.lower()
        print(f"\n  --- Reference ---")
        print(f"  {REFERENCE_TEXTS[name][:200]}{'...' if len(REFERENCE_TEXTS[name]) > 200 else ''}")

    rtfx = audio_duration / feed_wall if feed_wall > 0 else 0
    print(f"\n  RTFx (feed speed): {rtfx:.1f}x")
    print(f"  Total wall (incl wait): {t_total:.1f}s")

    # Cleanup
    transcriber.close()

    return {
        "name": name,
        "audio_duration": audio_duration,
        "feed_wall": feed_wall,
        "ttft": (first_text_time - t_feed_start) if first_text_time else None,
        "latencies": latencies,
        "full_transcript": full_transcript,
        "rtfx": rtfx,
        "n_events": len(events),
    }


def main():
    print("=" * 70)
    print("  Moonshine Streaming Medium — Native Streaming Benchmark")
    print("  Package: moonshine-voice 0.0.49")
    print("  Model: medium-streaming-en (quantized, ONNX Runtime)")
    print("=" * 70)

    results = []

    # Test 1: Fast-feed (as fast as possible) with default update_interval
    for name, path in AUDIO_FILES.items():
        r = benchmark_streaming(name, path, update_interval=0.5, realtime=False)
        results.append(r)

    # Test 2: Real-time feed for one file
    print("\n\n" + "=" * 70)
    print("  REAL-TIME SIMULATION (sleeping between chunks)")
    print("=" * 70)
    r = benchmark_streaming("simplest-short-realtime", AUDIO_FILES["simplest-short"],
                           update_interval=0.5, realtime=True)
    results.append(r)

    # Test 3: Faster update interval
    print("\n\n" + "=" * 70)
    print("  FASTER UPDATE INTERVAL (200ms)")
    print("=" * 70)
    r = benchmark_streaming("simplest-short-fast-update", AUDIO_FILES["simplest-short"],
                           update_interval=0.2, realtime=False)
    results.append(r)

    # Summary
    print("\n\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print(f"  {'Name':<30} {'Audio':>6} {'Feed':>8} {'TTFT':>8} {'RTFx':>6} {'Events':>6}")
    print(f"  {'-'*30} {'-'*6} {'-'*8} {'-'*8} {'-'*6} {'-'*6}")
    for r in results:
        ttft_str = f"{r['ttft']*1000:.0f}ms" if r['ttft'] else "N/A"
        print(f"  {r['name']:<30} {r['audio_duration']:5.1f}s {r['feed_wall']*1000:7.0f}ms "
              f"{ttft_str:>8} {r['rtfx']:5.1f}x {r['n_events']:>6}")


if __name__ == "__main__":
    main()
