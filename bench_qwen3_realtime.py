#!/usr/bin/env python3
"""Qwen3-ASR-0.6B: Real-Time Streaming Simulation

Simulates actual real-time audio delivery:
1. Audio arrives in chunks at real-time pace (wall-clock = audio duration)
2. After each chunk, transcribe ALL audio received so far
3. Measure: can transcription keep up? Are any words lost?
4. Compare streaming transcript vs full-file "ground truth" transcript

This is the honest real-time test — not batch mode.
"""

import os
import sys
import time
import numpy as np
import soundfile as sf
import torch
import subprocess

AUDIO_DIR = "/home/ubuntu/dev/whisper-stt/scripts/audio"
AUDIO_FILES = {
    "simplest-short": os.path.join(AUDIO_DIR, "simplest-short_16k.wav"),
    "simple": os.path.join(AUDIO_DIR, "simple_16k.wav"),
    "hard": os.path.join(AUDIO_DIR, "hard_16k.wav"),
    "hindi": os.path.join(AUDIO_DIR, "hindi_16k.wav"),
}

SAMPLE_RATE = 16000


def smi():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    return int(r.stdout.strip())


def word_diff(ref_words, hyp_words):
    """Simple word-level comparison. Returns (matched, missed, extra)."""
    ref_set = ref_words.copy()
    matched = []
    extra = []
    for w in hyp_words:
        if w in ref_set:
            matched.append(w)
            ref_set.remove(w)
        else:
            extra.append(w)
    missed = ref_set
    return matched, missed, extra


def simulate_realtime_stream(model, audio_path, chunk_sec=2.0, name=""):
    """Simulate real-time streaming with chunk_sec second chunks.
    
    Audio arrives at real-time pace. After each chunk, we transcribe
    all audio received so far. We track:
    - Wall clock time vs audio time (are we falling behind?)
    - Final transcript vs ground truth (any words lost?)
    - Per-chunk latency
    """
    # Load audio
    samples, sr = sf.read(audio_path)
    if samples.ndim > 1:
        samples = samples[:, 0]
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE}Hz, got {sr}Hz")

    total_duration = len(samples) / SAMPLE_RATE
    chunk_samples = int(chunk_sec * SAMPLE_RATE)

    # Ground truth: transcribe full file at once
    gt_result = model.transcribe(audio=audio_path, language=None)
    gt_text = gt_result[0].text.strip()
    gt_lang = gt_result[0].language

    print(f"\n{'='*70}")
    print(f"  REAL-TIME STREAM: {name} ({total_duration:.1f}s, {chunk_sec}s chunks)")
    print(f"{'='*70}")
    print(f"  Ground truth [{gt_lang}]: {gt_text[:150]}...")
    print(f"  Ground truth words: {len(gt_text.split())}")

    # Simulate real-time delivery
    audio_buffer = np.array([], dtype=samples.dtype)
    chunk_results = []
    stream_start = time.perf_counter()
    total_inference_time = 0
    max_lag = 0
    n_chunks = 0

    pos = 0
    while pos < len(samples):
        # Determine how much audio to add (chunk_sec worth)
        end = min(pos + chunk_samples, len(samples))
        new_chunk = samples[pos:end]
        chunk_audio_time = (end) / SAMPLE_RATE  # total audio time so far

        # Wait for real-time: don't process faster than audio arrives
        elapsed = time.perf_counter() - stream_start
        wait_until = chunk_audio_time
        if elapsed < wait_until:
            time.sleep(wait_until - elapsed)

        # Audio "arrived" — add to buffer
        audio_buffer = np.concatenate([audio_buffer, new_chunk])
        audio_received_time = time.perf_counter() - stream_start

        # Transcribe all audio so far
        infer_start = time.perf_counter()
        result = model.transcribe(
            audio=[(audio_buffer, SAMPLE_RATE)],
            language=None,
        )
        infer_time = time.perf_counter() - infer_start
        total_inference_time += infer_time

        # Current wall time and lag
        wall_time = time.perf_counter() - stream_start
        lag = wall_time - chunk_audio_time  # how far behind real-time
        max_lag = max(max_lag, lag)

        text = result[0].text.strip()
        n_chunks += 1

        chunk_results.append({
            "chunk": n_chunks,
            "audio_time": chunk_audio_time,
            "wall_time": wall_time,
            "infer_time": infer_time,
            "lag": lag,
            "text": text,
            "words": len(text.split()),
        })

        # Print progress
        status = "OK" if lag < chunk_sec else "BEHIND"
        print(f"  chunk {n_chunks:2d} | audio={chunk_audio_time:5.1f}s | wall={wall_time:5.1f}s | "
              f"infer={infer_time:.3f}s | lag={lag:+.2f}s | {status} | words={len(text.split())}")

        pos = end

    # Final results
    stream_end = time.perf_counter()
    total_wall = stream_end - stream_start
    final_text = chunk_results[-1]["text"]
    final_words = final_text.split()
    gt_words = gt_text.split()

    # Word comparison
    matched, missed, extra = word_diff(gt_words.copy(), final_words.copy())

    print(f"\n  --- RESULTS ---")
    print(f"  Audio duration:     {total_duration:.1f}s")
    print(f"  Total wall time:    {total_wall:.1f}s (ratio: {total_wall/total_duration:.2f}x)")
    print(f"  Total infer time:   {total_inference_time:.1f}s")
    print(f"  Chunks processed:   {n_chunks}")
    print(f"  Max lag:            {max_lag:.2f}s")
    print(f"  Real-time capable:  {'YES' if max_lag < chunk_sec else 'NO'}")
    print(f"")
    print(f"  Ground truth words: {len(gt_words)}")
    print(f"  Streaming words:    {len(final_words)}")
    print(f"  Matched words:      {len(matched)}")
    print(f"  Missed words:       {len(missed)}")
    print(f"  Extra words:        {len(extra)}")
    if missed:
        print(f"  MISSED: {missed[:20]}")
    if extra:
        print(f"  EXTRA:  {extra[:20]}")
    print(f"")
    print(f"  GT text:     {gt_text[:200]}")
    print(f"  Stream text: {final_text[:200]}")

    word_accuracy = len(matched) / max(len(gt_words), 1) * 100
    print(f"\n  Word retention: {word_accuracy:.1f}% ({len(matched)}/{len(gt_words)})")

    return {
        "name": name,
        "duration": total_duration,
        "wall_time": total_wall,
        "max_lag": max_lag,
        "realtime": max_lag < chunk_sec,
        "gt_words": len(gt_words),
        "stream_words": len(final_words),
        "matched": len(matched),
        "missed": len(missed),
        "extra": len(extra),
        "word_accuracy": word_accuracy,
        "gt_text": gt_text,
        "stream_text": final_text,
    }


def simulate_concurrent_realtime(model, audio_paths, chunk_sec=2.0):
    """Simulate N concurrent real-time streams.
    
    All streams start simultaneously. After each chunk interval,
    we batch-transcribe all streams' accumulated audio.
    """
    n = len(audio_paths)
    print(f"\n{'='*70}")
    print(f"  CONCURRENT REAL-TIME: {n} streams, {chunk_sec}s chunks")
    print(f"{'='*70}")

    # Load all audio
    streams = []
    for path in audio_paths:
        samples, sr = sf.read(path)
        if samples.ndim > 1:
            samples = samples[:, 0]
        streams.append({
            "samples": samples,
            "duration": len(samples) / SAMPLE_RATE,
            "buffer": np.array([], dtype=samples.dtype),
            "pos": 0,
            "done": False,
        })

    # Ground truth for each
    gt_results = model.transcribe(audio=audio_paths, language=None)
    gt_texts = [r.text.strip() for r in gt_results]

    max_duration = max(s["duration"] for s in streams)
    chunk_samples = int(chunk_sec * SAMPLE_RATE)

    stream_start = time.perf_counter()
    max_lag = 0
    n_rounds = 0

    audio_time = 0
    while audio_time < max_duration:
        audio_time += chunk_sec
        if audio_time > max_duration:
            audio_time = max_duration

        # Wait for real-time
        elapsed = time.perf_counter() - stream_start
        if elapsed < audio_time:
            time.sleep(audio_time - elapsed)

        # Add chunks to each stream
        active_indices = []
        batch_audio = []
        for i, s in enumerate(streams):
            if s["done"]:
                continue
            end = min(s["pos"] + chunk_samples, len(s["samples"]))
            new_chunk = s["samples"][s["pos"]:end]
            s["buffer"] = np.concatenate([s["buffer"], new_chunk])
            s["pos"] = end
            if s["pos"] >= len(s["samples"]):
                s["done"] = True
            active_indices.append(i)
            batch_audio.append((s["buffer"].copy(), SAMPLE_RATE))

        if not active_indices:
            break

        # Batch transcribe all active streams
        infer_start = time.perf_counter()
        results = model.transcribe(audio=batch_audio, language=None)
        infer_time = time.perf_counter() - infer_start

        wall_time = time.perf_counter() - stream_start
        lag = wall_time - audio_time
        max_lag = max(max_lag, lag)
        n_rounds += 1

        status = "OK" if lag < chunk_sec else "BEHIND"
        print(f"  round {n_rounds:2d} | audio={audio_time:5.1f}s | wall={wall_time:5.1f}s | "
              f"infer={infer_time:.3f}s | lag={lag:+.2f}s | active={len(active_indices)} | {status}")

    total_wall = time.perf_counter() - stream_start

    # Get final texts from last transcription
    # Re-transcribe full buffers for final comparison
    final_audio = [(s["buffer"], SAMPLE_RATE) for s in streams]
    final_results = model.transcribe(audio=final_audio, language=None)
    final_texts = [r.text.strip() for r in final_results]

    print(f"\n  --- CONCURRENT RESULTS ---")
    print(f"  Streams:          {n}")
    print(f"  Max audio dur:    {max_duration:.1f}s")
    print(f"  Total wall time:  {total_wall:.1f}s")
    print(f"  Max lag:          {max_lag:.2f}s")
    print(f"  Real-time:        {'YES' if max_lag < chunk_sec else 'NO'}")

    total_matched = 0
    total_gt_words = 0
    for i in range(n):
        gt_w = gt_texts[i].split()
        st_w = final_texts[i].split()
        matched, missed, extra = word_diff(gt_w.copy(), st_w.copy())
        acc = len(matched) / max(len(gt_w), 1) * 100
        total_matched += len(matched)
        total_gt_words += len(gt_w)
        name = os.path.basename(audio_paths[i])
        print(f"  stream {i+1} [{name}]: {acc:.0f}% word retention ({len(matched)}/{len(gt_w)})")
        if missed:
            print(f"    missed: {missed[:10]}")

    overall_acc = total_matched / max(total_gt_words, 1) * 100
    print(f"\n  Overall word retention: {overall_acc:.1f}% ({total_matched}/{total_gt_words})")

    return max_lag < chunk_sec, max_lag, overall_acc


def main():
    from qwen_asr import Qwen3ASRModel

    print(f"Loading Qwen3-ASR-0.6B...")
    model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-0.6B",
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_new_tokens=512,
    )

    # Warmup
    model.transcribe(audio=AUDIO_FILES["simplest-short"], language=None)
    print(f"Model loaded. VRAM: {smi()} MB")

    # ---- Test 1: Single-stream real-time simulation ----
    print("\n" + "#"*70)
    print("  PART 1: SINGLE-STREAM REAL-TIME SIMULATION")
    print("#"*70)

    chunk_sizes = [2.0]  # 2-second chunks (typical for real-time ASR)
    all_results = []

    for chunk_sec in chunk_sizes:
        for name, path in AUDIO_FILES.items():
            result = simulate_realtime_stream(model, path, chunk_sec=chunk_sec, name=name)
            all_results.append(result)

    # Summary table
    print("\n" + "="*70)
    print("  SINGLE-STREAM SUMMARY (2s chunks)")
    print("="*70)
    print(f"\n  {'File':<20} {'Duration':>8} {'Wall':>8} {'MaxLag':>8} {'RT?':>5} {'WordAcc':>8}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*5} {'-'*8}")
    for r in all_results:
        print(f"  {r['name']:<20} {r['duration']:>7.1f}s {r['wall_time']:>7.1f}s {r['max_lag']:>+7.2f}s "
              f"{'YES' if r['realtime'] else 'NO':>5} {r['word_accuracy']:>7.1f}%")

    # ---- Test 2: Concurrent streams ----
    print("\n" + "#"*70)
    print("  PART 2: CONCURRENT REAL-TIME STREAMS")
    print("#"*70)

    eng_files = [
        AUDIO_FILES["simplest-short"],
        AUDIO_FILES["simple"],
        AUDIO_FILES["hard"],
    ]

    for n_streams in [1, 2, 3, 4, 5]:
        paths = [eng_files[i % len(eng_files)] for i in range(n_streams)]
        ok, lag, acc = simulate_concurrent_realtime(model, paths, chunk_sec=2.0)

    # ---- Test 3: Different chunk sizes ----
    print("\n" + "#"*70)
    print("  PART 3: CHUNK SIZE IMPACT (simplest-short)")
    print("#"*70)

    for cs in [1.0, 2.0, 3.0, 5.0]:
        result = simulate_realtime_stream(
            model, AUDIO_FILES["simplest-short"], chunk_sec=cs, name=f"short_{cs}s"
        )

    print(f"\n  Final VRAM: {smi()} MB")


if __name__ == "__main__":
    main()
