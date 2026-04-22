#!/usr/bin/env python3
"""Qwen3-ASR-0.6B: Multi-Worker Real-Time Benchmark

Previous test: single model instance re-transcribes all audio each chunk.
This test: N independent model instances (workers), each handling its own
real-time stream in a separate thread. Tests whether parallelism helps.

Workers = separate model instances on same GPU.
Each worker gets one stream, processes chunks at real-time pace.
"""

import os
import sys
import time
import threading
import numpy as np
import soundfile as sf
import torch
import subprocess
import gc
from dataclasses import dataclass, field
from typing import List, Optional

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
    ref_set = ref_words.copy()
    matched = []
    for w in hyp_words:
        if w in ref_set:
            matched.append(w)
            ref_set.remove(w)
    missed = ref_set
    return matched, missed


@dataclass
class StreamResult:
    worker_id: int
    file_name: str
    duration: float
    wall_time: float
    max_lag: float
    realtime: bool
    gt_words: int
    matched_words: int
    word_retention: float
    gt_text: str = ""
    stream_text: str = ""
    chunk_lags: list = field(default_factory=list)


def load_model():
    """Load a fresh Qwen3-ASR model instance."""
    from qwen_asr import Qwen3ASRModel
    model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-0.6B",
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_new_tokens=512,
    )
    return model


def worker_realtime_stream(
    model, audio_path, file_name, worker_id, chunk_sec,
    start_barrier, results_list, lock, print_lock
):
    """Worker function: simulates one real-time stream.
    
    Waits at barrier so all workers start simultaneously, then
    sends chunks at real-time pace and transcribes after each.
    """
    # Load audio
    samples, sr = sf.read(audio_path)
    if samples.ndim > 1:
        samples = samples[:, 0]
    total_duration = len(samples) / SAMPLE_RATE
    chunk_samples = int(chunk_sec * SAMPLE_RATE)

    # Ground truth
    gt_result = model.transcribe(audio=audio_path, language=None)
    gt_text = gt_result[0].text.strip()
    gt_words = gt_text.split()

    with print_lock:
        print(f"  [W{worker_id}] Ready: {file_name} ({total_duration:.1f}s, {len(gt_words)} words)")

    # Wait for all workers to be ready
    start_barrier.wait()

    # Stream chunks at real-time pace
    audio_buffer = np.array([], dtype=samples.dtype)
    stream_start = time.perf_counter()
    max_lag = 0
    chunk_lags = []
    pos = 0
    n_chunks = 0
    final_text = ""

    while pos < len(samples):
        end = min(pos + chunk_samples, len(samples))
        new_chunk = samples[pos:end]
        chunk_audio_time = end / SAMPLE_RATE

        # Wait for real-time
        elapsed = time.perf_counter() - stream_start
        if elapsed < chunk_audio_time:
            time.sleep(chunk_audio_time - elapsed)

        audio_buffer = np.concatenate([audio_buffer, new_chunk])

        # Transcribe all audio so far
        infer_start = time.perf_counter()
        result = model.transcribe(
            audio=[(audio_buffer, SAMPLE_RATE)],
            language=None,
        )
        infer_time = time.perf_counter() - infer_start

        wall_time = time.perf_counter() - stream_start
        lag = wall_time - chunk_audio_time
        max_lag = max(max_lag, lag)
        chunk_lags.append(lag)
        n_chunks += 1

        final_text = result[0].text.strip()
        status = "OK" if lag < chunk_sec else "BEHIND"

        with print_lock:
            print(f"  [W{worker_id}] chunk {n_chunks:2d} | audio={chunk_audio_time:5.1f}s | "
                  f"wall={wall_time:5.1f}s | infer={infer_time:.3f}s | lag={lag:+.2f}s | {status}")

        pos = end

    total_wall = time.perf_counter() - stream_start
    final_words = final_text.split()
    matched, missed = word_diff(gt_words.copy(), final_words.copy())
    retention = len(matched) / max(len(gt_words), 1) * 100

    result = StreamResult(
        worker_id=worker_id,
        file_name=file_name,
        duration=total_duration,
        wall_time=total_wall,
        max_lag=max_lag,
        realtime=max_lag < chunk_sec,
        gt_words=len(gt_words),
        matched_words=len(matched),
        word_retention=retention,
        gt_text=gt_text,
        stream_text=final_text,
        chunk_lags=chunk_lags,
    )

    with lock:
        results_list.append(result)


def run_multiworker_test(n_workers, audio_assignments, chunk_sec=2.0):
    """Load N model instances, run concurrent real-time streams.
    
    audio_assignments: list of (file_name, file_path) per worker
    """
    assert len(audio_assignments) == n_workers

    print(f"\n{'#'*70}")
    print(f"  MULTI-WORKER TEST: {n_workers} workers, {chunk_sec}s chunks")
    print(f"{'#'*70}")

    # Load models
    print(f"\n  Loading {n_workers} model instance(s)...")
    models = []
    for i in range(n_workers):
        t0 = time.perf_counter()
        m = load_model()
        # Warmup each model
        m.transcribe(audio=AUDIO_FILES["simplest-short"], language=None)
        load_time = time.perf_counter() - t0
        models.append(m)
        print(f"  Model {i+1}/{n_workers} loaded ({load_time:.1f}s). VRAM: {smi()} MB")

    torch.cuda.synchronize()
    vram_after_load = smi()
    print(f"\n  All models loaded. Total VRAM: {vram_after_load} MB")

    # Set up synchronization
    barrier = threading.Barrier(n_workers)
    results_list = []
    lock = threading.Lock()
    print_lock = threading.Lock()

    # Launch worker threads
    threads = []
    for i in range(n_workers):
        fname, fpath = audio_assignments[i]
        t = threading.Thread(
            target=worker_realtime_stream,
            args=(models[i], fpath, fname, i+1, chunk_sec,
                  barrier, results_list, lock, print_lock),
        )
        threads.append(t)

    t_start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    total_elapsed = time.perf_counter() - t_start

    peak_vram = smi()

    # Sort results by worker ID
    results_list.sort(key=lambda r: r.worker_id)

    # Print summary
    print(f"\n  {'='*60}")
    print(f"  MULTI-WORKER RESULTS: {n_workers} workers")
    print(f"  {'='*60}")
    print(f"  Total elapsed: {total_elapsed:.1f}s")
    print(f"  Peak VRAM: {peak_vram} MB")
    print(f"\n  {'Worker':<8} {'File':<18} {'Duration':>8} {'Wall':>8} {'MaxLag':>8} {'RT?':>5} {'Words':>12}")
    print(f"  {'-'*8} {'-'*18} {'-'*8} {'-'*8} {'-'*8} {'-'*5} {'-'*12}")

    all_rt = True
    total_matched = 0
    total_gt = 0
    worst_lag = 0
    for r in results_list:
        rt = "YES" if r.realtime else "NO"
        print(f"  W{r.worker_id:<6} {r.file_name:<18} {r.duration:>7.1f}s {r.wall_time:>7.1f}s "
              f"{r.max_lag:>+7.2f}s {rt:>5} {r.matched_words}/{r.gt_words} ({r.word_retention:.0f}%)")
        if not r.realtime:
            all_rt = False
        total_matched += r.matched_words
        total_gt += r.gt_words
        worst_lag = max(worst_lag, r.max_lag)

    overall_retention = total_matched / max(total_gt, 1) * 100
    print(f"\n  Worst lag:           {worst_lag:+.2f}s")
    print(f"  All real-time:       {'YES' if all_rt else 'NO'}")
    print(f"  Overall retention:   {overall_retention:.1f}% ({total_matched}/{total_gt})")
    print(f"  VRAM after load:     {vram_after_load} MB")
    print(f"  VRAM peak:           {peak_vram} MB")

    # Cleanup models
    for m in models:
        del m
    gc.collect()
    torch.cuda.empty_cache()

    return results_list, vram_after_load, peak_vram


def main():
    print("=" * 70)
    print("  Qwen3-ASR-0.6B: Multi-Worker Real-Time Benchmark")
    print("=" * 70)
    print(f"  GPU VRAM: {smi()} MB used (before loading)")

    eng_short = ("simplest-short", AUDIO_FILES["simplest-short"])  # 12.1s
    eng_simple = ("simple", AUDIO_FILES["simple"])                  # 29.6s
    eng_hard = ("hard", AUDIO_FILES["hard"])                        # 32.2s
    hindi = ("hindi", AUDIO_FILES["hindi"])                         # 16.1s

    # ============================================================
    # TEST 1: Baseline single worker (same stream, for comparison)
    # ============================================================
    print("\n" + "=" * 70)
    print("  TEST 1: Single worker baseline")
    print("=" * 70)
    run_multiworker_test(1, [eng_short], chunk_sec=2.0)

    # ============================================================
    # TEST 2: 2 workers, 2 concurrent English streams
    # ============================================================
    print("\n" + "=" * 70)
    print("  TEST 2: 2 workers, 2 streams")
    print("=" * 70)
    run_multiworker_test(2, [eng_short, eng_simple], chunk_sec=2.0)

    # ============================================================
    # TEST 3: 3 workers, 3 concurrent streams (all English)
    # ============================================================
    print("\n" + "=" * 70)
    print("  TEST 3: 3 workers, 3 streams")
    print("=" * 70)
    run_multiworker_test(3, [eng_short, eng_simple, eng_hard], chunk_sec=2.0)

    # ============================================================
    # TEST 4: 4 workers (3 English + 1 Hindi)
    # ============================================================
    print("\n" + "=" * 70)
    print("  TEST 4: 4 workers, 4 streams (3 EN + 1 HI)")
    print("=" * 70)
    run_multiworker_test(4, [eng_short, eng_simple, eng_hard, hindi], chunk_sec=2.0)

    # ============================================================
    # TEST 5: 2 workers, longer chunks (5s)
    # ============================================================
    print("\n" + "=" * 70)
    print("  TEST 5: 2 workers, 5s chunks")
    print("=" * 70)
    run_multiworker_test(2, [eng_simple, eng_hard], chunk_sec=5.0)

    # ============================================================
    # TEST 6: 3 workers, 5s chunks
    # ============================================================
    print("\n" + "=" * 70)
    print("  TEST 6: 3 workers, 5s chunks")
    print("=" * 70)
    run_multiworker_test(3, [eng_short, eng_simple, eng_hard], chunk_sec=5.0)

    # ============================================================
    # Single worker vs batch comparison for same files
    # ============================================================
    print("\n" + "=" * 70)
    print("  TEST 7: 1 worker handling 3 streams SEQUENTIALLY (for comparison)")
    print("=" * 70)
    from qwen_asr import Qwen3ASRModel
    model = load_model()
    model.transcribe(audio=AUDIO_FILES["simplest-short"], language=None)
    print(f"  Model loaded. VRAM: {smi()} MB")

    print(f"\n  Running 3 streams sequentially on 1 model...")
    seq_results = []
    for name, path in [eng_short, eng_simple, eng_hard]:
        samples, sr = sf.read(path)
        if samples.ndim > 1:
            samples = samples[:, 0]
        total_duration = len(samples) / SAMPLE_RATE
        chunk_samples = int(2.0 * SAMPLE_RATE)
        chunk_sec = 2.0

        gt_result = model.transcribe(audio=path, language=None)
        gt_text = gt_result[0].text.strip()
        gt_words = gt_text.split()

        audio_buffer = np.array([], dtype=samples.dtype)
        stream_start = time.perf_counter()
        max_lag = 0
        pos = 0
        final_text = ""

        while pos < len(samples):
            end = min(pos + chunk_samples, len(samples))
            chunk_audio_time = end / SAMPLE_RATE
            elapsed = time.perf_counter() - stream_start
            if elapsed < chunk_audio_time:
                time.sleep(chunk_audio_time - elapsed)
            audio_buffer = np.concatenate([audio_buffer, samples[pos:end]])
            result = model.transcribe(audio=[(audio_buffer, SAMPLE_RATE)], language=None)
            wall_time = time.perf_counter() - stream_start
            lag = wall_time - chunk_audio_time
            max_lag = max(max_lag, lag)
            final_text = result[0].text.strip()
            pos = end

        total_wall = time.perf_counter() - stream_start
        matched, _ = word_diff(gt_words.copy(), final_text.split())
        retention = len(matched) / max(len(gt_words), 1) * 100
        seq_results.append((name, total_duration, total_wall, max_lag, max_lag < chunk_sec, retention, len(matched), len(gt_words)))
        print(f"  {name}: wall={total_wall:.1f}s, maxLag={max_lag:+.2f}s, "
              f"RT={'YES' if max_lag < chunk_sec else 'NO'}, words={len(matched)}/{len(gt_words)} ({retention:.0f}%)")

    # Sequential total time = sum of all wall times
    seq_total = sum(r[2] for r in seq_results)
    print(f"\n  Sequential total wall: {seq_total:.1f}s (streams run one-after-another)")
    seq_worst = max(r[3] for r in seq_results)
    print(f"  Worst lag: {seq_worst:+.2f}s")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\n\n{'='*70}")
    print(f"  FINAL SUMMARY")
    print(f"{'='*70}")
    print(f"  Single worker:     1 model instance handles streams one at a time")
    print(f"  Multi-worker:      N model instances, each handles 1 stream in parallel")
    print(f"  Key question:      Does GPU parallelism help, or do workers contend?")
    print(f"\n  Final VRAM: {smi()} MB")


if __name__ == "__main__":
    main()
