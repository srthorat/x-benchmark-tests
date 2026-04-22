#!/usr/bin/env python3
"""Qwen3-ASR-0.6B: Production Batch Queue Simulation

Simulates the production architecture for 100+ concurrent streams:
- N sessions, each playing audio at real-time pace
- VAD detects utterance boundaries (simulated with known audio files)
- Completed utterances go into a shared queue
- 1 model instance drains the queue in batches
- Measures: end-to-end latency, throughput, word retention, VRAM

Architecture:
  N session threads --> shared queue --> 1 batch worker --> results
"""

import os
import sys
import time
import threading
import queue
import random
import numpy as np
import soundfile as sf
import torch
import subprocess
import gc
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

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
    return matched, ref_set  # matched, missed


@dataclass
class Utterance:
    session_id: int
    utterance_id: int
    audio_path: str
    file_name: str
    samples: np.ndarray
    duration: float
    enqueue_time: float
    gt_text: str = ""
    gt_words: int = 0


@dataclass
class TranscriptResult:
    session_id: int
    utterance_id: int
    file_name: str
    duration: float
    text: str
    enqueue_time: float
    dequeue_time: float
    done_time: float
    batch_size: int
    gt_text: str = ""


def load_audio_data():
    data = {}
    for name, path in AUDIO_FILES.items():
        samples, sr = sf.read(path)
        if samples.ndim > 1:
            samples = samples[:, 0]
        duration = len(samples) / SAMPLE_RATE
        data[name] = {"samples": samples, "duration": duration, "path": path}
    return data


def session_thread(
    session_id, utterance_schedule, audio_data, gt_texts,
    utterance_queue, start_event,
):
    start_event.wait()
    for utt_idx, (file_name, pre_delay) in enumerate(utterance_schedule):
        if pre_delay > 0:
            time.sleep(pre_delay)
        ad = audio_data[file_name]
        # Simulate real-time audio arrival
        time.sleep(ad["duration"])
        enqueue_time = time.perf_counter()
        utt = Utterance(
            session_id=session_id,
            utterance_id=utt_idx,
            audio_path=ad["path"],
            file_name=file_name,
            samples=ad["samples"],
            duration=ad["duration"],
            enqueue_time=enqueue_time,
            gt_text=gt_texts[file_name],
            gt_words=len(gt_texts[file_name].split()),
        )
        utterance_queue.put(utt)


def batch_worker(
    model, utterance_queue, results_list, results_lock,
    stop_event, max_batch_size=32, max_wait_ms=100, stats=None,
):
    while not stop_event.is_set() or not utterance_queue.empty():
        batch = []
        try:
            utt = utterance_queue.get(timeout=max_wait_ms / 1000.0)
            batch.append(utt)
        except queue.Empty:
            continue

        while len(batch) < max_batch_size:
            try:
                utt = utterance_queue.get_nowait()
                batch.append(utt)
            except queue.Empty:
                break

        if not batch:
            continue

        dequeue_time = time.perf_counter()
        audio_inputs = [(u.samples, SAMPLE_RATE) for u in batch]

        infer_start = time.perf_counter()
        transcripts = model.transcribe(audio=audio_inputs, language=None)
        infer_time = time.perf_counter() - infer_start
        done_time = time.perf_counter()

        with results_lock:
            for utt, tr in zip(batch, transcripts):
                result = TranscriptResult(
                    session_id=utt.session_id,
                    utterance_id=utt.utterance_id,
                    file_name=utt.file_name,
                    duration=utt.duration,
                    text=tr.text.strip(),
                    enqueue_time=utt.enqueue_time,
                    dequeue_time=dequeue_time,
                    done_time=done_time,
                    batch_size=len(batch),
                    gt_text=utt.gt_text,
                )
                results_list.append(result)

            if stats is not None:
                stats["total_batches"] = stats.get("total_batches", 0) + 1
                stats["total_infer_time"] = stats.get("total_infer_time", 0) + infer_time
                stats["total_utterances"] = stats.get("total_utterances", 0) + len(batch)
                bs = stats.get("batch_sizes", [])
                bs.append(len(batch))
                stats["batch_sizes"] = bs
                try:
                    stats["max_vram"] = max(stats.get("max_vram", 0), smi())
                except:
                    pass


def run_production_test(
    model, n_sessions, utterances_per_session,
    audio_pool, audio_data, gt_texts,
    max_batch_size=32,
    pre_delay_range=(0.5, 2.0),
    stagger_range=(0.0, 3.0),
):
    print(f"\n{'#'*70}")
    print(f"  PRODUCTION TEST: {n_sessions} sessions x {utterances_per_session} utterances")
    print(f"  Audio pool: {audio_pool}, batch_max: {max_batch_size}")
    print(f"{'#'*70}")

    random.seed(42)
    schedules = []
    total_audio_time = 0
    for sid in range(n_sessions):
        schedule = []
        stagger = random.uniform(*stagger_range)
        for uid in range(utterances_per_session):
            fname = random.choice(audio_pool)
            delay = stagger if uid == 0 else random.uniform(*pre_delay_range)
            schedule.append((fname, delay))
            total_audio_time += audio_data[fname]["duration"]
        schedules.append(schedule)

    total_utterances = n_sessions * utterances_per_session
    avg_duration = total_audio_time / total_utterances
    print(f"  Total utterances: {total_utterances}")
    print(f"  Total audio: {total_audio_time:.1f}s ({total_audio_time/60:.1f}min)")
    print(f"  Avg utterance: {avg_duration:.1f}s")
    print(f"  VRAM before: {smi()} MB")

    utt_queue = queue.Queue()
    results_list = []
    results_lock = threading.Lock()
    start_event = threading.Event()
    stop_event = threading.Event()
    stats = {"max_vram": smi()}

    worker = threading.Thread(
        target=batch_worker,
        args=(model, utt_queue, results_list, results_lock, stop_event,
              max_batch_size, 100, stats),
        daemon=True,
    )
    worker.start()

    threads = []
    for sid in range(n_sessions):
        t = threading.Thread(
            target=session_thread,
            args=(sid, schedules[sid], audio_data, gt_texts, utt_queue, start_event),
        )
        threads.append(t)
        t.start()

    test_start = time.perf_counter()
    start_event.set()

    for t in threads:
        t.join()

    # Wait for queue to drain
    deadline = time.perf_counter() + 60  # 60s timeout
    while not utt_queue.empty() and time.perf_counter() < deadline:
        time.sleep(0.1)
    time.sleep(1.0)
    stop_event.set()
    worker.join(timeout=30)

    test_wall = time.perf_counter() - test_start

    # ── Analyze results ──────────────────────────────────────────
    print(f"\n  {'='*60}")
    print(f"  RESULTS: {n_sessions} sessions x {utterances_per_session} utterances")
    print(f"  {'='*60}")

    if len(results_list) < total_utterances:
        print(f"  WARNING: Only {len(results_list)}/{total_utterances} utterances completed!")

    queue_waits = []
    e2e_latencies = []
    for r in results_list:
        queue_waits.append(r.dequeue_time - r.enqueue_time)
        e2e_latencies.append(r.done_time - r.enqueue_time)

    queue_waits.sort()
    e2e_latencies.sort()

    def pct(arr, p):
        idx = min(int(len(arr) * p / 100), len(arr) - 1)
        return arr[idx]

    print(f"\n  Timing:")
    print(f"    Test wall time:     {test_wall:.1f}s")
    print(f"    Total audio:        {total_audio_time:.1f}s")
    print(f"    Throughput:         {total_audio_time/test_wall:.1f}x real-time")
    print(f"    Utterances/sec:    {len(results_list)/test_wall:.1f}")

    print(f"\n  Queue wait (enqueue -> batch start):")
    print(f"    Min:    {min(queue_waits)*1000:.0f}ms")
    print(f"    P50:    {pct(queue_waits, 50)*1000:.0f}ms")
    print(f"    P90:    {pct(queue_waits, 90)*1000:.0f}ms")
    print(f"    P99:    {pct(queue_waits, 99)*1000:.0f}ms")
    print(f"    Max:    {max(queue_waits)*1000:.0f}ms")

    print(f"\n  End-to-end latency (VAD endpoint -> transcript):")
    print(f"    Min:    {min(e2e_latencies)*1000:.0f}ms")
    print(f"    P50:    {pct(e2e_latencies, 50)*1000:.0f}ms")
    print(f"    P90:    {pct(e2e_latencies, 90)*1000:.0f}ms")
    print(f"    P99:    {pct(e2e_latencies, 99)*1000:.0f}ms")
    print(f"    Max:    {max(e2e_latencies)*1000:.0f}ms")

    batch_sizes = stats.get("batch_sizes", [])
    if batch_sizes:
        print(f"\n  Batching:")
        print(f"    Total batches:     {len(batch_sizes)}")
        print(f"    Avg batch size:    {sum(batch_sizes)/len(batch_sizes):.1f}")
        print(f"    Max batch size:    {max(batch_sizes)}")
        print(f"    Total infer time:  {stats.get('total_infer_time', 0):.1f}s")
        print(f"    Avg infer/batch:   {stats.get('total_infer_time', 0)/len(batch_sizes)*1000:.0f}ms")

    # Word retention
    total_matched = 0
    total_gt = 0
    mismatches = []
    for r in results_list:
        gt_w = r.gt_text.split()
        hyp_w = r.text.split()
        matched, missed = word_diff(gt_w, hyp_w)
        total_matched += len(matched)
        total_gt += len(gt_w)
        if missed:
            mismatches.append((r.session_id, r.file_name, len(missed), missed[:5]))

    retention = total_matched / max(total_gt, 1) * 100
    print(f"\n  Word retention:")
    print(f"    Total words:       {total_gt}")
    print(f"    Matched:           {total_matched}")
    print(f"    Retention:         {retention:.1f}%")
    if mismatches:
        print(f"    Mismatches:        {len(mismatches)}")
        for sid, fn, n, words in mismatches[:5]:
            print(f"      S{sid} {fn}: missed {n}: {words}")
    else:
        print(f"    Mismatches:        NONE")

    print(f"\n  VRAM peak:           {stats.get('max_vram', 0)} MB")

    # Sample sessions
    session_utts = {}
    for r in results_list:
        session_utts.setdefault(r.session_id, []).append(r)

    print(f"\n  Sample sessions (first 5):")
    for sid in sorted(session_utts.keys())[:5]:
        utts = session_utts[sid]
        lats = [r.done_time - r.enqueue_time for r in utts]
        print(f"    S{sid:3d}: {len(utts)} utts, avg {sum(lats)/len(lats)*1000:.0f}ms, max {max(lats)*1000:.0f}ms")

    return {
        "n_sessions": n_sessions,
        "total_utterances": len(results_list),
        "test_wall": test_wall,
        "total_audio": total_audio_time,
        "throughput_rtx": total_audio_time / test_wall,
        "e2e_p50_ms": pct(e2e_latencies, 50) * 1000,
        "e2e_p99_ms": pct(e2e_latencies, 99) * 1000,
        "e2e_max_ms": max(e2e_latencies) * 1000,
        "word_retention": retention,
        "peak_vram": stats.get("max_vram", 0),
        "avg_batch": sum(batch_sizes) / len(batch_sizes) if batch_sizes else 0,
    }


def main():
    from qwen_asr import Qwen3ASRModel

    print("=" * 70)
    print("  Qwen3-ASR-0.6B: Production Batch Queue Simulation")
    print("=" * 70)

    print(f"\n  Loading model...")
    model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-0.6B",
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_new_tokens=512,
    )
    model.transcribe(audio=AUDIO_FILES["simplest-short"], language=None)
    print(f"  Model loaded. VRAM: {smi()} MB")

    audio_data = load_audio_data()
    for k, v in audio_data.items():
        print(f"    {k}: {v['duration']:.1f}s")

    print(f"  Computing ground truth...")
    gt_texts = {}
    for name, path in AUDIO_FILES.items():
        result = model.transcribe(audio=path, language=None)
        gt_texts[name] = result[0].text.strip()
        print(f"    {name}: {len(gt_texts[name].split())} words")

    eng_pool = ["simplest-short", "simple", "hard"]
    mixed_pool = ["simplest-short", "simple", "hard", "hindi"]

    all_results = []

    # TEST 1: 10 sessions
    r = run_production_test(
        model, n_sessions=10, utterances_per_session=1,
        audio_pool=eng_pool, audio_data=audio_data, gt_texts=gt_texts,
        stagger_range=(0.0, 2.0),
    )
    if r: all_results.append(r)

    # TEST 2: 25 sessions
    r = run_production_test(
        model, n_sessions=25, utterances_per_session=1,
        audio_pool=eng_pool, audio_data=audio_data, gt_texts=gt_texts,
        stagger_range=(0.0, 5.0),
    )
    if r: all_results.append(r)

    # TEST 3: 50 sessions
    r = run_production_test(
        model, n_sessions=50, utterances_per_session=1,
        audio_pool=eng_pool, audio_data=audio_data, gt_texts=gt_texts,
        stagger_range=(0.0, 8.0),
    )
    if r: all_results.append(r)

    # TEST 4: 100 sessions
    r = run_production_test(
        model, n_sessions=100, utterances_per_session=1,
        audio_pool=eng_pool, audio_data=audio_data, gt_texts=gt_texts,
        stagger_range=(0.0, 15.0),
    )
    if r: all_results.append(r)

    # TEST 5: 50 sessions x 2 utterances (conversation)
    r = run_production_test(
        model, n_sessions=50, utterances_per_session=2,
        audio_pool=eng_pool, audio_data=audio_data, gt_texts=gt_texts,
        stagger_range=(0.0, 5.0), pre_delay_range=(1.0, 3.0),
    )
    if r: all_results.append(r)

    # TEST 6: 100 sessions x 2 utterances
    r = run_production_test(
        model, n_sessions=100, utterances_per_session=2,
        audio_pool=eng_pool, audio_data=audio_data, gt_texts=gt_texts,
        stagger_range=(0.0, 10.0), pre_delay_range=(1.0, 3.0),
    )
    if r: all_results.append(r)

    # TEST 7: 100 sessions mixed languages
    r = run_production_test(
        model, n_sessions=100, utterances_per_session=1,
        audio_pool=mixed_pool, audio_data=audio_data, gt_texts=gt_texts,
        stagger_range=(0.0, 15.0),
    )
    if r: all_results.append(r)

    # TEST 8: 200 sessions stress test
    r = run_production_test(
        model, n_sessions=200, utterances_per_session=1,
        audio_pool=eng_pool, audio_data=audio_data, gt_texts=gt_texts,
        stagger_range=(0.0, 20.0),
    )
    if r: all_results.append(r)

    # ── Final summary ─────────────────────────────────────────────
    print(f"\n\n{'='*70}")
    print(f"  FINAL SUMMARY")
    print(f"{'='*70}")
    hdr = f"  {'Sessions':<10} {'Utts':<8} {'Wall':>8} {'Audio':>8} {'Thru':>8} {'P50':>8} {'P99':>8} {'Max':>8} {'Words':>8} {'VRAM':>6}"
    print(f"\n{hdr}")
    print(f"  {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*6}")
    for r in all_results:
        print(f"  {r['n_sessions']:<10} {r['total_utterances']:<8} "
              f"{r['test_wall']:>7.1f}s {r['total_audio']:>7.0f}s "
              f"{r['throughput_rtx']:>7.1f}x "
              f"{r['e2e_p50_ms']:>7.0f}ms {r['e2e_p99_ms']:>7.0f}ms {r['e2e_max_ms']:>7.0f}ms "
              f"{r['word_retention']:>7.1f}% {r['peak_vram']:>5}M")

    print(f"\n  Final VRAM: {smi()} MB")


if __name__ == "__main__":
    main()
