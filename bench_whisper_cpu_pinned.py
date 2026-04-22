#!/usr/bin/env python3
"""Test multiple Whisper CPU instances, each pinned to separate cores."""
import time, os, threading, queue
import numpy as np
from faster_whisper import WhisperModel
import soundfile as sf

audio_file = '/home/ubuntu/dev/whisper-stt/scripts/audio/simplest-short_16k.wav'
samples, sr = sf.read(audio_file)
audio_dur = len(samples) / sr
n_cpus = os.cpu_count()

print(f"Audio: {audio_dur:.1f}s | CPUs: {n_cpus}")
print()

# Single-core: 0.5x RTFx (not realtime)
# 2 cores: 1.0x (barely realtime)
# 4 cores: 1.8x
# 8 cores: 1.8x (no gain beyond 4)

# Test: N instances × (8/N) threads each, pinned to separate core sets
configs = [
    (1, 8, "1 instance × 8 threads"),
    (2, 4, "2 instances × 4 threads"),
    (4, 2, "4 instances × 2 threads"),
    (8, 1, "8 instances × 1 thread"),
]

def run_worker(worker_id, model, cores, results_q):
    """Pin to specific cores and run transcription."""
    os.sched_setaffinity(0, cores)
    try:
        # Warmup
        segs, _ = model.transcribe(audio_file, beam_size=1, language='en')
        for s in segs: pass

        t0 = time.perf_counter()
        segs, _ = model.transcribe(audio_file, beam_size=1, language='en')
        text = ' '.join(s.text.strip() for s in segs)
        elapsed = time.perf_counter() - t0
        rtfx = audio_dur / elapsed
        results_q.put(dict(id=worker_id, ok=True, elapsed=elapsed, rtfx=rtfx))
    except Exception as e:
        results_q.put(dict(id=worker_id, ok=False, error=str(e)))

hdr = f"{'Config':<30} {'RTFx/inst':>10} {'RTFx min':>10} {'RTFx max':>10} {'Wall':>8} {'RT?':>6} {'Throughput':>11}"
print(hdr)
print("-" * len(hdr))

for n_inst, n_threads, label in configs:
    # Create separate model instances
    models = []
    for i in range(n_inst):
        m = WhisperModel('large-v3-turbo', device='cpu', compute_type='int8', cpu_threads=n_threads)
        models.append(m)

    # Assign core sets
    all_cores = list(range(n_cpus))
    cores_per_inst = n_cpus // n_inst

    rq = queue.Queue()
    threads = []
    wall_start = time.perf_counter()
    for i in range(n_inst):
        core_set = set(all_cores[i * cores_per_inst : (i + 1) * cores_per_inst])
        t = threading.Thread(target=run_worker, args=(i, models[i], core_set, rq))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()
    wall_time = time.perf_counter() - wall_start

    results = []
    while not rq.empty():
        results.append(rq.get())

    oks = [r for r in results if r['ok']]
    if oks:
        rtfxs = [r['rtfx'] for r in oks]
        rt_count = sum(1 for x in rtfxs if x >= 1.0)
        throughput = len(oks) * audio_dur / wall_time
        print(f"{label:<30} {np.median(rtfxs):>10.2f} {min(rtfxs):>10.2f} {max(rtfxs):>10.2f} {wall_time:>7.1f}s {rt_count:>3}/{n_inst:<2} {throughput:>10.1f}x")
    else:
        errs = [r.get('error','?') for r in results if not r['ok']]
        print(f"{label:<30} FAILED: {errs[0][:60]}")

    del models

# Reset affinity
os.sched_setaffinity(0, set(range(n_cpus)))
