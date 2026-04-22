#!/usr/bin/env python3
"""Whisper turbo CPU concurrent streams benchmark."""
import time, threading, queue
import numpy as np
from faster_whisper import WhisperModel
import soundfile as sf

audio_file = '/home/ubuntu/dev/whisper-stt/scripts/audio/simplest-short_16k.wav'
samples, sr = sf.read(audio_file)
audio_dur = len(samples) / sr

print('Loading whisper-large-v3-turbo on CPU (int8)...')
model = WhisperModel('large-v3-turbo', device='cpu', compute_type='int8', cpu_threads=8)

# Warmup
segs, _ = model.transcribe(audio_file, beam_size=1, language='en')
for s in segs: pass
print(f'Warmup done. Audio: {audio_dur:.1f}s\n')

def run_stream(stream_id, results_q):
    try:
        t0 = time.perf_counter()
        segs, _ = model.transcribe(audio_file, beam_size=1, language='en')
        text = ' '.join(s.text.strip() for s in segs)
        elapsed = time.perf_counter() - t0
        rtfx = audio_dur / elapsed
        results_q.put(dict(id=stream_id, ok=True, elapsed=elapsed, rtfx=rtfx))
    except Exception as e:
        results_q.put(dict(id=stream_id, ok=False, error=str(e)))

hdr = f"{'Streams':>8}  {'RTFx min':>9}  {'RTFx med':>9}  {'RTFx max':>9}  {'Wall':>7}  {'Realtime':>9}  {'Throughput':>10}"
print(hdr)
print("-" * len(hdr))

for n in [1, 2, 3, 4, 5, 8, 10]:
    rq = queue.Queue()
    threads = []
    wall_start = time.perf_counter()
    for i in range(n):
        t = threading.Thread(target=run_stream, args=(i, rq))
        threads.append(t)
        t.start()
    for t in threads:
        t.join()
    wall_time = time.perf_counter() - wall_start

    results = []
    while not rq.empty():
        results.append(rq.get())

    oks = [r for r in results if r['ok']]
    rtfxs = [r['rtfx'] for r in oks]
    rt_count = sum(1 for r in oks if r['rtfx'] >= 1.0)
    throughput = len(oks) * audio_dur / wall_time

    print(f"{n:>8}  {min(rtfxs):>9.1f}  {np.median(rtfxs):>9.1f}  {max(rtfxs):>9.1f}  {wall_time:>6.1f}s  {rt_count:>4}/{n:<4}  {throughput:>9.1f}x")
