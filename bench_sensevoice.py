#!/usr/bin/env python3
"""Benchmark SenseVoice Small with streaming-sensevoice wrapper.

Tests:
1. Model loading + VRAM usage
2. Quality: transcription output on all test audio files
3. Speed: streaming RTFx (chunk-by-chunk inference timing)
4. Greedy vs beam search comparison
5. Batch (non-streaming) inference for throughput comparison
6. Chunk size sweep
"""

import sys
import os
import time
import gc

import numpy as np
import soundfile as sf
import torch

# Add streaming-sensevoice to path
sys.path.insert(0, "/home/ubuntu/dev/streaming-sensevoice")

AUDIO_DIR = "/home/ubuntu/dev/whisper-stt/scripts/audio"
AUDIO_FILES = {
    "simplest-short": os.path.join(AUDIO_DIR, "simplest-short_16k.wav"),  # ~12s
    "simple": os.path.join(AUDIO_DIR, "simple_16k.wav"),  # ~30s
    "hard": os.path.join(AUDIO_DIR, "hard_16k.wav"),  # ~32s
    "hindi": os.path.join(AUDIO_DIR, "hindi_16k.wav"),  # ~16s
}


def get_gpu_mem_mb():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return torch.cuda.memory_allocated() / 1024 / 1024
    return 0


def nvidia_smi_used_mb():
    import subprocess
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True
        )
        return int(result.stdout.strip())
    except:
        return 0


def benchmark_streaming(model, audio_path, name):
    """Run streaming inference on one file, measure timings."""
    samples, sr = sf.read(audio_path)
    if samples.ndim > 1:
        samples = samples[:, 0]
    audio_duration = len(samples) / sr
    samples_int = (samples * 32768).tolist()

    model.reset()

    step = int(0.1 * sr)  # 100ms chunks
    chunk_times = []
    results = []
    first_text_time = None

    total_start = time.perf_counter()
    for i in range(0, len(samples_int), step):
        is_last = i + step >= len(samples_int)
        chunk = samples_int[i: i + step]

        chunk_start = time.perf_counter()
        for res in model.streaming_inference(chunk, is_last):
            chunk_end = time.perf_counter()
            chunk_times.append(chunk_end - chunk_start)
            if res["text"].strip() and first_text_time is None:
                first_text_time = chunk_end - total_start
            results.append(res)
    total_end = time.perf_counter()

    total_time = total_end - total_start
    rtfx = audio_duration / total_time if total_time > 0 else float('inf')
    final_text = results[-1]["text"] if results else ""

    print(f"\n{'='*70}")
    print(f"  {name} ({audio_duration:.1f}s)")
    print(f"{'='*70}")
    print(f"  Total inference:  {total_time:.3f}s")
    print(f"  RTFx:             {rtfx:.1f}x")
    if first_text_time is not None:
        print(f"  TTFT:             {first_text_time*1000:.0f}ms")
    else:
        print(f"  TTFT:             N/A")
    print(f"  Chunks processed: {len(chunk_times)}")
    if chunk_times:
        print(f"  Avg chunk time:   {np.mean(chunk_times)*1000:.1f}ms")
        print(f"  Max chunk time:   {np.max(chunk_times)*1000:.1f}ms")
        print(f"  Min chunk time:   {np.min(chunk_times)*1000:.1f}ms")
    print(f"  Results yielded:  {len(results)}")
    print(f"  Final text:       {final_text[:200]}")

    return {
        "name": name,
        "duration": audio_duration,
        "total_time": total_time,
        "rtfx": rtfx,
        "ttft": first_text_time,
        "final_text": final_text,
        "n_results": len(results),
    }


def main():
    from streaming_sensevoice import StreamingSenseVoice

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()}")

    # ---- 1. Model Loading & VRAM ----
    print("\n" + "="*70)
    print("  MODEL LOADING & VRAM")
    print("="*70)

    mem_before = get_gpu_mem_mb()
    smi_before = nvidia_smi_used_mb()

    load_start = time.perf_counter()
    model = StreamingSenseVoice(
        language="auto",
        beam_size=1,
        device=device,
    )
    load_time = time.perf_counter() - load_start

    mem_after = get_gpu_mem_mb()
    smi_after = nvidia_smi_used_mb()

    print(f"  Load time:         {load_time:.2f}s")
    print(f"  VRAM (torch alloc): {mem_after - mem_before:.0f} MB")
    print(f"  VRAM (nvidia-smi):  {smi_after - smi_before:.0f} MB")
    print(f"  Total GPU used:    {smi_after} MB")

    # ---- 2. Warmup ----
    print("\n  Warming up...")
    samples, sr = sf.read(AUDIO_FILES["simplest-short"])
    samples_int = (samples * 32768).tolist()
    step = int(0.1 * sr)
    for _ in range(3):
        model.reset()
        for i in range(0, len(samples_int), step):
            is_last = i + step >= len(samples_int)
            for res in model.streaming_inference(samples_int[i:i+step], is_last):
                pass
    if device == "cuda":
        torch.cuda.synchronize()
    print("  Warmup complete.")

    # ---- 3. Greedy Streaming Benchmark ----
    print("\n" + "="*70)
    print("  STREAMING BENCHMARK - GREEDY (beam_size=1)")
    print("="*70)

    greedy_results = {}
    for name, path in AUDIO_FILES.items():
        greedy_results[name] = benchmark_streaming(model, path, name)

    # ---- 4. Beam Search Streaming Benchmark ----
    print("\n" + "="*70)
    print("  STREAMING BENCHMARK - BEAM SEARCH (beam_size=3)")
    print("="*70)

    model_beam = StreamingSenseVoice(
        language="auto",
        beam_size=3,
        device=device,
    )
    # Warmup beam
    model_beam.reset()
    for i in range(0, len(samples_int), step):
        is_last = i + step >= len(samples_int)
        for res in model_beam.streaming_inference(samples_int[i:i+step], is_last):
            pass

    beam_results = {}
    for name, path in AUDIO_FILES.items():
        beam_results[name] = benchmark_streaming(model_beam, path, name)

    # ---- 5. Non-streaming batch inference ----
    print("\n" + "="*70)
    print("  BATCH (NON-STREAMING) BENCHMARK via FunASR AutoModel")
    print("="*70)

    batch_results = {}
    try:
        from funasr import AutoModel
        batch_model = AutoModel(model="iic/SenseVoiceSmall", device=device)

        for name, path in AUDIO_FILES.items():
            samples_tmp, sr_tmp = sf.read(path)
            if samples_tmp.ndim > 1:
                samples_tmp = samples_tmp[:, 0]
            audio_duration = len(samples_tmp) / sr_tmp

            # Warmup
            batch_model.generate(input=path, language="auto")

            times = []
            text = ""
            for _ in range(3):
                start = time.perf_counter()
                res = batch_model.generate(input=path, language="auto")
                elapsed = time.perf_counter() - start
                times.append(elapsed)
                text = res[0]["text"]

            avg_time = np.mean(times)
            rtfx = audio_duration / avg_time

            print(f"\n  {name} ({audio_duration:.1f}s):")
            print(f"    Avg time: {avg_time:.3f}s | RTFx: {rtfx:.1f}x")
            print(f"    Text: {text[:200]}")
            batch_results[name] = {"duration": audio_duration, "time": avg_time, "rtfx": rtfx, "text": text}
    except Exception as e:
        import traceback
        print(f"  Batch inference failed: {e}")
        traceback.print_exc()

    # ---- 6. Chunk size sweep ----
    print("\n" + "="*70)
    print("  CHUNK SIZE SWEEP (simplest-short)")
    print("="*70)

    test_path = AUDIO_FILES["simplest-short"]
    samples_test, sr_test = sf.read(test_path)
    if samples_test.ndim > 1:
        samples_test = samples_test[:, 0]
    audio_dur = len(samples_test) / sr_test
    samples_test_int = (samples_test * 32768).tolist()
    step_test = int(0.1 * sr_test)

    for chunk_size in [5, 10, 20, 40]:
        try:
            m = StreamingSenseVoice(
                language="auto",
                beam_size=1,
                chunk_size=chunk_size,
                device=device,
            )
            # Warmup
            m.reset()
            for i in range(0, len(samples_test_int), step_test):
                is_last = i + step_test >= len(samples_test_int)
                for res in m.streaming_inference(samples_test_int[i:i+step_test], is_last):
                    pass

            # Timed run
            m.reset()
            start = time.perf_counter()
            final_text = ""
            for i in range(0, len(samples_test_int), step_test):
                is_last = i + step_test >= len(samples_test_int)
                for res in m.streaming_inference(samples_test_int[i:i+step_test], is_last):
                    final_text = res["text"]
            elapsed = time.perf_counter() - start
            rtfx = audio_dur / elapsed
            print(f"  chunk_size={chunk_size:3d}: {elapsed:.3f}s, RTFx={rtfx:.1f}x, text=\"{final_text[:80]}\"")
        except Exception as e:
            print(f"  chunk_size={chunk_size:3d}: ERROR - {e}")

    # ---- SUMMARY ----
    print("\n" + "="*70)
    print("  FINAL SUMMARY")
    print("="*70)

    print(f"\n  {'File':<20} {'Duration':>8} {'Greedy RTFx':>12} {'Beam RTFx':>12} {'Batch RTFx':>12}")
    print(f"  {'-'*20} {'-'*8} {'-'*12} {'-'*12} {'-'*12}")
    for name in AUDIO_FILES:
        dur = greedy_results[name]["duration"]
        g = greedy_results[name]["rtfx"]
        b = beam_results[name]["rtfx"]
        ba = batch_results.get(name, {}).get("rtfx", 0)
        print(f"  {name:<20} {dur:>7.1f}s {g:>11.1f}x {b:>11.1f}x {ba:>11.1f}x")

    print(f"\n  VRAM delta: {smi_after - smi_before} MB")
    print(f"  Model load: {load_time:.1f}s")
    print(f"  Final GPU: {nvidia_smi_used_mb()} MB")


if __name__ == "__main__":
    main()
