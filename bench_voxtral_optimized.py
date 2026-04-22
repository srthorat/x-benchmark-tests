#!/usr/bin/env python3
"""Voxtral Realtime 4B – optimized latency & concurrency benchmark on L4 GPU.

Tests:
  1. Baseline Transformers inference (BF16, eager)
  2. torch.compile'd model 
  3. Concurrent requests (1, 2, 3 streams)
"""

import os, sys, time, json, torch, gc, subprocess
import numpy as np
from pathlib import Path

import transformers
print(f"transformers version: {transformers.__version__}")

AUDIO_DIR = Path("/home/ubuntu/dev/whisper-stt/scripts/audio")
MODEL_ID  = "mistralai/Voxtral-Mini-4B-Realtime-2602"
DEVICE    = "cuda"
RUNS      = 3

FILES = [
    ("simplest-short_16k.wav", 12.1),
    ("simple_16k.wav",         29.6),
    ("hard_16k.wav",           32.2),
    ("hindi_16k.wav",          16.1),
]


def gpu_mem():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True)
    return int(r.stdout.strip())


def load_model():
    from transformers import VoxtralRealtimeForConditionalGeneration, AutoProcessor
    print(f"\nGPU mem before load: {gpu_mem()} MB")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    mem = gpu_mem()
    print(f"GPU mem after load:  {mem} MB")
    return model, processor


def prepare_inputs(processor, audio_path: str, model_device, model_dtype):
    """Load audio and prepare model inputs."""
    from mistral_common.tokens.tokenizers.audio import Audio
    audio = Audio.from_file(audio_path, strict=False)
    audio.resample(processor.feature_extractor.sampling_rate)
    inputs = processor(audio.audio_array, return_tensors="pt")
    inputs = inputs.to(model_device, dtype=model_dtype)
    return inputs


def transcribe(model, processor, audio_path: str, inputs=None):
    """Transcribe a single file and return (text, elapsed_seconds)."""
    if inputs is None:
        inputs = prepare_inputs(processor, audio_path, model.device, model.dtype)
    
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=512)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    text = processor.batch_decode(output_ids, skip_special_tokens=True)[0]
    return text.strip(), elapsed


def benchmark_single(model, processor, label="baseline"):
    """Run single-stream latency benchmark."""
    print(f"\n{'='*70}")
    print(f"SINGLE-STREAM LATENCY – {label}")
    print(f"{'='*70}")
    
    results = []
    for fname, duration in FILES:
        fpath = str(AUDIO_DIR / fname)
        # Pre-process once
        inputs = prepare_inputs(processor, fpath, model.device, model.dtype)
        
        times = []
        text = ""
        for r in range(RUNS):
            text, elapsed = transcribe(model, processor, fpath, inputs=inputs)
            times.append(elapsed)
            if r == 0:
                print(f"\n  {fname} ({duration}s audio):")
                print(f"    Transcript: {text[:150]}...")
        
        avg = np.mean(times)
        std = np.std(times)
        rtfx = duration / avg
        results.append({
            "file": fname, "audio_s": duration,
            "avg_ms": avg * 1000, "std_ms": std * 1000,
            "rtfx": rtfx, "text": text
        })
        print(f"    Latency: {avg*1000:.0f} +/- {std*1000:.0f} ms  |  RTFx: {rtfx:.2f}x")
    
    return results


def benchmark_concurrent(model, processor):
    """Test concurrent stream processing via threading."""
    import threading
    
    print(f"\n{'='*70}")
    print(f"CONCURRENT STREAMS (threading)")
    print(f"{'='*70}")
    
    test_file = str(AUDIO_DIR / "simplest-short_16k.wav")
    test_duration = 12.1
    
    results = {}
    for n_streams in [1, 2, 3]:
        stream_times = []
        errors = []
        
        def worker(idx):
            try:
                # Each thread prepares its own inputs to avoid shared tensor issues
                inputs = prepare_inputs(processor, test_file, model.device, model.dtype)
                _, elapsed = transcribe(model, processor, test_file, inputs=inputs)
                stream_times.append((idx, elapsed))
            except Exception as e:
                errors.append((idx, str(e)))
        
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_streams)]
        wall_t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall_elapsed = time.perf_counter() - wall_t0
        
        if errors:
            print(f"\n  {n_streams} streams: ERRORS: {errors}")
            results[n_streams] = {"errors": errors}
        else:
            throughput = (n_streams * test_duration) / wall_elapsed
            max_latency = max(t for _, t in stream_times)
            avg_latency = np.mean([t for _, t in stream_times])
            print(f"\n  {n_streams} streams:")
            print(f"    Wall time: {wall_elapsed:.1f}s  |  Avg latency: {avg_latency:.1f}s  |  Max: {max_latency:.1f}s")
            print(f"    Throughput: {throughput:.2f} audio-sec/wall-sec")
            results[n_streams] = {
                "wall_s": wall_elapsed, "avg_latency_s": avg_latency,
                "max_latency_s": max_latency, "throughput_rtfx": throughput
            }
    
    return results


if __name__ == "__main__":
    # Phase 1: Load model
    model, processor = load_model()
    
    # Phase 2: Warmup
    print("\nWarmup inference...")
    warmup_file = str(AUDIO_DIR / "simplest-short_16k.wav")
    text, _ = transcribe(model, processor, warmup_file)
    print(f"  Warmup transcript: {text[:80]}...")
    
    # Phase 3: Baseline single-stream
    baseline_results = benchmark_single(model, processor, "BF16 eager")
    
    # Phase 4: torch.compile (try it)
    print(f"\n{'='*70}")
    print("TORCH.COMPILE ATTEMPT")
    print(f"{'='*70}")
    compiled_results = None
    try:
        print("  Compiling model (mode=reduce-overhead)...")
        compiled_model = torch.compile(model, mode="reduce-overhead")
        # Warmup compile
        print("  Warmup compile run...")
        text, elapsed = transcribe(compiled_model, processor, warmup_file)
        print(f"  Compile warmup: {elapsed:.1f}s – {text[:80]}...")
        # Second warmup (first might just trace)
        text, elapsed = transcribe(compiled_model, processor, warmup_file)
        print(f"  Compile warmup 2: {elapsed:.1f}s")
        compiled_results = benchmark_single(compiled_model, processor, "torch.compile")
    except Exception as e:
        print(f"  torch.compile FAILED: {e}")
    
    # Phase 5: Concurrent streams
    concurrent_results = benchmark_concurrent(model, processor)
    
    # Phase 6: Summary
    print(f"\n{'='*70}")
    print(f"FINAL SUMMARY – Voxtral Mini 4B Realtime on NVIDIA L4")
    print(f"{'='*70}")
    print(f"Model: {MODEL_ID}")
    print(f"GPU: NVIDIA L4 (23 GB VRAM)")
    print(f"VRAM used: {gpu_mem()} MB")
    print(f"Precision: BF16")
    print(f"\nSingle-stream baseline (BF16 eager):")
    for r in baseline_results:
        print(f"  {r['file']:30s}  {r['avg_ms']:7.0f} +/- {r['std_ms']:4.0f} ms  RTFx {r['rtfx']:.2f}x")
    if compiled_results:
        print(f"\nSingle-stream torch.compile:")
        for r in compiled_results:
            print(f"  {r['file']:30s}  {r['avg_ms']:7.0f} +/- {r['std_ms']:4.0f} ms  RTFx {r['rtfx']:.2f}x")
    print(f"\nConcurrency ({FILES[0][0]}, {FILES[0][1]}s audio):")
    for n, r in concurrent_results.items():
        if "errors" in r:
            print(f"  {n} stream(s): FAILED – {r['errors']}")
        else:
            print(f"  {n} stream(s): wall={r['wall_s']:.1f}s  avg_lat={r['avg_latency_s']:.1f}s  throughput={r['throughput_rtfx']:.2f}x")
    
    print("\nDone.")
