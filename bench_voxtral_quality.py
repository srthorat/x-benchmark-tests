#!/usr/bin/env python3
"""Voxtral Realtime quality test using Transformers (offline, no vLLM needed)."""

import time
import torch
import wave
import struct
import gc
import subprocess

def get_vram():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True)
    return int(r.stdout.strip())

AUDIO_DIR = "/home/ubuntu/dev/whisper-stt/scripts/audio"

FILES = [
    ("simplest-short_16k.wav", "Short simple English"),
    ("simple_16k.wav",         "Simple English"),
    ("hard_16k.wav",           "Hard names English"),
    ("hindi_16k.wav",          "Hindi speech"),
]

def get_duration(path):
    with wave.open(path, 'rb') as w:
        return w.getnframes() / w.getframerate()

def load_audio_mono(path, target_sr=24000):
    """Load wav, convert to mono float32 at target_sr."""
    import librosa
    audio, sr = librosa.load(path, sr=target_sr, mono=True)
    return audio

print("="*60)
print("Voxtral Mini 4B Realtime - Quality + Latency (Transformers)")
print("="*60)

vram_before = get_vram()
print(f"VRAM before load: {vram_before} MB")

print("\nLoading model via Transformers...")
t0 = time.perf_counter()

from transformers import VoxtralRealtimeForConditionalGeneration, AutoProcessor
from mistral_common.tokens.tokenizers.audio import Audio

repo_id = "mistralai/Voxtral-Mini-4B-Realtime-2602"
processor = AutoProcessor.from_pretrained(repo_id)
model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
    repo_id, device_map="auto", torch_dtype=torch.bfloat16
)

load_time = time.perf_counter() - t0
vram_after_load = get_vram()
print(f"Model loaded in {load_time:.1f}s")
print(f"VRAM after load: {vram_after_load} MB (+{vram_after_load - vram_before} MB)")

# Warmup
print("\nWarmup inference...")
audio = Audio.from_file(f"{AUDIO_DIR}/{FILES[0][0]}", strict=False)
audio.resample(processor.feature_extractor.sampling_rate)
inputs = processor(audio.audio_array, return_tensors="pt")
inputs = inputs.to(model.device, dtype=model.dtype)
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=256)
_ = processor.batch_decode(outputs, skip_special_tokens=True)
print("Warmup done.")

# Benchmark each file
print(f"\n{'='*60}")
print("File-by-file quality + latency")
print(f"{'='*60}")

results = []
for fname, label in FILES:
    path = f"{AUDIO_DIR}/{fname}"
    dur = get_duration(path)

    audio = Audio.from_file(path, strict=False)
    audio.resample(processor.feature_extractor.sampling_rate)
    inputs = processor(audio.audio_array, return_tensors="pt")
    inputs = inputs.to(model.device, dtype=model.dtype)

    # Run 3 times
    times = []
    text = ""
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=512)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        text = processor.batch_decode(outputs, skip_special_tokens=True)[0]

    avg = sum(times) / len(times)
    rtfx = dur / avg if avg > 0 else 0
    vram_now = get_vram()

    print(f"\n  [{label}] {fname}")
    print(f"  Duration: {dur:.1f}s | Latency: {avg*1000:.0f}ms | RTFx: {rtfx:.1f} | VRAM: {vram_now}MB")
    print(f"  Transcript: {text[:300]}")
    results.append({"file": fname, "label": label, "duration": dur, 
                     "latency_ms": avg*1000, "rtfx": rtfx, "text": text})

# Summary
print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
print(f"Model VRAM: {vram_after_load - vram_before} MB")
for r in results:
    print(f"  {r['label']:25s} {r['duration']:5.1f}s -> {r['latency_ms']:7.0f}ms  RTFx={r['rtfx']:5.1f}")

# Cleanup
del model, processor
gc.collect()
torch.cuda.empty_cache()
print(f"\nVRAM after cleanup: {get_vram()} MB")
