#!/usr/bin/env python3
"""Benchmark vLLM-native Qwen3-ASR on L4: single, batch, concurrent.

Tests:
1. Single 12s audio → latency
2. Single 3s chunk → latency (streaming simulation)
3. Batch of 10, 50, 100, 200 × 3s chunks
4. Concurrent simulation: N streams of 3s chunks via AsyncLLMEngine
"""

import os, sys, time, asyncio
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'

import numpy as np
import soundfile as sf
from vllm import LLM, SamplingParams

AUDIO_PATH = '/home/ubuntu/dev/whisper-stt/scripts/audio/simplest-short_16k.wav'
PROMPT_TMPL = '<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage English<asr_text>'

def load_llm():
    print('Loading vLLM Qwen3-ASR...')
    t0 = time.perf_counter()
    llm = LLM(
        model='Qwen/Qwen3-ASR-0.6B',
        gpu_memory_utilization=0.85,
        max_num_seqs=128,
        enforce_eager=True,
        dtype='bfloat16',
        max_model_len=2048,
        trust_remote_code=True,
        limit_mm_per_prompt={'audio': 1},
    )
    print(f'Loaded in {time.perf_counter()-t0:.1f}s')
    return llm

def load_audio():
    samples, sr = sf.read(AUDIO_PATH)
    if samples.ndim > 1: samples = samples[:, 0]
    return samples.astype(np.float32), sr

def make_request(audio_chunk):
    return {
        'prompt': PROMPT_TMPL,
        'multi_modal_data': {'audio': audio_chunk},
    }

def main():
    llm = load_llm()
    sp = SamplingParams(max_tokens=256, temperature=0.0)
    
    samples, sr = load_audio()
    dur = len(samples) / sr
    print(f'Full audio: {dur:.1f}s ({len(samples)} samples)')
    
    # Warmup
    print('\nWarmup...')
    llm.generate([make_request(samples[:sr*3])], sampling_params=sp)
    print('Warmup done.\n')
    
    # ── Test 1: Single full audio (12s) ──
    print('='*60)
    print('  TEST 1: Single 12s audio')
    print('='*60)
    for _ in range(3):
        t0 = time.perf_counter()
        out = llm.generate([make_request(samples)], sampling_params=sp)
        lat = time.perf_counter() - t0
        text = out[0].outputs[0].text.strip()
        print(f'  Latency: {lat:.3f}s | RTFx: {dur/lat:.1f}x | Text: {text[:80]}...')
    
    # ── Test 2: Single 3s chunk ──
    print('\n' + '='*60)
    print('  TEST 2: Single 3s chunk')
    print('='*60)
    chunk_3s = samples[:sr*3]
    for _ in range(5):
        t0 = time.perf_counter()
        out = llm.generate([make_request(chunk_3s)], sampling_params=sp)
        lat = time.perf_counter() - t0
        text = out[0].outputs[0].text.strip()
        print(f'  Latency: {lat:.3f}s | Text: {text[:60]}')
    
    # ── Test 3: Single 1s chunk ──
    print('\n' + '='*60)
    print('  TEST 3: Single 1s chunk')
    print('='*60)
    chunk_1s = samples[:sr*1]
    for _ in range(5):
        t0 = time.perf_counter()
        out = llm.generate([make_request(chunk_1s)], sampling_params=sp)
        lat = time.perf_counter() - t0
        text = out[0].outputs[0].text.strip()
        print(f'  Latency: {lat:.3f}s | Text: {text[:60]}')
    
    # ── Test 4: Batch of N × 3s chunks ──
    for batch_size in [10, 50, 100, 200]:
        print('\n' + '='*60)
        print(f'  TEST 4: Batch {batch_size} × 3s chunks')
        print('='*60)
        requests = [make_request(chunk_3s) for _ in range(batch_size)]
        t0 = time.perf_counter()
        outs = llm.generate(requests, sampling_params=sp)
        lat = time.perf_counter() - t0
        total_audio = 3.0 * batch_size
        texts = set(o.outputs[0].text.strip()[:40] for o in outs)
        print(f'  Total: {lat:.2f}s | Per-item: {lat/batch_size:.3f}s | RTFx: {total_audio/lat:.1f}x')
        print(f'  Unique texts: {len(texts)} | Sample: {list(texts)[0][:60]}')
    
    # ── Test 5: Batch of N × 3s with varied audio lengths ──
    print('\n' + '='*60)
    print('  TEST 5: Batch 100 × varied chunks (1-5s)')
    print('='*60)
    import random
    random.seed(42)
    varied = []
    total_dur = 0
    for i in range(100):
        dur_s = random.uniform(1.0, 5.0)
        n = int(dur_s * sr)
        start = random.randint(0, max(0, len(samples) - n))
        chunk = samples[start:start+n]
        varied.append(make_request(chunk))
        total_dur += len(chunk) / sr
    
    t0 = time.perf_counter()
    outs = llm.generate(varied, sampling_params=sp)
    lat = time.perf_counter() - t0
    print(f'  Total audio: {total_dur:.1f}s | Wall: {lat:.2f}s | RTFx: {total_dur/lat:.1f}x')
    print(f'  Per-item: {lat/100:.3f}s')
    
    # ── VRAM ──
    import subprocess
    res = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                        capture_output=True, text=True)
    print(f'\n  VRAM used: {res.stdout.strip()} MiB')

    print('\nDone!')

if __name__ == '__main__':
    main()
