# Transcribe Script for DGX Spark (GB10)

## Goal
Self-contained bash script at `~/.local/bin/transcribe` that uses WhisperX via Docker
to transcribe audio files with GPU acceleration and speaker diarization on a DGX Spark.

## System
- **Hardware:** NVIDIA DGX Spark, GB10 (Grace Blackwell), aarch64/ARM64
- **GPU compute capability:** sm_121
- **NVIDIA driver:** 580.126.09
- **CUDA:** 12.8+

## Key Technical Challenges

### 1. torch version conflict
- whisperx 3.8.2 pins `torch~=2.8.0` -- NGC containers have torch 2.6-2.7
- **Solution:** Pin `whisperx==3.3.1`, `pyannote.audio==3.3.2`, `faster-whisper==1.1.0`
  (proven compatible with NVIDIA's torch 2.6.0a0 in the Mekopa project)

### 2. Blackwell sm_121 NVRTC bug (whisperx GitHub #1326)
- NVRTC JIT compiler doesn't recognize sm_121 arch string
- torchaudio's `kaldi.py` calls `.abs()` on complex FFT tensors, triggers Jiterator -> crash
- **Fixes (4 patches, all applied via `sed` at Docker build time):**
  1. Spoof `get_device_capability()` to return (9, 0) for sm_121 devices
  2. Replace `compute_121`/`sm_121` with `compute_90`/`sm_90` in `cpp_extension.py`
  3. Same replacement in `torch/_inductor/codecache.py`
  4. Replace `torch.fft.rfft(x).abs()` with manual `sqrt(real^2 + imag^2)` in torchaudio

### 3. aarch64 gets CPU-only torch from PyPI
- Must preserve NGC container's CUDA-enabled torch
- Save torch/torchvision/torchaudio/numpy before `pip install`, restore after

### 4. Python runtime patches (needed at import time)
- `torch.load` must use `weights_only=False` (pyannote models saved with older torch)
- NVIDIA's torch version string (`2.6.0a0+xxx`) isn't valid semver -- pyannote crashes
- `torchaudio.AudioMetaData` and `list_audio_backends` APIs removed in newer torchaudio,
  but pyannote.audio 3.3.2 still references them -- need shims

### 5. torchaudio must be built from source
- PyPI/NVIDIA index torchaudio wheels may have ABI mismatches with NGC torch
- **Solution:** `git clone --branch v2.6.0` and `pip install --no-deps --no-build-isolation .`

### 6. CTranslate2 must be built from source
- Pre-built wheels lack aarch64 CUDA support
- **Solution:** Build v4.4.0 from source with `-DWITH_CUDA=ON -DWITH_CUDNN=ON`

## Approach

### Use pre-built `mekopa/whisperx-blackwell:latest` image
- Confirmed ARM64/DGX Spark compatible
- Has all build-time patches (sm_121 spoof, torchaudio fbank fix)
- Has torchaudio and CTranslate2 built from source
- Pins known-working versions (whisperx 3.3.1, pyannote 3.3.2)
- **BUT:** It's a FastAPI web service, not a CLI tool

### Adapt for CLI usage
- Override the entrypoint with a Python wrapper that:
  1. Applies the 3 runtime patches (torch.load, semver, torchaudio shims)
  2. Invokes whisperx programmatically (load model, transcribe, align, diarize)
  3. Writes output files (txt, srt, vtt, json) to mounted output dir
- Pass the wrapper as an inline Python script via `docker run ... python3 -c "..."`
  or mount a small helper script

### Fallback: build our own image
If the pre-built image doesn't work (wrong arch, missing deps, stale):
- Embed the Mekopa Dockerfile.gpu approach in our script
- Base: `nvcr.io/nvidia/pytorch:25.01-py3`
- Build torchaudio v2.6.0 and CTranslate2 v4.4.0 from source
- Pin whisperx==3.3.1, pyannote.audio==3.3.2, faster-whisper==1.1.0
- Apply all 4 sed patches
- Use whisperx CLI as entrypoint (with runtime patches via sitecustomize.py)
- Tag as `whisperx-spark:latest` for reuse

## Script Requirements
- Single bash file at `~/.local/bin/transcribe`
- No external dependencies beyond Docker + NVIDIA container runtime
- If building: Dockerfile embedded inline, built on first run, tagged for reuse
- Output to `<audio_dir>/transcripts/`
- HF_TOKEN from `~/.env` or environment (required for diarization)
- `--compute_type float16` (not int8, safer on this platform)
- `--gpus all`, `--ipc=host`, `--ulimit memlock=-1`

## CLI Interface
```
transcribe <audio_file> [model] [num_speakers]
  model:        tiny, base, small, medium, large-v3 (default: large-v3)
  num_speakers: optional, helps diarization accuracy
```

## Testing
- Test file: `/workspace/ewald-fireside-1973.mp3`
- Verify: GPU detected, transcription completes, output files created
- Check diarization works (speaker labels in output)

## Reference
- Mekopa repo: https://github.com/Mekopa/whisperx-blackwell
- whisperx sm_121 issue: https://github.com/m-bain/whisperX/issues/1326
