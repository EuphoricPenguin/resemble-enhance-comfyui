"""
Local implementation of resemble-enhance that avoids deepspeed dependency.
This provides the core inference functionality without requiring deepspeed.
"""

import logging
import time
from functools import cache
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.parametrize import remove_parametrizations
from torchaudio.functional import resample
from torchaudio.transforms import MelSpectrogram
from tqdm import trange

logger = logging.getLogger(__name__)


def remove_weight_norm_recursively(module):
    """Remove weight norm from all modules recursively."""
    for _, module in module.named_modules():
        try:
            remove_parametrizations(module, "weight")
        except Exception:
            pass


def compute_corr(x, y):
    """Compute correlation between two signals using FFT."""
    return torch.fft.ifft(torch.fft.fft(x) * torch.fft.fft(y).conj()).abs()


def compute_offset(chunk1, chunk2, sr=44100):
    """
    Compute offset between two audio chunks.
    
    Args:
        chunk1: (T,) audio tensor
        chunk2: (T,) audio tensor
    Returns:
        offset: int, offset in samples such that chunk1 ~= chunk2.roll(-offset)
    """
    hop_length = sr // 200  # 5 ms resolution
    win_length = hop_length * 4
    n_fft = 2 ** (win_length - 1).bit_length()

    mel_fn = MelSpectrogram(
        sample_rate=sr,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=80,
        f_min=0.0,
        f_max=sr // 2,
    )

    spec1 = mel_fn(chunk1).log1p()
    spec2 = mel_fn(chunk2).log1p()

    corr = compute_corr(spec1, spec2)  # (F, T)
    corr = corr.mean(dim=0)  # (T,)

    argmax = corr.argmax().item()

    if argmax > len(corr) // 2:
        argmax -= len(corr)

    offset = -argmax * hop_length

    return offset


def merge_chunks(chunks, chunk_length, hop_length, sr=44100, length=None):
    """
    Merge overlapping audio chunks with cross-fading.
    
    Args:
        chunks: List of audio chunks
        chunk_length: Length of each chunk in samples
        hop_length: Hop length between chunks in samples
        sr: Sample rate
        length: Target output length
    """
    signal_length = (len(chunks) - 1) * hop_length + chunk_length
    overlap_length = chunk_length - hop_length
    signal = torch.zeros(signal_length, device=chunks[0].device)

    fadein = torch.linspace(0, 1, overlap_length, device=chunks[0].device)
    fadein = torch.cat([fadein, torch.ones(hop_length, device=chunks[0].device)])
    fadeout = torch.linspace(1, 0, overlap_length, device=chunks[0].device)
    fadeout = torch.cat([torch.ones(hop_length, device=chunks[0].device), fadeout])

    for i, chunk in enumerate(chunks):
        start = i * hop_length
        end = start + chunk_length

        if len(chunk) < chunk_length:
            chunk = F.pad(chunk, (0, chunk_length - len(chunk)))

        if i > 0:
            pre_region = chunks[i - 1][-overlap_length:]
            cur_region = chunk[:overlap_length]
            offset = compute_offset(pre_region, cur_region, sr=sr)
            start -= offset
            end -= offset

        if i == 0:
            chunk = chunk * fadeout
        elif i == len(chunks) - 1:
            chunk = chunk * fadein
        else:
            chunk = chunk * fadein * fadeout

        signal[start:end] += chunk[: len(signal[start:end])]

    signal = signal[:length]

    return signal


@torch.inference_mode()
def inference_chunk(model, dwav, sr, device, npad=441):
    """
    Process a single chunk of audio.
    
    Args:
        model: The enhancement model
        dwav: Input audio chunk
        sr: Sample rate
        device: Device to run on
        npad: Padding for the model
    """
    assert model.hp.wav_rate == sr, f"Expected {model.hp.wav_rate} Hz, got {sr} Hz"
    del sr

    length = dwav.shape[-1]
    abs_max = dwav.abs().max().clamp(min=1e-7)

    assert dwav.dim() == 1, f"Expected 1D waveform, got {dwav.dim()}D"
    dwav = dwav.to(device)
    dwav = dwav / abs_max  # Normalize
    dwav = F.pad(dwav, (0, npad))
    hwav = model(dwav[None])[0].cpu()  # (T,)
    hwav = hwav[:length]  # Trim padding
    hwav = hwav * abs_max  # Unnormalize

    return hwav


def inference(model, dwav, sr, device, chunk_seconds: float = 30.0, overlap_seconds: float = 1.0):
    """
    Main inference function that processes audio in chunks.
    
    Args:
        model: The enhancement model
        dwav: Input audio
        sr: Sample rate
        device: Device to run on
        chunk_seconds: Length of each processing chunk in seconds
        overlap_seconds: Overlap between chunks in seconds
    """
    remove_weight_norm_recursively(model)

    hp = model.hp

    # Store original sample rate for output
    original_sr = sr

    # Resample to model's expected sample rate if needed
    if sr != hp.wav_rate:
        logger.info(f"Resampling from {sr} Hz to {hp.wav_rate} Hz for processing")
        dwav = resample(
            dwav,
            orig_freq=sr,
            new_freq=hp.wav_rate,
            lowpass_filter_width=64,
            rolloff=0.9475937167399596,
            resampling_method="sinc_interp_kaiser",
            beta=14.769656459379492,
        )
        sr = hp.wav_rate

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    chunk_length = int(sr * chunk_seconds)
    overlap_length = int(sr * overlap_seconds)
    hop_length = chunk_length - overlap_length

    chunks = []
    for start in trange(0, dwav.shape[-1], hop_length):
        chunks.append(inference_chunk(model, dwav[start : start + chunk_length], sr, device))

    hwav = merge_chunks(chunks, chunk_length, hop_length, sr=sr, length=dwav.shape[-1])

    # Resample back to original sample rate if needed
    if original_sr != sr:
        logger.info(f"Resampling from {sr} Hz back to {original_sr} Hz for output")
        hwav = resample(
            hwav,
            orig_freq=sr,
            new_freq=original_sr,
            lowpass_filter_width=64,
            rolloff=0.9475937167399596,
            resampling_method="sinc_interp_kaiser",
            beta=14.769656459379492,
        )
        sr = original_sr

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed_time = time.perf_counter() - start_time
    logger.info(f"Elapsed time: {elapsed_time:.3f} s, {hwav.shape[-1] / elapsed_time / 1000:.3f} kHz")

    return hwav, sr


@cache
def load_enhancer_local(run_dir: str | Path | None, device):
    """
    Load the enhancer model without deepspeed dependency.
    
    Args:
        run_dir: Directory containing the model
        device: Device to load the model on
    """
    # Import here to avoid circular imports
    from .download_utils import download_model
    
    run_dir = download_model(run_dir)
    
    # Import the model classes from the patched resemble-enhance directory
    import sys
    resemble_enhance_path = Path(__file__).parent.parent / "resemble-enhance"
    sys.path.insert(0, str(resemble_enhance_path))
    
    try:
        from resemble_enhance.enhancer.enhancer import Enhancer
        from resemble_enhance.enhancer.hparams import HParams
    except ImportError as e:
        logger.error(f"Failed to import from patched resemble-enhance: {e}")
        raise
    
    hp = HParams.load(run_dir)
    enhancer = Enhancer(hp)
    
    # Load the model state dict directly (bypass deepspeed)
    path = run_dir / "ds" / "G" / "default" / "mp_rank_00_model_states.pt"
    state_dict = torch.load(path, map_location="cpu")["module"]
    enhancer.load_state_dict(state_dict)
    enhancer.eval()
    enhancer.to(device)
    return enhancer


@torch.inference_mode()
def denoise_local(dwav, sr, device, run_dir=None):
    """Denoise audio using local implementation."""
    enhancer = load_enhancer_local(run_dir, device)
    return inference(model=enhancer.denoiser, dwav=dwav, sr=sr, device=device)


@torch.inference_mode()
def enhance_local(dwav, sr, device, nfe=32, solver="midpoint", lambd=0.5, tau=0.5, run_dir=None):
    """Enhance audio using local implementation."""
    assert 0 < nfe <= 128, f"nfe must be in (0, 128], got {nfe}"
    assert solver in ("midpoint", "rk4", "euler"), f"solver must be in ('midpoint', 'rk4', 'euler'), got {solver}"
    assert 0 <= lambd <= 1, f"lambd must be in [0, 1], got {lambd}"
    assert 0 <= tau <= 1, f"tau must be in [0, 1], got {tau}"
    
    enhancer = load_enhancer_local(run_dir, device)
    enhancer.configurate_(nfe=nfe, solver=solver, lambd=lambd, tau=tau)
    
    # Log the actual inference configuration
    logger.info(f"Starting Resemble Enhance Inference:")
    logger.info(f"  - CFM Solver: {solver}")
    logger.info(f"  - CFM NFE: {nfe}")
    logger.info(f"  - Prior Temperature: {tau}")
    logger.info(f"  - Denoiser Lambda: {lambd}")
    logger.info(f"  - Input Sample Rate: {sr} Hz")
    logger.info(f"  - Device: {device}")
    logger.info(f"  - Audio Length: {dwav.shape[-1]} samples ({dwav.shape[-1]/sr:.2f} seconds)")
    
    return inference(model=enhancer, dwav=dwav, sr=sr, device=device)
