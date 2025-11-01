import os
import sys
import torch
import torchaudio
import logging
from pathlib import Path

# Add the resemble-enhance package to the path
resemble_enhance_path = Path(__file__).parent.parent.parent / "resemble-enhance"
sys.path.insert(0, str(resemble_enhance_path))

# Import download utilities
from .download_utils import ensure_models_downloaded

try:
    from resemble_enhance.enhancer.inference import denoise, enhance
    from resemble_enhance.denoiser.inference import denoise as denoiser_denoise
except ImportError as e:
    print(f"Warning: Could not import resemble_enhance modules: {e}")
    print("Make sure the resemble-enhance repository is available")

logger = logging.getLogger(__name__)


class ResembleEnhance:
    CATEGORY = "audio"
    FUNCTION = "process_audio"
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("enhanced_audio",)
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "cfm_solver": (["Midpoint", "RK4", "Euler"], {"default": "Midpoint"}),
                "cfm_nfe": ("INT", {"default": 64, "min": 1, "max": 128, "step": 1}),
                "cfm_prior_temperature": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "denoise_before_enhancement": ("BOOLEAN", {"default": False}),
            }
        }
    
    def process_audio(self, audio, cfm_solver, cfm_nfe, cfm_prior_temperature, denoise_before_enhancement):
        """
        Process audio using Resemble Enhance
        
        Args:
            audio: Input audio tensor
            cfm_solver: ODE solver method (Midpoint, RK4, Euler)
            cfm_nfe: Number of function evaluations (1-128)
            cfm_prior_temperature: Prior temperature (0.0-1.0)
            denoise_before_enhancement: Whether to denoise before enhancement
        
        Returns:
            Enhanced audio tensor
        """
        
        # Ensure models are downloaded
        if not ensure_models_downloaded():
            logger.error("Failed to download required models")
            return (audio,)
        
        # Determine device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Convert solver to lowercase for the enhance function
        solver = cfm_solver.lower()
        
        # Set lambda based on denoising flag
        lambd = 0.9 if denoise_before_enhancement else 0.1
        
        try:
            # Process the audio
            # Note: The audio input format in ComfyUI might need conversion
            # Assuming audio is a tensor with shape [channels, samples]
            if audio.dim() == 3:
                # If it's [batch, channels, samples], take first batch
                audio = audio[0]
            
            # Convert to mono if stereo
            if audio.dim() > 1 and audio.shape[0] > 1:
                audio = audio.mean(dim=0)
            
            # Ensure audio is 1D
            if audio.dim() > 1:
                audio = audio.squeeze()
            
            # Assume sample rate of 44100 (you might want to make this configurable)
            sample_rate = 44100
            
            # Apply enhancement
            enhanced_audio, new_sr = enhance(
                dwav=audio,
                sr=sample_rate,
                device=device,
                nfe=cfm_nfe,
                solver=solver,
                lambd=lambd,
                tau=cfm_prior_temperature
            )
            
            # Convert back to ComfyUI format [batch, channels, samples]
            enhanced_audio = enhanced_audio.unsqueeze(0).unsqueeze(0)  # [1, 1, samples]
            
            return (enhanced_audio,)
            
        except Exception as e:
            logger.error(f"Error processing audio with Resemble Enhance: {e}")
            # Return original audio on error
            return (audio.unsqueeze(0).unsqueeze(0),)


# Node mappings
NODE_CLASS_MAPPINGS = {
    "ResembleEnhance": ResembleEnhance,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ResembleEnhance": "Resemble Enhance",
}