import os
import sys
import torch
import torchaudio
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Import download utilities
from .download_utils import ensure_models_downloaded

# Import local implementation that avoids deepspeed dependency
try:
    from .local_enhance import enhance_local as enhance, denoise_local as denoise
    logger.info("Successfully imported local resemble-enhance implementation (no deepspeed dependency)")
except ImportError as e:
    logger.warning(f"Could not import local enhance modules: {e}")
    # Fallback to original resemble-enhance if available
    enhance = None
    denoise = None
    try:
        # Try to import resemble-enhance from different possible locations
        try:
            # First try: import from pip package
            from resemble_enhance.enhancer.inference import denoise, enhance
            from resemble_enhance.denoiser.inference import denoise as denoiser_denoise
            logger.info("Successfully imported resemble-enhance from pip package")
        except ImportError:
            try:
                # Second try: import from local repository
                resemble_enhance_path = Path(__file__).parent.parent.parent / "resemble-enhance"
                sys.path.insert(0, str(resemble_enhance_path))
                from resemble_enhance.enhancer.inference import denoise, enhance
                from resemble_enhance.denoiser.inference import denoise as denoiser_denoise
                logger.info("Successfully imported resemble-enhance from local repository")
            except ImportError as e:
                logger.warning(f"Could not import resemble_enhance modules: {e}")
                logger.warning("Please install resemble-enhance: pip install resemble-enhance")
                # Set functions to None to indicate they're not available
                enhance = None
                denoise = None
                denoiser_denoise = None
    except Exception as fallback_error:
        logger.error(f"Fallback import also failed: {fallback_error}")
        enhance = None
        denoise = None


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
            audio: Input audio data (could be tensor or dict with tensor)
            cfm_solver: ODE solver method (Midpoint, RK4, Euler)
            cfm_nfe: Number of function evaluations (1-128)
            cfm_prior_temperature: Prior temperature (0.0-1.0)
            denoise_before_enhancement: Whether to denoise before enhancement
        
        Returns:
            Enhanced audio in ComfyUI format (dict with 'waveform' and 'sample_rate')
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
        
        # Check if enhance function is available
        if enhance is None:
            logger.error("Resemble Enhance library not available. Please install: pip install resemble-enhance")
            # Return original audio in proper format
            if isinstance(audio, dict):
                return (audio,)
            else:
                audio_tensor = audio.unsqueeze(0).unsqueeze(0) if audio.dim() < 3 else audio
                return ({
                    'waveform': audio_tensor,
                    'sample_rate': 44100
                },)
        
        try:
            # Handle different audio input formats
            # In ComfyUI, audio might come as a dictionary with 'samples' or 'waveform' key
            if isinstance(audio, dict):
                # Extract the actual audio tensor from the dictionary
                if 'samples' in audio:
                    audio_tensor = audio['samples']
                    sample_rate = audio.get('sample_rate', 44100)
                elif 'waveform' in audio:
                    audio_tensor = audio['waveform']
                    sample_rate = audio.get('sample_rate', 44100)
                else:
                    # Try to find the tensor in the dictionary
                    for key, value in audio.items():
                        if isinstance(value, torch.Tensor):
                            audio_tensor = value
                            break
                    else:
                        raise ValueError("Could not find audio tensor in input dictionary")
                    sample_rate = audio.get('sample_rate', 44100)
            else:
                # Assume it's already a tensor
                audio_tensor = audio
                # If it's just a tensor without sample rate info, assume 44100
                sample_rate = 44100
            
            # Process the audio tensor
            # Assuming audio tensor has shape [batch, channels, samples] or [channels, samples]
            if audio_tensor.dim() == 3:
                # If it's [batch, channels, samples], take first batch
                audio_tensor = audio_tensor[0]
            
            # Convert to mono if stereo
            if audio_tensor.dim() > 1 and audio_tensor.shape[0] > 1:
                audio_tensor = audio_tensor.mean(dim=0)
            
            # Ensure audio is 1D
            if audio_tensor.dim() > 1:
                audio_tensor = audio_tensor.squeeze()
            
            # Apply enhancement
            enhanced_audio, new_sr = enhance(
                dwav=audio_tensor,
                sr=sample_rate,
                device=device,
                nfe=cfm_nfe,
                solver=solver,
                lambd=lambd,
                tau=cfm_prior_temperature
            )
            
            # Convert back to ComfyUI format [batch, channels, samples]
            enhanced_audio = enhanced_audio.unsqueeze(0).unsqueeze(0)  # [1, 1, samples]
            
            # Return in ComfyUI audio format (dict with waveform and sample_rate)
            output_audio = {
                'waveform': enhanced_audio,
                'sample_rate': new_sr
            }
            
            return (output_audio,)
            
        except Exception as e:
            logger.error(f"Error processing audio with Resemble Enhance: {e}")
            # Return original audio on error - handle both dict and tensor cases
            if isinstance(audio, dict):
                return (audio,)
            else:
                # Convert tensor to ComfyUI format
                audio_tensor = audio.unsqueeze(0).unsqueeze(0) if audio.dim() < 3 else audio
                return ({
                    'waveform': audio_tensor,
                    'sample_rate': sample_rate
                },)


# Node mappings
NODE_CLASS_MAPPINGS = {
    "ResembleEnhance": ResembleEnhance,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ResembleEnhance": "Resemble Enhance",
}
