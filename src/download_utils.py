import os
import sys
import torch
import requests
import logging
from pathlib import Path
from tqdm import tqdm

logger = logging.getLogger(__name__)


class ModelDownloader:
    """Utility class to download Resemble Enhance models without HF API key"""
    
    def __init__(self, base_dir=None):
        if base_dir is None:
            base_dir = Path(__file__).parent.parent / "models"
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        # Model files to download
        self.model_files = {
            "enhancer_stage2": [
                "hparams.yaml",
                "ds/G/latest",
                "ds/G/default/mp_rank_00_model_states.pt"
            ]
        }
    
    def get_hf_url(self, model_name, file_path):
        """Get HuggingFace download URL without API key"""
        return f"https://huggingface.co/ResembleAI/resemble-enhance/resolve/main/{model_name}/{file_path}"
    
    def download_file(self, url, local_path):
        """Download a file with progress bar"""
        local_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Skip if file already exists
        if local_path.exists():
            logger.info(f"File already exists: {local_path}")
            return True
        
        try:
            # Use requests to download
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            # Get file size for progress bar
            total_size = int(response.headers.get('content-length', 0))
            
            with open(local_path, 'wb') as f, tqdm(
                desc=f"Downloading {local_path.name}",
                total=total_size,
                unit='B',
                unit_scale=True,
                unit_divisor=1024,
            ) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
            
            logger.info(f"Successfully downloaded: {local_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to download {url}: {e}")
            return False
    
    def download_models(self):
        """Download all required model files"""
        logger.info("Starting model download...")
        
        for model_name, files in self.model_files.items():
            model_dir = self.base_dir / model_name
            model_dir.mkdir(parents=True, exist_ok=True)
            
            for file_path in files:
                url = self.get_hf_url(model_name, file_path)
                local_path = model_dir / file_path
                
                if not self.download_file(url, local_path):
                    logger.error(f"Failed to download {file_path}")
                    return False
        
        logger.info("All models downloaded successfully!")
        return True
    
    def get_model_path(self, model_name="enhancer_stage2"):
        """Get the path to downloaded models"""
        return self.base_dir / model_name


def ensure_models_downloaded():
    """Ensure all required models are downloaded"""
    downloader = ModelDownloader()
    
    # Check if models already exist
    model_path = downloader.get_model_path()
    required_files = downloader.model_files["enhancer_stage2"]
    
    all_exist = all((model_path / file).exists() for file in required_files)
    
    if not all_exist:
        logger.info("Models not found, downloading...")
        return downloader.download_models()
    else:
        logger.info("Models already downloaded")
        return True


def download_model(run_dir=None):
    """
    Download and return model path for local implementation.
    
    Args:
        run_dir: Optional custom model directory
    Returns:
        Path to model directory
    """
    if run_dir is not None:
        return Path(run_dir)
    
    # Use the default downloaded models
    downloader = ModelDownloader()
    ensure_models_downloaded()
    return downloader.get_model_path()


# Alternative method using git-lfs
class GitLFSDownloader:
    """Alternative downloader using git-lfs if available"""
    
    def __init__(self, base_dir=None):
        if base_dir is None:
            base_dir = Path(__file__).parent.parent / "models"
        self.base_dir = Path(base_dir)
        self.repo_url = "https://huggingface.co/ResembleAI/resemble-enhance"
    
    def download_with_git_lfs(self):
        """Download using git-lfs if available"""
        try:
            import subprocess
            
            target_dir = self.base_dir / "resemble-enhance"
            
            # Clone the repository
            if not target_dir.exists():
                result = subprocess.run(
                    ["git", "clone", self.repo_url, str(target_dir)],
                    capture_output=True,
                    text=True
                )
                if result.returncode != 0:
                    logger.error(f"Git clone failed: {result.stderr}")
                    return False
            
            # Pull latest with LFS
            result = subprocess.run(
                ["git", "lfs", "pull"],
                cwd=target_dir,
                capture_output=True,
                text=True
            )
            
            if result.returncode == 0:
                logger.info("Successfully downloaded models with git-lfs")
                return True
            else:
                logger.warning(f"git-lfs pull failed: {result.stderr}")
                return False
                
        except Exception as e:
            logger.error(f"Git-lfs download failed: {e}")
            return False
