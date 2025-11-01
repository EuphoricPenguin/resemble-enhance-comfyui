from setuptools import setup, find_packages

setup(
    name="comfyui_resemble_enhance",
    version="0.1.0",
    author="OpenHands",
    description="ComfyUI node for Resemble Enhance audio enhancement",
    packages=find_packages(),
    install_requires=[
        "torch>=2.1.1",
        "torchaudio>=2.1.1",
        "numpy>=1.26.2",
        "librosa>=0.10.1",
        "soundfile>=0.12.1",
        "tqdm>=4.66.1",
        "resampy>=0.4.2",
    ],
    python_requires=">=3.8",
)