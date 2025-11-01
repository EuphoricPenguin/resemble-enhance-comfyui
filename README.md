# ComfyUI Resemble Enhance Node

A custom ComfyUI node for audio enhancement using Resemble AI's Resemble Enhance model, with a local patch that avoids deepspeed dependency.

## Installation

1. Clone this repository into your ComfyUI `custom_nodes` directory:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/your-username/comfyui_resemble_enhance.git
   ```

2. Install dependencies:
   ```bash
   cd comfyui_resemble_enhance
   pip install -r requirements.txt
   ```
3. Restart ComfyUI

## Usage

1. Add the "Resemble Enhance" node from the audio category
2. Connect your audio input to the node
3. Configure the parameters:
   - **CFM ODE Solver**: Choose solver method (Midpoint recommended)
   - **CFM Number of Function Evaluations**: Higher values yield better quality but are slower (1-128, default: 64)
   - **CFM Prior Temperature**: Higher values can improve quality but reduce stability (0.0-1.0, default: 0.5)
   - **Denoise Before Enhancement**: Enable if your audio contains heavy background noise

## Model Download

The node automatically downloads the required models from HuggingFace without requiring an API key. The models are stored in the `models` directory within the node folder.

## Features

- **No DeepSpeed Dependency**: The node uses a patched version of Resemble Enhance that replaces deepspeed with standard PyTorch distributed training utilities
- **Avoids asyncio Issues**: By removing deepspeed, the node avoids potential asyncio conflicts in certain environments
- **Automatic Model Download**: Downloads required models automatically
- **ComfyUI Integration**: Seamlessly integrates with ComfyUI workflows

## Requirements

- Python 3.8+
- PyTorch 2.1.1+
- TorchAudio 2.1.1+
- NumPy 1.26.2+
- Librosa 0.10.1+
- SoundFile 0.12.1+
- tqdm 4.66.1+
- resampy 0.4.2+
- pandas>=2.1.3
- omegaconf>=2.3.0
- scipy>=1.11.4
- accelerate>=0.30.1

## Technical Details

This node includes a local patch that modifies the Resemble Enhance library to:
- Replace deepspeed with standard PyTorch distributed utilities
- Use a minimal Engine class instead of DeepSpeedEngine
- Maintain full functionality while avoiding asyncio dependencies

## License

This project is licensed under the MIT License - see the LICENSE file for details.
