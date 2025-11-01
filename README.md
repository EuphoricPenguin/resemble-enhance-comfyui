# ComfyUI Resemble Enhance Node

A custom ComfyUI node for audio enhancement using Resemble AI's Resemble Enhance model.

## Features

- **Audio Enhancement**: Improve audio quality using AI-powered enhancement
- **Multiple ODE Solvers**: Choose between Midpoint, RK4, and Euler solvers
- **Configurable Parameters**: Adjust number of function evaluations and prior temperature
- **Denoising Option**: Optional denoising before enhancement
- **Automatic Model Download**: Downloads models automatically without requiring HuggingFace API key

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

3. Ensure you have the main Resemble Enhance repository:
   ```bash
   git clone https://github.com/resemble-ai/resemble-enhance.git
   ```

4. Restart ComfyUI

## Usage

1. Add the "Resemble Enhance" node from the audio category
2. Connect your audio input to the node
3. Configure the parameters:
   - **CFM ODE Solver**: Choose solver method (Midpoint recommended)
   - **CFM Number of Function Evaluations**: Higher values yield better quality but are slower (1-128, default: 64)
   - **CFM Prior Temperature**: Higher values can improve quality but reduce stability (0.0-1.0, default: 0.5)
   - **Denoise Before Enhancement**: Enable if your audio contains heavy background noise

## Node Parameters

### Inputs
- **audio**: Input audio tensor
- **cfm_solver**: ODE solver method (Midpoint, RK4, Euler)
- **cfm_nfe**: Number of function evaluations (1-128)
- **cfm_prior_temperature**: Prior temperature (0.0-1.0)
- **denoise_before_enhancement**: Boolean flag for denoising

### Outputs
- **enhanced_audio**: Enhanced audio tensor

## Model Download

The node automatically downloads the required models from HuggingFace without requiring an API key. The models are stored in the `models` directory within the node folder.

## Requirements

- Python 3.8+
- PyTorch 2.1.1+
- TorchAudio 2.1.1+
- NumPy 1.26.2+
- Librosa 0.10.1+
- SoundFile 0.12.1+
- tqdm 4.66.1+
- resampy 0.4.2+

## Troubleshooting

- If models fail to download, check your internet connection
- Ensure the resemble-enhance repository is available in the parent directory
- For large audio files, consider using smaller chunk sizes
- GPU acceleration is automatically used if available

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- [Resemble AI](https://www.resemble.ai/) for the Resemble Enhance model
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) for the amazing UI framework