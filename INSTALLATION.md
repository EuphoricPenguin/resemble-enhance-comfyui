# Installation Guide for ComfyUI Resemble Enhance Node

## Quick Installation

1. **Clone the repository** into your ComfyUI `custom_nodes` directory:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/your-username/comfyui_resemble_enhance.git
   ```

2. **Install dependencies**:
   ```bash
   cd comfyui_resemble_enhance
   pip install -r requirements.txt
   ```

3. **Get the Resemble Enhance code**:
   ```bash
   git clone https://github.com/resemble-ai/resemble-enhance.git
   ```

4. **Restart ComfyUI**

## Manual Installation (Alternative)

If you prefer to install manually:

1. Copy the entire `comfyui_resemble_enhance` folder to `ComfyUI/custom_nodes/`
2. Install the required packages:
   ```bash
   pip install torch torchaudio numpy librosa soundfile tqdm resampy omegaconf rich deepspeed pandas ptflops celluloid tabulate
   ```
3. Ensure the `resemble-enhance` repository is available in the parent directory

## Usage

1. In ComfyUI, add the "Resemble Enhance" node from the audio category
2. Connect your audio input
3. Configure the parameters:
   - **CFM ODE Solver**: Midpoint (recommended), RK4, or Euler
   - **CFM NFE**: Number of function evaluations (1-128, default: 64)
   - **CFM Prior Temperature**: (0.0-1.0, default: 0.5)
   - **Denoise Before Enhancement**: Check if audio has heavy background noise

## Model Download

The node will automatically download the required models from HuggingFace when first used. No API key is required.

## Troubleshooting

- If models fail to download, check your internet connection
- Ensure all dependencies are installed
- The resemble-enhance repository must be available in the parent directory
- Restart ComfyUI after installation

## File Structure

```
comfyui_resemble_enhance/
├── __init__.py
├── src/
│   ├── nodes.py          # Main node implementation
│   └── download_utils.py # Model download utilities
├── web/
│   └── js/               # (Optional) Frontend extensions
├── models/               # Downloaded models will be stored here
├── requirements.txt
├── setup.py
├── README.md
├── example_workflow.json
└── test_node.py
```