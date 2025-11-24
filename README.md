# Stable Diffusion Local Deployment (macOS CPU + Windows CUDA)

This project demonstrates local deployment and inference of Stable Diffusion 
on two platforms:
- macOS (CPU)
- Windows with NVIDIA GPU (CUDA)

## What’s included
- Setup of PyTorch and HuggingFace diffusers
- Running Stable Diffusion locally
- Custom Python inference script
- Prompt-based generation
- GPU/CPU performance comparison
- Example generated images

## Technologies
- Python
- PyTorch
- HuggingFace diffusers
- CUDA (Windows)
- NumPy / PIL

## Inference script example

```python
from diffusers import StableDiffusionPipeline
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
).to(device)

prompt = "a futuristic city at sunset, ultra detailed"
image = pipe(prompt).images[0]
image.save("output.png")
