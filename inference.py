from diffusers import StableDiffusionPipeline
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
).to(device)

prompt = "a futuristic city at sunset, ultra detailed"
image = pipe(prompt).images[0]
image.save("output.png")
