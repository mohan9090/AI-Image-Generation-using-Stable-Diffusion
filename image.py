import torch
from diffusers import StableDiffusionPipeline

model_id = "runwayml/stable-diffusion-v1-5"

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16
).to("cuda")

prompt = "You are an experienced image generating professional. create an image of chota bheem standing in dholakpur,holding a laddo in hs hand"

image = pipe(prompt).images[0]

image.save("ghibli_art.png")
image
