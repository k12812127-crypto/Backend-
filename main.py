from fastapi import FastAPI
from pydantic import BaseModel
import requests
import os

app = FastAPI()

HF_API = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2"
HF_TOKEN = os.getenv("HF_TOKEN")

REPLICATE_TOKEN = os.getenv("REPLICATE_API_TOKEN")

headers = {
    "Authorization": f"Bearer {HF_TOKEN}"
}

class Prompt(BaseModel):
    text: str


# -------------------------
# 🧠 STEP 1: SCRIPT GENERATION (HF)
# -------------------------
def generate_script(prompt):
    payload = {
        "inputs": f"Create a cinematic 4-scene short video script:\n{prompt}"
    }

    res = requests.post(HF_API, headers=headers, json=payload)
    return res.json()


# -------------------------
# 🎨 STEP 2: IMAGE GENERATION (REPLICATE)
# -------------------------
def generate_image(prompt):
    url = "https://api.replicate.com/v1/predictions"

    headers = {
        "Authorization": f"Token {REPLICATE_TOKEN}",
        "Content-Type": "application/json"
    }

    data = {
        "version": "stability-ai/sdxl",
        "input": {
            "prompt": prompt
        }
    }

    res = requests.post(url, headers=headers, json=data)
    return res.json()


# -------------------------
# 🎬 STEP 3: VIDEO GENERATION (REPLICATE)
# -------------------------
def generate_video(prompt):
    url = "https://api.replicate.com/v1/predictions"

    headers = {
        "Authorization": f"Token {REPLICATE_TOKEN}",
        "Content-Type": "application/json"
    }

    data = {
        "version": "stability-ai/stable-video-diffusion",
        "input": {
            "input_image": prompt
        }
    }

    res = requests.post(url, headers=headers, json=data)
    return res.json()


# -------------------------
# 🚀 MAIN API
# -------------------------
@app.post("/generate")
def generate(prompt: Prompt):

    script = generate_script(prompt.text)

    image = generate_image(prompt.text)

    video = generate_video(prompt.text)

    return {
        "script": script,
        "image": image,
        "video": video
    }
