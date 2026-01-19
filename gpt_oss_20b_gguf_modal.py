from pathlib import Path
from typing import Optional

import modal

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

MODEL_REPO = "DavidAU/OpenAi-GPT-oss-20b-abliterated-uncensored-NEO-Imatrix-gguf"
MODEL_FILENAME = "OpenAi-GPT-oss-20b-abliterated-uncensored-NEO-Imatrix.Q4_K_M.gguf"

CACHE_DIR = Path("/cache")

# -----------------------------------------------------------------------------
# Modal Image
# -----------------------------------------------------------------------------

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.11",
    )
    .entrypoint([])
    .apt_install("git", "build-essential", "cmake")
    .pip_install(
        "huggingface-hub[hf-transfer]~=0.33.1",
        "fastapi[standard]==0.115.4",
        "python-multipart==0.0.12",
        "llama-cpp-python==0.3.7",
    )
)

image = image.env(
    {
        "HF_HOME": str(CACHE_DIR),
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "LLAMA_CUDA_FORCE_CUBLAS": "1",
    }
)

# -----------------------------------------------------------------------------
# Volumes & Secrets
# -----------------------------------------------------------------------------

cache_volume = modal.Volume.from_name("hf-hub-cache", create_if_missing=True)
volumes = {CACHE_DIR: cache_volume}

secrets = [
    modal.Secret.from_name(
        "gguf-app-secrets",
        required_keys=["HF_TOKEN"],
    )
]

# -----------------------------------------------------------------------------
# Modal App
# -----------------------------------------------------------------------------

app = modal.App("gpt-oss-20b-gguf-fastapi")

# -----------------------------------------------------------------------------
# Model Class (GPU)
# -----------------------------------------------------------------------------

@app.cls(
    image=image,
    gpu="L40s",
    cpu="1",
    memory="4GiB",
    volumes=volumes,
    secrets=secrets,
    timeout=15 * 60,
    scaledown_window=120,
)
class GGUFModel:
    @modal.enter()
    def enter(self):
        """
        Runs once per container.
        Downloads model (if needed) and loads it into GPU memory.
        """
        from huggingface_hub import hf_hub_download
        from llama_cpp import Llama
        import os

        print("🔽 Downloading GGUF model if necessary...")

        model_path = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=MODEL_FILENAME,
            token=os.environ["HF_TOKEN"],
            cache_dir=CACHE_DIR,
        )

        print("🚀 Loading GGUF model into GPU...")

        self.llm = Llama(
            model_path=model_path,
            n_ctx=8192,
            n_gpu_layers=-1,     # offload all layers to GPU
            n_threads=8,
            verbose=False,
        )

        print("✅ Model loaded successfully.")

    # -------------------------------------------------------------------------
    # Inference
    # -------------------------------------------------------------------------

    @modal.method()
    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        seed: Optional[int] = None,
    ) -> str:
        result = self.llm(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            stop=["</s>"],
        )

        return result["choices"][0]["text"]

# -----------------------------------------------------------------------------
# FastAPI App
# -----------------------------------------------------------------------------

@app.function(image=image, volumes=volumes, secrets=secrets)
@modal.asgi_app()
def fastapi_app():
    from fastapi import FastAPI, Form, HTTPException, Depends, status
    from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
    import os

    web_app = FastAPI(
        title="GPT-OSS-20B GGUF API",
        description="Text generation using llama.cpp GGUF model on Modal",
        version="1.0.0",
    )

    @web_app.post("/generate")
    async def generate_text(
        prompt: str = Form(...),
        max_tokens: int = Form(512),
        temperature: float = Form(0.7),
        top_p: float = Form(0.9),
        seed: Optional[int] = Form(None),
        token: Optional[HTTPAuthorizationCredentials] = Depends(
            HTTPBearer(auto_error=False)
        ),
    ):
        if os.environ.get("BEARER_TOKEN"):
            if not token or token.credentials != os.environ["BEARER_TOKEN"]:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid bearer token",
                )

        model = GGUFModel()
        output = model.generate.remote(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )

        return {"response": output}

    return web_app

# -----------------------------------------------------------------------------
# CLI (Local Testing)
# -----------------------------------------------------------------------------

@app.local_entrypoint()
def main(
    prompt: str = "Explain black holes in simple terms.",
    max_tokens: int = 512,
    temperature: float = 0.7,
):
    model = GGUFModel()
    result = model.generate.remote(
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    print("\n🧠 Model Output:\n")
    print(result)
