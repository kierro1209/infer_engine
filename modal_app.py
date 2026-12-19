import subprocess
import modal

app = modal.App("infer-engine")

# 1. Persistent volume for the Hugging Face cache
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

# 2. Container image + repo code
# Keep add_local_dir LAST (its default copy=False mounts files at runtime
# so edits don't trigger a full image rebuild).
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .workdir("/root/infer_engine")
    .env({"PYTHONPATH": "/root/infer_engine"})
    .add_local_dir(
        ".",
        remote_path="/root/infer_engine",
        ignore=[".venv", ".git", "__pycache__", "results", ".env"],
    )
)


@app.function(
    image=image,
    gpu="L4",  # supports bfloat16 (T4 does not natively)
    volumes={"/root/.cache/huggingface": hf_cache},
    # Uncomment if using a gated model:
    # secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=60 * 20,
)
def run_script(script: str = "tests/test_env.py"):
    subprocess.run(["python", script], check=True)
    hf_cache.commit()  # persist newly downloaded model weights


@app.local_entrypoint()
def main(script: str = "tests/test_env.py"):
    run_script.remote(script)