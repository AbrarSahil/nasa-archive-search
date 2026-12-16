"""
Upload this app folder to a Hugging Face Space (Docker) and start the build.
Run from the app folder:   python deploy_hf.py
It asks for a Hugging Face *Write* token (typing is hidden). The token stays on this computer.
"""
from pathlib import Path
from huggingface_hub import HfApi, login

REPO = "asahil01/nasa-archive-search"
APP_DIR = Path(__file__).resolve().parent

login()                                   # paste your Write token when asked
api = HfApi()
api.create_repo(REPO, repo_type="space", space_sdk="docker", exist_ok=True)
api.upload_folder(
    folder_path=APP_DIR, repo_id=REPO, repo_type="space",
    commit_message="Deploy NASA Archive Search",
    ignore_patterns=["__pycache__/*", "*.pyc", ".ipynb_checkpoints/*", "deploy_hf.py"],
)
print("\nUploaded. The Space is building now (about 5-10 minutes):")
print(f"https://huggingface.co/spaces/{REPO}")
