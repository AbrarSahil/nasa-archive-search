"""
Copy the files the web app needs from the project into this app/ folder.
Run from the app folder:   python prepare_app.py
"""
import shutil
from pathlib import Path

APP = Path(__file__).resolve().parent
PROJECT = APP.parent

DATA_FILES = [
    "metadata_internlm_base.csv", "transcripts.csv", "manifest.csv", "nasa_source_videos.csv",
    "retrieval_summary.csv", "retrieval_results.csv", "judge_summary.csv", "rouge_summary.csv",
    "whisper_wer.csv", "agent_decisions.csv", "test_queries.csv",
]

(APP / "data").mkdir(exist_ok=True)
missing = []
for name in DATA_FILES:
    src = PROJECT / "data" / name
    if src.exists():
        shutil.copy2(src, APP / "data" / name)
    else:
        missing.append(name)

frames_src, frames_dst = PROJECT / "frames", APP / "frames"
frames_dst.mkdir(exist_ok=True)
n = 0
for f in frames_src.glob("*.jpg"):
    shutil.copy2(f, frames_dst / f.name)
    n += 1

print(f"Copied {len(DATA_FILES) - len(missing)} data files and {n} thumbnails into {APP}")
if missing:
    print("Not found (skipped):", ", ".join(missing))
