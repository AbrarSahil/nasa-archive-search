# NASA Archive Search: Agentic Video Metadata and Semantic Search

**Live demo:** https://nasa-archive-search.onrender.com (free instance: the first load after a quiet period takes about a minute)

An end-to-end pipeline that watches and listens to video, writes searchable metadata with local LLMs, and serves semantic search over it. It replicates my MSc capstone (agentic metadata generation for a TV news archive, QUB) on a fully public dataset: 10 videos from the NASA Image and Video Library, cut into 104 thirty-second clips.

## Pipeline

| # | Notebook | What it does | Model / tool |
|---|---|---|---|
| 1 | `01_download_and_split_clips.ipynb` | Downloads 10 NASA videos via the public API, saves NASA's title/description/keywords as ground truth, cuts 30 s clips, picks thumbnails | NASA Image and Video Library API, ffmpeg |
| 2 | `02_whisper_transcripts.ipynb` | Transcribes every clip; checks accuracy against NASA captions (WER) | faster-whisper medium |
| 3 | `03_vision_metadata_qwen.ipynb` | Chooses the most informative of 3 frames per clip; labels setting/scene and writes a visual description | Qwen2.5-VL-7B-Instruct, 4-bit NF4 |
| 4 | `04_agentic_metadata_internlm.ipynb` | LangGraph agent writes title, description, summary, keywords, topic, entities; routes speech vs silent clips, validates JSON, retries | InternLM3-8B-Instruct, 4-bit NF4 |
| 5 | `05_evaluate_metadata.ipynb` | ROUGE-1/L and LLM-as-judge against NASA's own metadata | rouge-score, Qwen2.5-7B-Instruct |
| 6 | `06_search_and_retrieval_eval.ipynb` | Four Qdrant indexes (transcript / vision / metadata / both), 20 test queries, P@K, Hit@K, MRR | all-MiniLM-L6-v2, Qdrant |
| 7 | `app/` | FastAPI service + web UI in Docker, deployed on Render (512 MB free tier) | FastAPI, Qdrant, FastEmbed (ONNX), Docker |

Steps 1–5 ran on a laptop GPU (RTX 5060, 8 GB VRAM). The deployed service only embeds and searches, so it runs on CPU.

## Results

**Retrieval (20 queries, 104 clips)**

| Index | P@1 | P@5 | Hit@10 | MRR |
|---|---|---|---|---|
| Transcript only | 0.60 | 0.52 | 0.60 | 0.600 |
| Vision only | 0.75 | 0.57 | 0.85 | 0.765 |
| **Generated metadata** | **0.90** | **0.76** | **1.00** | **0.911** |
| Metadata + transcript | 0.90 | 0.73 | 1.00 | 0.911 |

59 of 104 clips contain no speech. Transcript search cannot find them; generated metadata can (for example, the Artemis II rollout, rocket engine test and water-survival training videos go from MRR 0 to 1).

**Other numbers**
- Whisper WER against NASA captions: 0.168 (38 clips with real captions)
- Agent output: 100% valid JSON across 104 clips; 45 clips used transcript + vision, 59 used vision only
- ROUGE-1 F1 of the description against NASA's text: 0.203 for clips with speech vs 0.098 for silent clips; the LLM judge agrees (2.48 vs 1.83 out of 5)

## Limitations

- Small test set: 20 queries over 10 videos, written by the author; relevance is judged at video level.
- NASA's reference metadata describes whole videos, not 30-second clips, so absolute ROUGE and judge scores are low; the speech-vs-silent comparison is the meaningful result.
- The judge (Qwen2.5-7B) is from a different model family than the generator (InternLM3-8B) but of similar size; a larger judge is future work.
- Known failure: the solar-eclipse video. The vision model saw "a pilot in a cockpit" and never mentioned the eclipse, so no index finds it.

## Run it

```bash
# notebooks: conda env with Python 3.11 and PyTorch (cu128 for RTX 50-series)
conda create -n nasa python=3.11 -y && conda activate nasa
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install jupyter pandas requests tqdm imageio-ffmpeg faster-whisper
# run notebooks 01-06 in order (each installs what it needs)

# app
cd app && python prepare_app.py
docker build -t nasa-archive-search . && docker run -p 7860:7860 nasa-archive-search
```

Videos and clips are not stored in this repository; notebook 01 downloads them again from NASA.

---
Video source: NASA Image and Video Library (images.nasa.gov). Not affiliated with or endorsed by NASA.
