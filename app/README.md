# NASA Archive Search

Semantic search over **AI-generated metadata** for 104 thirty-second clips from 10 public NASA videos.

The project replicates my MSc capstone pipeline (agentic metadata generation for a video archive) on an open dataset:

| Step | What | Model / tool | Runs on |
|---|---|---|---|
| 1 | Download 10 videos, cut 30 s clips | NASA Image and Video Library API, ffmpeg | laptop |
| 2 | Transcribe | faster-whisper medium (WER checked against NASA captions) | RTX 5060 8 GB |
| 3 | Describe the best frame | Qwen2.5-VL-7B-Instruct, 4-bit NF4 | RTX 5060 8 GB |
| 4 | Write metadata | LangGraph agent + InternLM3-8B-Instruct, 4-bit; routes speech vs silent clips, validates JSON, retries | RTX 5060 8 GB |
| 5 | Evaluate metadata | ROUGE-1/L and LLM-as-judge (Qwen2.5-7B) against NASA's own metadata | RTX 5060 8 GB |
| 6 | Search + evaluate retrieval | all-MiniLM-L6-v2 + Qdrant, P@K / Hit@K / MRR on 20 queries | CPU |
| 7 | Serve | FastAPI + Qdrant + FastEmbed (ONNX) in Docker, deployed on Render | CPU, 512 MB |

## Key result (RQ3)

| Index | P@1 | MRR |
|---|---|---|
| Transcript only | 0.60 | 0.600 |
| Vision only | 0.75 | 0.765 |
| **Generated metadata** | **0.90** | **0.911** |
| Metadata + transcript | 0.90 | 0.911 |

59 of 104 clips have no speech; for those, transcript search finds nothing, while generated metadata finds them.

**Limitations:** 20 test queries over 10 videos written by the author; video-level relevance; the judge (7B) is a different family from the generator but of similar size.

## API

`GET /api/search?q=...&version=C_generated_metadata&k=8` · `GET /api/compare?q=...` · `GET /api/clip/{id}` · `GET /api/eval` · `POST /api/ask` (RAG, needs `LLM_API_KEY`) · `GET /health` · docs at `/docs`.

## Run locally

```bash
docker build -t nasa-archive-search .
docker run -p 7860:7860 nasa-archive-search
# open http://localhost:7860
```

The image has no PyTorch: the same all-MiniLM-L6-v2 model runs on ONNX Runtime through FastEmbed, so the whole service fits in a 512 MB free instance.

Optional RAG answers: set `LLM_API_KEY`, `LLM_BASE_URL` and `LLM_MODEL` for any OpenAI-compatible endpoint.

---
Video source: NASA Image and Video Library (images.nasa.gov). Not affiliated with or endorsed by NASA.
