"""
NASA Archive Search — FastAPI service

Semantic search over AI-generated metadata for 104 NASA video clips.
The metadata was produced offline on a GPU (Whisper -> Qwen2.5-VL -> InternLM3-8B
LangGraph agent). This service only embeds and searches it, so it runs on CPU.

Endpoints
  GET  /                 web UI
  GET  /health           liveness + index size
  GET  /api/search       semantic search in one index version
  GET  /api/compare      same query against all four index versions
  GET  /api/clip/{id}    full metadata for one clip
  GET  /api/eval         evaluation results (RQ1 + RQ3)
  POST /api/ask          RAG answer (only if an LLM endpoint is configured)
"""
import asyncio
import os
import time
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

BASE = Path(__file__).parent
DATA = BASE / "data"
FRAMES = BASE / "frames"
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Same fields the FM-02 project used for its search documents
SEARCH_FIELDS = ["title", "description", "summary", "keywords",
                 "topic", "named_entities", "setting", "scene_type"]

VERSIONS = {
    "A_transcript_only":       "Transcript only",
    "B_vision_only":           "Vision only",
    "C_generated_metadata":    "Generated metadata",
    "D_metadata_+_transcript": "Metadata + transcript",
}
Version = Literal["A_transcript_only", "B_vision_only",
                  "C_generated_metadata", "D_metadata_+_transcript"]
DEFAULT_VERSION = "C_generated_metadata"

PAYLOAD_COLS = ["clip_id", "video_index", "nasa_id", "page_url", "video_url", "video_title",
                "start_sec", "end_sec", "title", "description", "summary",
                "keywords", "topic", "named_entities", "visual_description",
                "setting", "scene_type", "transcript", "has_speech"]

state: dict = {}


def _join(row, fields):
    return " ".join(str(row[f]) for f in fields if str(row[f]).strip())


def doc_text(row, version):
    if version == "A_transcript_only":
        text = row["transcript"]
    elif version == "B_vision_only":
        text = _join(row, ["visual_description", "setting", "scene_type"])
    elif version == "C_generated_metadata":
        text = _join(row, SEARCH_FIELDS)
    else:
        text = _join(row, SEARCH_FIELDS + ["transcript"])
    return text if str(text).strip() else "(no content)"


def load_clips() -> pd.DataFrame:
    meta = pd.read_csv(DATA / "metadata_internlm_base.csv").fillna("")
    tr = pd.read_csv(DATA / "transcripts.csv").fillna("")
    man = pd.read_csv(DATA / "manifest.csv")
    src = pd.read_csv(DATA / "nasa_source_videos.csv").fillna("")
    df = (meta.merge(tr[["clip_id", "transcript", "n_words"]], on="clip_id")
              .merge(man[["clip_id", "start_sec", "end_sec"]], on="clip_id")
              .merge(src[["video_index", "nasa_id", "page_url", "video_url", "title"]]
                     .rename(columns={"title": "video_title"}), on="video_index"))
    df["has_speech"] = df["n_words"] >= 3
    return df.reset_index(drop=True)


class FastEmbedder:
    """all-MiniLM-L6-v2 through FastEmbed (ONNX Runtime): same model, no PyTorch,
    so the whole service fits in a 512 MB free cloud instance."""
    def __init__(self, name):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name=name)
        self.dim = len(next(iter(self.model.embed(["dimension probe"]))))

    def get_sentence_embedding_dimension(self):
        return self.dim

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        vecs = np.array(list(self.model.embed(list(texts))), dtype=np.float32)
        if normalize_embeddings:
            vecs /= np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12, None)
        return vecs


def load_embedder():
    return FastEmbedder(EMBED_MODEL)


def build_index(df, embedder):
    """Build all four collections in an in-memory Qdrant at start-up (a few seconds)."""
    client = QdrantClient(":memory:")
    dim = embedder.get_sentence_embedding_dimension()
    for version in VERSIONS:
        client.create_collection(version, vectors_config=models.VectorParams(
            size=dim, distance=models.Distance.COSINE))
        texts = [doc_text(r, version) for _, r in df.iterrows()]
        vecs = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        points = []
        for i, (vec, (_, r)) in enumerate(zip(vecs, df.iterrows())):
            payload = {c: (r[c].item() if hasattr(r[c], "item") else r[c]) for c in PAYLOAD_COLS}
            points.append(models.PointStruct(id=i, vector=[float(x) for x in vec], payload=payload))
        client.upsert(version, points=points)
    return client


def read_csv_records(name):
    p = DATA / name
    return pd.read_csv(p).fillna("").to_dict("records") if p.exists() else []


KEEP_ALIVE_MINUTES = 10   # Render free instances sleep after 15 idle minutes


async def keep_alive(base_url: str):
    """Ping our own public /health URL so the free instance never sits idle.
    The request goes through Render's proxy, so it counts as inbound traffic."""
    url = base_url.rstrip("/") + "/health"
    while True:
        await asyncio.sleep(KEEP_ALIVE_MINUTES * 60)
        try:
            await asyncio.to_thread(lambda: urllib.request.urlopen(url, timeout=30).read(512))
        except Exception as e:          # never let a failed ping crash the app
            print("keep-alive ping failed:", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.time()
    df = load_clips()
    embedder = state.get("embedder") or load_embedder()   # tests may inject one
    state.update(df=df, embedder=embedder, qdrant=build_index(df, embedder),
                 startup_seconds=round(time.time() - t0, 1))
    # Render sets RENDER_EXTERNAL_URL automatically; locally this stays off
    public_url = os.getenv("KEEP_ALIVE_URL") or os.getenv("RENDER_EXTERNAL_URL")
    task = asyncio.create_task(keep_alive(public_url)) if public_url else None
    yield
    if task:
        task.cancel()
    state["qdrant"].close()


app = FastAPI(title="NASA Archive Search",
              description="Semantic search over AI-generated metadata for NASA video clips.",
              version="1.0.0", lifespan=lifespan)
app.mount("/frames", StaticFiles(directory=FRAMES, check_dir=False), name="frames")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


def run_search(query: str, version: str, k: int):
    qv = state["embedder"].encode([query], normalize_embeddings=True)[0]
    hits = state["qdrant"].query_points(version, query=[float(x) for x in qv], limit=k).points
    out = []
    for h in hits:
        p = dict(h.payload)
        p["score"] = round(h.score, 4)
        p["thumbnail"] = f"/frames/{p['clip_id']}.jpg"
        p["transcript"] = p["transcript"][:600]
        out.append(p)
    return out


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    return {"status": "ok", "clips": len(state["df"]), "collections": list(VERSIONS),
            "embedding_model": EMBED_MODEL + " (FastEmbed / ONNX)", "startup_seconds": state["startup_seconds"],
            "rag_enabled": bool(os.getenv("LLM_API_KEY")),
            "keep_alive": bool(os.getenv("KEEP_ALIVE_URL") or os.getenv("RENDER_EXTERNAL_URL"))}


@app.get("/api/search")
def search(q: str = Query(..., min_length=2, max_length=300),
           version: Version = DEFAULT_VERSION,
           k: int = Query(8, ge=1, le=30)):
    t = time.perf_counter()
    results = run_search(q, version, k)
    return {"query": q, "version": version, "latency_ms": round((time.perf_counter() - t) * 1000, 1),
            "results": results}


@app.get("/api/compare")
def compare(q: str = Query(..., min_length=2, max_length=300), k: int = Query(5, ge=1, le=10)):
    return {"query": q, "versions": {v: {"label": label, "results": run_search(q, v, k)}
                                     for v, label in VERSIONS.items()}}


@app.get("/api/clip/{clip_id}")
def clip(clip_id: str):
    df = state["df"]
    row = df[df["clip_id"] == clip_id]
    if row.empty:
        raise HTTPException(404, "clip not found")
    rec = row.iloc[0].to_dict()
    rec = {k: (v.item() if hasattr(v, "item") else v) for k, v in rec.items()}
    rec["thumbnail"] = f"/frames/{clip_id}.jpg"
    return rec


@app.get("/api/eval")
def evaluation():
    df = state["df"]
    return {
        "archive": {"clips": len(df), "videos": int(df["video_index"].nunique()),
                    "clips_with_speech": int(df["has_speech"].sum()),
                    "silent_clips": int((~df["has_speech"]).sum())},
        "retrieval_summary": read_csv_records("retrieval_summary.csv"),
        "retrieval_per_query": read_csv_records("retrieval_results.csv"),
        "judge_summary": read_csv_records("judge_summary.csv"),
        "rouge_summary": read_csv_records("rouge_summary.csv"),
        "whisper_wer": read_csv_records("whisper_wer.csv"),
    }


class AskRequest(BaseModel):
    question: str
    k: int = 4


@app.post("/api/ask")
def ask(req: AskRequest):
    """Retrieval-augmented answer. Needs an OpenAI-compatible endpoint in env vars."""
    key = os.getenv("LLM_API_KEY")
    if not key:
        raise HTTPException(503, "RAG is not configured on this deployment (set LLM_API_KEY).")
    from openai import OpenAI
    client = OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL") or None)
    clips = run_search(req.question, DEFAULT_VERSION, req.k)
    context = "\n\n".join(
        f"[{c['clip_id']}] {c['title']}\n{c['description']}\nTranscript: {c['transcript'][:400]}"
        for c in clips)
    prompt = ("You are a NASA video archive assistant. Answer the question using ONLY the clips "
              "below, and cite clip ids in square brackets. If the clips do not contain the answer, "
              f"say so.\n\nClips:\n{context}\n\nQuestion: {req.question}\nAnswer:")
    resp = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "gpt-oss-120b"),
        messages=[{"role": "user", "content": prompt}], max_tokens=300, temperature=0)
    return {"question": req.question, "answer": resp.choices[0].message.content,
            "sources": [{"clip_id": c["clip_id"], "title": c["title"], "score": c["score"]} for c in clips]}
