import sys
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from fastapi_app.models import ChatRequest, ChatResponse, HealthResponse, SessionResponse
from fastapi_app.sessions import SessionStore
from my_rag.rag import RAGPipeline
from vectordb.vector_store import VectorStore

ROOT = SRC.parent
DB_PATH = ROOT / "db" / "chroma_db"

app = FastAPI(title="my_rag")
sessions = SessionStore()
_pipeline: RAGPipeline | None = None
_pipeline_lock = Lock()


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is not None:
        return _pipeline
    with _pipeline_lock:
        if _pipeline is None:
            if not DB_PATH.exists():
                raise HTTPException(
                    status_code=503,
                    detail="No vector store at db/chroma_db. Run src/my_rag/main.py first.",
                )
            _pipeline = RAGPipeline(VectorStore(persist_directory=str(DB_PATH)))
        return _pipeline


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", vector_store=DB_PATH.exists())


@app.get("/sessions/{session_id}", response_model=SessionResponse)
def read_session(session_id: str):
    return SessionResponse(session_id=session_id, history=sessions.get(session_id))


@app.delete("/sessions/{session_id}", response_model=SessionResponse)
def delete_session(session_id: str):
    sessions.clear(session_id)
    return SessionResponse(session_id=session_id, history=[])


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest):
    message = body.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message is empty.")

    session_id = body.session_id
    history = [item.model_dump() for item in body.history]
    result = get_pipeline().chat(message, history)
    updated = sessions.replace(
        session_id,
        [
            *history,
            {"role": "user", "content": message},
            {"role": "assistant", "content": result["answer"]},
        ],
    )
    sources = []
    for doc in result["documents"]:
        source = doc.metadata.get("source")
        if source and source not in sources:
            sources.append(source)

    return ChatResponse(
        session_id=session_id,
        answer=result["answer"],
        standalone_question=result["standalone_question"],
        sources=sources,
        history=updated,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
