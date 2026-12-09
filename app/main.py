import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")   # reads ANTHROPIC_API_KEY and other settings from the .env file

from app.assistant import AnswerError, Assistant
from app.ingest import load_chunks
from app.retrieval import build_retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app):
    """Runs once when the server starts: load the policies and build the search index,
    so the first question is not slow."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        log.warning("ANTHROPIC_API_KEY is not set: /ask will return 500 until it is.")
    chunks = load_chunks(ROOT / "policies")
    retriever = build_retriever(chunks)
    log.info("Loaded %d sections; search mode: %s", len(chunks), retriever.mode)
    app.state.assistant = Assistant(retriever)
    yield


app = FastAPI(title="Company Policy Q&A", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("question must not be empty")
        return value


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    """The contract wants {"error": "..."} with status 422 for a bad request."""
    first = exc.errors()[0]
    if first["type"] == "json_invalid":
        message = "Request body must be valid JSON"
    else:
        field = ".".join(str(part) for part in first["loc"] if part != "body")
        text = first["msg"].removeprefix("Value error, ")
        message = f"{field}: {text}" if field else text
    return JSONResponse(status_code=422, content={"error": message})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: AskRequest):
    # A plain "def" (not "async def"): FastAPI runs it in a worker thread, so a slow
    # call to Claude does not block other requests.
    try:
        return app.state.assistant.ask(body.question)
    except AnswerError as error:
        log.error("Could not produce a verified answer: %s", error)
        return JSONResponse(status_code=500, content={"error": "Could not produce a verified answer"})
    except Exception:
        log.exception("Unexpected failure while answering")
        return JSONResponse(
            status_code=500,
            content={"error": "Internal error: the model provider may be unavailable"},
        )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))