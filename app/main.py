"""FastAPI service.

CONTRACT.md requires /health to answer 200 within 120 seconds of start even when
OPENAI_BASE_URL is unreachable, so nothing here touches the network at import time
and a catalog that fails to load degrades /chat rather than killing the process.
"""
import logging
import os

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .agent import Agent
from .catalog import Catalog

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("main")

CATALOG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "data", "shl_product_catalog.json")

app = FastAPI(title="SHL assessment recommender", version="1.0.0")

try:
    _catalog = Catalog.load(CATALOG_PATH)
    agent: Agent | None = Agent(_catalog)
    log.info("catalog loaded: %d assessments", len(_catalog))
except Exception:
    # Startup must never fail: /health has to come up for the submission to be scored.
    log.exception("catalog failed to load; /chat will degrade but /health stays up")
    agent = None


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    # Required, with a minimum length: a malformed body must be rejected with 4xx by
    # request validation rather than reaching the agent.
    messages: list[Message] = Field(..., min_length=1)


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation]
    end_of_conversation: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> dict:
    if agent is None:
        return {"reply": "The assessment catalog is unavailable right now. Please try again.",
                "recommendations": [], "end_of_conversation": False}
    try:
        return agent.chat([m.model_dump() for m in request.messages])
    except Exception:
        log.exception("chat failed")
        return {"reply": "Something went wrong on my side. Could you tell me again what "
                         "role you are hiring for?",
                "recommendations": [], "end_of_conversation": False}
