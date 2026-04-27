"""
Point2Search – Ollama Qwen Vision Backend
==========================================
A simple FastAPI server that:
  • Accepts text-only, image-only, or text+image prompts
  • Forwards them to a local Ollama Qwen vision model
  • Maintains per-session conversation history
"""

from __future__ import annotations

import base64
import uuid
from typing import Optional

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import ollama


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ChatResponse(BaseModel):
    session_id: str
    reply: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[dict]


# ---------------------------------------------------------------------------
# Conversation Manager
# ---------------------------------------------------------------------------
class ConversationManager:
    """Stores and retrieves per-session message history."""

    def __init__(self):
        self._store: dict[str, list[dict]] = {}

    def get_or_create(self, session_id: Optional[str]) -> str:
        """Return an existing session id or mint a new one."""
        if session_id and session_id in self._store:
            return session_id
        new_id = session_id or str(uuid.uuid4())
        self._store[new_id] = []
        return new_id

    def append(self, session_id: str, message: dict) -> None:
        self._store[session_id].append(message)

    def get_messages(self, session_id: str) -> list[dict]:
        return self._store.get(session_id, [])

    def delete(self, session_id: str) -> None:
        self._store.pop(session_id, None)

    def list_sessions(self) -> dict[str, int]:
        return {sid: len(msgs) for sid, msgs in self._store.items()}


# ---------------------------------------------------------------------------
# Ollama Chat Client
# ---------------------------------------------------------------------------
class OllamaChat:
    """Thin wrapper around the Ollama Python client."""

    def __init__(self, model: str = "qwen2.5-vl"):
        self.model = model

    @staticmethod
    def build_user_message(text: Optional[str], image_b64: Optional[str]) -> dict:
        """Build an Ollama-compatible user message dict."""
        msg: dict = {"role": "user", "content": text or "What is in this image?"}
        if image_b64:
            msg["images"] = [image_b64]
        return msg

    def prepare_messages(
        self, history: list[dict], current_msg: dict
    ) -> list[dict]:
        """
        Build the message list sent to Ollama.
        Only the *current* turn keeps its image to save context-window space.
        """
        messages: list[dict] = []
        for msg in history:
            trimmed = {"role": msg["role"], "content": msg["content"]}
            if msg is current_msg and "images" in msg:
                trimmed["images"] = msg["images"]
            messages.append(trimmed)
        return messages

    def chat(self, messages: list[dict]) -> str:
        """Send messages to Ollama and return the assistant's reply text."""
        response = ollama.chat(model=self.model, messages=messages)
        return response["message"]["content"]


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
class Point2SearchApp:
    """Wires together FastAPI, ConversationManager, and OllamaChat."""

    def __init__(self, model: str = "qwen2.5-vl"):
        self.conversations = ConversationManager()
        self.llm = OllamaChat(model=model)

        self.app = FastAPI(title="Point2Search API", version="0.1.0")
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )
        self._register_routes()

    # ---- route registration ------------------------------------------------

    def _register_routes(self) -> None:
        self.app.post("/chat", response_model=ChatResponse)(self.chat)
        self.app.get("/history/{session_id}", response_model=HistoryResponse)(self.get_history)
        self.app.get("/sessions")(self.list_sessions)
        self.app.delete("/history/{session_id}")(self.clear_history)

    # ---- endpoints ---------------------------------------------------------

    async def chat(
        self,
        prompt: Optional[str] = Form(None),
        session_id: Optional[str] = Form(None),
        image: Optional[UploadFile] = File(None),
    ) -> ChatResponse:
        """
        Send a message (text, image, or both) and get a model response.

        • `prompt`     – the text question / instruction  (optional if image given)
        • `image`      – an uploaded image file            (optional if prompt given)
        • `session_id` – reuse an existing conversation    (optional, auto-created)
        """
        if not prompt and not image:
            return ChatResponse(session_id="", reply="Please provide a text prompt, an image, or both.")

        # Encode image to base64 if provided
        image_b64: Optional[str] = None
        if image:
            raw = await image.read()
            image_b64 = base64.b64encode(raw).decode("utf-8")

        # Session handling
        sid = self.conversations.get_or_create(session_id)

        # Build & store user message
        user_msg = self.llm.build_user_message(prompt, image_b64)
        self.conversations.append(sid, user_msg)

        # Prepare context and call model
        messages = self.llm.prepare_messages(self.conversations.get_messages(sid), user_msg)
        assistant_text = self.llm.chat(messages)

        # Store assistant reply
        self.conversations.append(sid, {"role": "assistant", "content": assistant_text})

        return ChatResponse(session_id=sid, reply=assistant_text)

    async def get_history(self, session_id: str) -> HistoryResponse:
        """Return the full conversation history for a session (images excluded)."""
        msgs = self.conversations.get_messages(session_id)
        clean = [{"role": m["role"], "content": m["content"]} for m in msgs]
        return HistoryResponse(session_id=session_id, messages=clean)

    async def list_sessions(self) -> dict[str, int]:
        """List all active session IDs and their message counts."""
        return self.conversations.list_sessions()

    async def clear_history(self, session_id: str) -> dict:
        """Delete a conversation session."""
        self.conversations.delete(session_id)
        return {"status": "cleared", "session_id": session_id}


# ---------------------------------------------------------------------------
# Create the application instance (uvicorn picks up `app`)
# ---------------------------------------------------------------------------
point2search = Point2SearchApp(model="qwen3.5:9b")
app = point2search.app

# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
