"""
Test script for the Point2Search Ollama backend.

Usage:
    1. Start the server:   python server.py
    2. Run tests:          python test_server.py

Requires the `requests` library (pip install requests).
"""

import requests
import sys
import os

BASE_URL = "http://localhost:8000"


def test_text_only():
    """Send a text-only prompt."""
    print("\n=== Test: Text-Only Prompt ===")
    resp = requests.post(
        f"{BASE_URL}/chat",
        data={"prompt": "What is the capital of France?"},
    )
    data = resp.json()
    print(f"Session : {data['session_id']}")
    print(f"Reply   : {data['reply']}")
    return data["session_id"]


def test_image_only(image_path: str):
    """Send an image without any text prompt."""
    print("\n=== Test: Image-Only Prompt ===")
    with open(image_path, "rb") as f:
        resp = requests.post(
            f"{BASE_URL}/chat",
            files={"image": (os.path.basename(image_path), f, "image/png")},
        )
    data = resp.json()
    print(f"Session : {data['session_id']}")
    print(f"Reply   : {data['reply']}")
    return data["session_id"]


def test_image_with_text(image_path: str):
    """Send an image together with a text question."""
    print("\n=== Test: Image + Text Prompt ===")
    with open(image_path, "rb") as f:
        resp = requests.post(
            f"{BASE_URL}/chat",
            data={"prompt": "Describe this image in detail."},
            files={"image": (os.path.basename(image_path), f, "image/png")},
        )
    data = resp.json()
    print(f"Session : {data['session_id']}")
    print(f"Reply   : {data['reply']}")
    return data["session_id"]


def test_conversation_history(session_id: str):
    """Send a follow-up message in an existing session, then fetch history."""
    print("\n=== Test: Follow-Up (Conversation Memory) ===")
    resp = requests.post(
        f"{BASE_URL}/chat",
        data={
            "prompt": "Can you elaborate on your last answer?",
            "session_id": session_id,
        },
    )
    data = resp.json()
    print(f"Session : {data['session_id']}")
    print(f"Reply   : {data['reply']}")

    # Fetch full history
    print("\n=== Test: Get History ===")
    resp = requests.get(f"{BASE_URL}/history/{session_id}")
    history = resp.json()
    for i, msg in enumerate(history["messages"]):
        role = msg["role"].upper()
        content = msg["content"][:120] + ("..." if len(msg["content"]) > 120 else "")
        print(f"  [{i}] {role}: {content}")


def test_list_sessions():
    """List all active sessions."""
    print("\n=== Test: List Sessions ===")
    resp = requests.get(f"{BASE_URL}/sessions")
    print(f"Sessions: {resp.json()}")


def test_clear_history(session_id: str):
    """Delete a conversation session."""
    print("\n=== Test: Clear History ===")
    resp = requests.delete(f"{BASE_URL}/history/{session_id}")
    print(f"Result: {resp.json()}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Optional: pass an image path as the first argument
    image_path = sys.argv[1] if len(sys.argv) > 1 else None

    print(f"Server: {BASE_URL}")
    print(f"Image : {image_path or '(none – skipping image tests)'}")

    # 1. Text-only
    sid = test_text_only()

    # 2. Follow-up in same session
    test_conversation_history(sid)

    # 3. Image tests (only if an image path is provided)
    if image_path:
        test_image_only(image_path)
        test_image_with_text(image_path)

    # 4. List sessions
    test_list_sessions()

    # 5. Clear
    test_clear_history(sid)

    print("\n✅ All tests finished.")
