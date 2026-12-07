"""Copilot Fusion Standard routing.

Copilot Fusion is GitHub Copilot's runtime model router. Clients ask
``POST /auto`` (with ``fusion: true``) to pick a model for a prompt; the
response carries the chosen model and a ``session_token``. Inference requests
for that model that carry the token in ``Copilot-Session-Token`` (with a recent
``X-GitHub-Api-Version``) are billed as Fusion usage, which is currently
discounted on paid plans.

ghc-api exposes this as a virtual model (``copilot-fusion``). A request that
names it is resolved to the model Fusion selects, and the session headers are
added to every upstream request made while serving it, including retries.

Only Fusion Standard (tier ``balance``) is supported. High and Max are
client-side orchestrations (cascade/critique) that ``/auto`` alone does not
provide; asking ``/auto`` for them returns a ``balance`` session.

Sessions are cached per conversation, keyed by the caller and the first user
message, so one conversation stays on one model (and keeps its prompt cache)
while new conversations get routed for their own task.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional

import requests

FUSION_MODEL_IDS = frozenset({"copilot-fusion", "copilot-fusion-standard"})
FUSION_TIER = "balance"
# /auto and inference must use a Fusion-aware API version: upstream rejects a
# session token sent with an older one ("Fusion requires API version
# 2025-07-16 or later"). These match what current Copilot clients send.
FUSION_AUTO_API_VERSION = "2026-08-01"
FUSION_INFERENCE_API_VERSION = "2026-08-01"
SESSION_TOKEN_HEADER = "Copilot-Session-Token"

_PROMPT_LIMIT = 4000
_EXPIRY_MARGIN_SECONDS = 300
_MAX_CACHED_SESSIONS = 256


class FusionError(RuntimeError):
    """Fusion routing failed; the request must not silently fall back."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class FusionSession:
    model_id: str
    session_token: str
    expires_at: float
    selected_model: Dict[str, Any] = field(default_factory=dict)
    selection_reason: str = ""
    created_at: float = field(default_factory=time.time)

    def is_fresh(self, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else now
        return bool(self.session_token) and now < self.expires_at - _EXPIRY_MARGIN_SECONDS


_current_session: contextvars.ContextVar[Optional[FusionSession]] = contextvars.ContextVar(
    "ghc_api_fusion_session", default=None
)
_sessions: Dict[str, FusionSession] = {}
_sessions_lock = threading.Lock()


def is_fusion_model(model_id: Any) -> bool:
    return isinstance(model_id, str) and model_id.strip().lower() in FUSION_MODEL_IDS


def current_session() -> Optional[FusionSession]:
    return _current_session.get()


def set_current_session(session: Optional[FusionSession]) -> None:
    """Bind *session* to the current request context (``None`` clears it).

    ``get_copilot_headers`` reads this, so every upstream request built while
    serving a Fusion request -- first attempt or retry -- carries the session.
    The app resets it at the start of every request because WSGI worker
    threads are reused.
    """
    _current_session.set(session)


def apply_session_headers(headers: Dict[str, str], session: Optional[FusionSession] = None) -> Dict[str, str]:
    session = session or current_session()
    if session is not None:
        headers[SESSION_TOKEN_HEADER] = session.session_token
        headers["X-GitHub-Api-Version"] = FUSION_INFERENCE_API_VERSION
    return headers


def clear_sessions() -> None:
    with _sessions_lock:
        _sessions.clear()



# ---------------------------------------------------------------------------
# Prompt extraction (OpenAI chat, OpenAI Responses, Anthropic Messages)
# ---------------------------------------------------------------------------

def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") in ("text", "input_text"):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _user_texts(payload: Dict[str, Any]) -> list:
    texts = []
    messages: Iterable[Any] = payload.get("messages") or []
    input_value = payload.get("input")
    if isinstance(input_value, str):
        texts.append(input_value)
    elif isinstance(input_value, list):
        messages = list(messages) + input_value
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        text = _content_text(message.get("content")).strip()
        if text:
            texts.append(text)
    return texts


def routing_prompt(payload: Dict[str, Any]) -> str:
    """Latest user text, which is what Fusion classifies to pick a model."""
    texts = _user_texts(payload)
    prompt = texts[-1] if texts else ""
    return prompt[-_PROMPT_LIMIT:] or "hi"


def conversation_key(payload: Dict[str, Any], user_id: str = "") -> str:
    """Stable key for one conversation: caller plus its first user message."""
    texts = _user_texts(payload)
    first = texts[0][:_PROMPT_LIMIT] if texts else ""
    digest = hashlib.sha256()
    digest.update((user_id or "").encode("utf-8"))
    digest.update(b"\x00")
    digest.update(first.encode("utf-8"))
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# /auto routing
# ---------------------------------------------------------------------------

def _auto_headers() -> Dict[str, str]:
    from .api_helpers import get_copilot_headers

    headers = get_copilot_headers()
    headers.pop(SESSION_TOKEN_HEADER, None)
    headers["X-GitHub-Api-Version"] = FUSION_AUTO_API_VERSION
    return headers


def _error_message(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return (response.text or "").strip()[:500]
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict) and error.get("message"):
        return str(error["message"])
    if isinstance(body, dict) and body.get("message"):
        return str(body["message"])
    return json.dumps(body)[:500]


def request_session(prompt: str, timeout: float = 30) -> FusionSession:
    """Ask Copilot ``/auto`` for a Fusion Standard session."""
    from .api_helpers import get_copilot_base_url

    try:
        response = requests.post(
            f"{get_copilot_base_url()}/auto",
            headers=_auto_headers(),
            json={"fusion": True, "prompt": prompt or "hi", "tier": FUSION_TIER},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise FusionError(f"Copilot Fusion Standard: /auto request failed: {type(exc).__name__}: {exc}", 504) from exc

    if not response.ok:
        status = response.status_code if response.status_code in (400, 401, 403, 404, 429) else 502
        raise FusionError(
            f"Copilot Fusion Standard: /auto returned HTTP {response.status_code}: {_error_message(response)}",
            status,
        )
    try:
        data = response.json()
    except ValueError as exc:
        raise FusionError("Copilot Fusion Standard: /auto returned invalid JSON") from exc

    selected = data.get("selected_model") if isinstance(data, dict) else None
    token = data.get("session_token") if isinstance(data, dict) else None
    model_id = selected.get("id") if isinstance(selected, dict) else None
    if not token or not model_id:
        raise FusionError("Copilot Fusion Standard: /auto response has no session_token or selected_model")
    try:
        expires_at = float(data.get("expires_at") or 0)
    except (TypeError, ValueError):
        expires_at = 0.0
    if expires_at <= 0:
        expires_at = time.time() + 3600
    return FusionSession(
        model_id=model_id,
        session_token=token,
        expires_at=expires_at,
        selected_model=selected,
        selection_reason=str(data.get("selection_reason") or ""),
    )


def _register_selected_model(session: FusionSession) -> None:
    """Make sure the endpoint-routing helpers know the selected model."""
    from .state import state

    selected = session.selected_model
    if not isinstance(selected, dict) or not selected.get("id"):
        return
    models = state.models
    if not isinstance(models, dict) or not isinstance(models.get("data"), list):
        return
    if any(isinstance(m, dict) and m.get("id") == selected["id"] for m in models["data"]):
        return
    models["data"].append(dict(selected))


def resolve(payload: Dict[str, Any], user_id: str = "") -> FusionSession:
    """Return the Fusion session for this request's conversation."""
    key = conversation_key(payload, user_id)
    with _sessions_lock:
        session = _sessions.get(key)
    if session is not None and session.is_fresh():
        return session

    session = request_session(routing_prompt(payload))
    _register_selected_model(session)
    with _sessions_lock:
        _sessions[key] = session
        if len(_sessions) > _MAX_CACHED_SESSIONS:
            now = time.time()
            for stale_key in [k for k, s in _sessions.items() if not s.is_fresh(now)]:
                _sessions.pop(stale_key, None)
            while len(_sessions) > _MAX_CACHED_SESSIONS:
                _sessions.pop(min(_sessions, key=lambda k: _sessions[k].created_at), None)
    print(
        f"[Copilot Fusion] Routed conversation {key[:8]} to {session.model_id}"
        + (f": {session.selection_reason}" if session.selection_reason else "")
    )
    return session



def prepare_request(payload: Dict[str, Any], user_id: str = "") -> Optional[FusionSession]:
    """Resolve a Fusion request in place.

    If *payload* names the Fusion virtual model, rewrite ``payload["model"]`` to
    the model Fusion picked, bind the session to the current request, and
    return it. Otherwise clear any binding and return ``None``. Raises
    :class:`FusionError` when routing fails; callers must surface it rather
    than send the request at full price to some other model.
    """
    if not isinstance(payload, dict) or not is_fusion_model(payload.get("model")):
        set_current_session(None)
        return None
    session = resolve(payload, user_id)
    payload["model"] = session.model_id
    set_current_session(session)
    return session


def virtual_model_entry() -> Dict[str, Any]:
    """Catalog entry advertised for the Fusion virtual model."""
    return {
        "id": "copilot-fusion",
        "name": "Copilot Fusion (Standard)",
        "vendor": "GitHub",
        "object": "model",
        "version": "copilot-fusion",
        "preview": True,
        "model_picker_enabled": True,
        "supported_endpoints": ["/chat/completions", "/responses", "/v1/messages"],
        "capabilities": {
            "family": "copilot-fusion",
            "type": "chat",
            "object": "model_capabilities",
            "supports": {"streaming": True, "tool_calls": True},
        },
    }
