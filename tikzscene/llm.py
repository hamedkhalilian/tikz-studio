"""Step 5: the local language model, behind one small method.

Only `complete(messages, schema) -> JSON text` is needed by importer.py, so a
test can pass a scripted fake. "Nothing leaves the machine" is enforced here:
the server must be a loopback address unless TIKZ_LLM_ALLOW_REMOTE=1.
"""
from __future__ import annotations

import ipaddress
import json
import os
import socket
import time
import urllib.error
import urllib.request
from typing import Protocol
from urllib.parse import urlsplit

DEFAULT_MODEL = "qwen2.5-coder:7b"
DEFAULT_BASE = "http://127.0.0.1:11434"
SEED = 7
NUM_PREDICT = 3000                 # a runaway answer ends here, not at the timeout
CONTEXTS = (8192, 16384)           # the smallest that fits; more costs memory
CHARS_PER_TOKEN = 2.5              # pessimistic for TeX and JSON (English is ~4)
MAX_REPLY = 4_000_000              # bytes


class LLMError(Exception):
    """The model could not answer. The message is meant for the user."""


class LLMClient(Protocol):
    def complete(self, messages: list, schema: dict) -> str: ...


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect could leave the machine after the address was checked."""

    def redirect_request(self, *args, **kwargs):
        return None                # urllib then raises HTTPError(3xx)


def check_base(base: str, allow_remote: bool = False) -> tuple:
    """(clean base URL, is it loopback?). Raises LLMError if not permitted.

    The URL is rebuilt from the parsed parts, so the address that was checked
    is the address that is used."""
    try:
        u = urlsplit(base.strip())
        host, port = u.hostname, u.port
    except ValueError as exc:
        raise LLMError(f"TIKZ_LLM_BASE is not a valid address: {exc}") from None
    if u.scheme not in ("http", "https") or not host:
        raise LLMError(f"TIKZ_LLM_BASE must look like {DEFAULT_BASE}, got {base!r}")
    if "@" in u.netloc or "\\" in u.netloc or u.query or u.fragment:
        raise LLMError("TIKZ_LLM_BASE must be a plain address (no user name, no query)")
    if host == "localhost":
        host = "127.0.0.1"         # do not leave this to the resolver
    try:                           # a real IP address, not a name that looks like one
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback and not allow_remote:
        raise LLMError(f"refusing to send your picture to {host!r}: only a model on this "
                       "machine is allowed (set TIKZ_LLM_ALLOW_REMOTE=1 to override)")
    netloc = (f"[{host}]" if ":" in host else host) + (f":{port}" if port else "")
    return f"{u.scheme}://{netloc}{u.path.rstrip('/')}", loopback


class OllamaClient:
    def __init__(self, model=None, base=None, num_thread=None, timeout=600.0):
        self.model = model or os.environ.get("TIKZ_LLM_MODEL") or DEFAULT_MODEL
        self.base, loopback = check_base(
            base or os.environ.get("TIKZ_LLM_BASE") or DEFAULT_BASE,
            os.environ.get("TIKZ_LLM_ALLOW_REMOTE") == "1")
        self.num_thread, self.timeout = num_thread, timeout
        handlers = [_NoRedirect()]
        if loopback:               # http_proxy must not see a local request
            handlers.append(urllib.request.ProxyHandler({}))
        self._open = urllib.request.build_opener(*handlers).open

    def available(self) -> tuple:
        try:
            tags = self._call("/api/tags", None, min(self.timeout, 5.0))
        except LLMError as exc:
            return False, str(exc)
        models = tags.get("models")
        names = {m.get("name") for m in models or [] if isinstance(m, dict)}
        if self.model in names or self.model + ":latest" in names:
            return True, f"{self.model} is ready"
        return False, self._not_pulled()

    def complete(self, messages: list, schema: dict, stop=lambda: False) -> str:
        """`stop` is asked now and then; once it says yes, the connection is
        closed, which also makes Ollama stop computing."""
        need = sum(len(m["content"]) for m in messages) / CHARS_PER_TOKEN + NUM_PREDICT
        ctx = next((c for c in CONTEXTS if need <= c), None)
        if ctx is None:            # Ollama would silently drop the beginning
            raise LLMError("the picture is too long for the local model")
        # At temperature 0 the same question gets the same wrong answer, so each
        # answer already in the conversation makes the next one a little freer.
        retries = sum(m["role"] == "assistant" for m in messages) - \
            sum(m.get("example", False) for m in messages)
        options = {"temperature": min(0.2 * max(retries, 0), 0.6), "seed": SEED,
                   "num_ctx": ctx, "num_predict": NUM_PREDICT}
        if self.num_thread:
            options["num_thread"] = self.num_thread
        reply = self._call("/api/chat", {
            "model": self.model, "stream": True, "format": schema, "options": options,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
        }, self.timeout, stop)
        return reply["content"]

    # ----------------------------------------------------------------- HTTP
    def _not_pulled(self):
        return f"the model {self.model} is not installed: run  ollama pull {self.model}"

    def _stream(self, r, timeout, stop) -> dict:
        """Put the pieces of a streamed chat answer together."""
        parts, size, deadline = [], 0, time.monotonic() + timeout
        for line in iter(lambda: r.readline(MAX_REPLY), b""):
            if stop():
                raise LLMError("stopped")
            if time.monotonic() > deadline:
                raise LLMError(self._too_slow(timeout))
            piece = json.loads(line)
            message = piece.get("message") if isinstance(piece, dict) else None
            text = message.get("content") if isinstance(message, dict) else None
            if not isinstance(text, str):
                raise LLMError(f"unexpected reply from Ollama: {str(piece)[:200]}")
            parts.append(text)
            size += len(line)
            if size > MAX_REPLY:
                raise LLMError("the local model's answer is endless")
            if piece.get("done", True):
                return {"content": "".join(parts)}
        raise LLMError("the local model's answer broke off")

    def _call(self, path, body, timeout, stop=None) -> dict:
        req = urllib.request.Request(
            self.base + path, None if body is None else json.dumps(body).encode(),
            {"Content-Type": "application/json"})
        try:
            with self._open(req, timeout=timeout) as r:
                if stop:
                    return self._stream(r, timeout, stop)
                raw = r.read(MAX_REPLY)
        except urllib.error.HTTPError as exc:      # before URLError, its parent
            with exc:
                text = exc.read(2000).decode("utf-8", "replace")
            if exc.code == 404 and "model" in text:
                raise LLMError(self._not_pulled()) from None
            if any(sign in text for sign in ("killed", "system memory", "unexpected EOF")):   # EOF: killed half-way
                raise LLMError(f"{self.model} was stopped, most likely because there is not enough "
                               "free memory: close other programs or choose a smaller model "
                               "(TIKZ_LLM_MODEL)") from None
            raise LLMError(f"Ollama answered HTTP {exc.code}: {text.strip()[:300]}") from None
        except (socket.timeout, TimeoutError):
            raise LLMError(self._too_slow(timeout)) from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise LLMError(self._too_slow(timeout)) from None
            raise LLMError(f"Ollama is not running at {self.base} ({exc.reason}): "
                           "start it with  ollama serve") from None
        except OSError as exc:                     # connection lost half-way
            raise LLMError(f"lost the connection to Ollama: {exc}") from None
        except ValueError:                         # a line of the stream
            raise LLMError(f"{self.base} did not answer with JSON -- is it Ollama?") from None
        try:
            reply = json.loads(raw)
        except ValueError:
            raise LLMError(f"{self.base} did not answer with JSON -- is it Ollama?") from None
        if not isinstance(reply, dict):
            raise LLMError(f"{self.base} answered with unexpected JSON -- is it Ollama?")
        return reply

    @staticmethod
    def _too_slow(timeout):
        return f"the local model did not answer within {timeout:.0f} s"
