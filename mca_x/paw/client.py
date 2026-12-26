"""REST clients: MCA-X server (from PAW/phone or anywhere) and PAW's
localhost OpenAI-compatible API (from MCA-X/server side).

Keys come from environment variables only, never hardcoded or logged.
Model policy: no Gemma anywhere -- refused client-side too.
"""
from __future__ import annotations
import json, os, urllib.request, urllib.error
from ..inference import is_banned_model
from ..util import ValidationError


def _post(url, payload, headers=None, timeout=60):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _get(url, headers=None, timeout=30):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


class McaXClient:
    """Client for a deployed MCA-X server (the PAW-side attachment)."""

    def __init__(self, base_url=None, api_key_env="MCA_X_API_KEY", timeout=60):
        self.base = (base_url or os.environ.get("MCA_X_BASE_URL", "")).rstrip("/")
        if not self.base:
            raise ValidationError("MCA-X base URL required (arg or MCA_X_BASE_URL env)")
        self._key = os.environ.get(api_key_env, "")
        self.timeout = timeout

    def _headers(self):
        return {"Authorization": f"Bearer {self._key}"} if self._key else {}

    def health(self):
        return _get(self.base + "/api/v1/health", self._headers(), self.timeout)

    def reasoning_query(self, question, tenant="default", top_k=8,
                        max_context_tokens=2000, model_id=None):
        if model_id and is_banned_model(model_id):
            raise ValidationError(f"model '{model_id}' excluded by policy (no Gemma)")
        return _post(self.base + "/api/v1/reasoning/query",
                     {"query": question, "tenant": tenant, "top_k": top_k,
                      "max_context_tokens": max_context_tokens,
                      "model_id": model_id},
                     self._headers(), self.timeout)

    def create_record(self, record, tenant="default"):
        return _post(self.base + "/api/v1/memory/records",
                     {**record, "tenant": tenant}, self._headers(), self.timeout)

    def memory_search(self, query, tenant="default", top_k=8):
        return _post(self.base + "/api/v1/memory/search",
                     {"query": query, "tenant": tenant, "top_k": top_k},
                     self._headers(), self.timeout)


class PawModelClient:
    """Client for PAW's on-device localhost API (OpenAI-compatible).

    PAW binds 127.0.0.1 only, so this runs on the phone (Termux/bridge)
    or through a tunnel Stephen controls -- never assumed reachable.
    """

    def __init__(self, base_url=None, token_env="PAW_API_TOKEN", timeout=300):
        self.base = (base_url or os.environ.get(
            "PAW_BASE_URL", "http://127.0.0.1:8080")).rstrip("/")
        self._token = os.environ.get(token_env, "")
        self.timeout = timeout

    def _headers(self):
        return {"Authorization": f"Bearer {self._token}"} if self._token else {}

    def health(self):
        return _get(self.base + "/health", self._headers(), 10)

    def models(self):
        return _get(self.base + "/v1/models", self._headers(), 10)

    def chat(self, messages, model=None, max_tokens=512, temperature=0.2):
        if model and is_banned_model(model):
            raise ValidationError(f"model '{model}' excluded by policy (no Gemma)")
        payload = {"messages": messages, "max_tokens": max_tokens,
                   "temperature": temperature}
        if model:
            payload["model"] = model
        data = _post(self.base + "/v1/chat/completions", payload,
                     self._headers(), self.timeout)
        text = data["choices"][0]["message"]["content"]
        return {"text": text, "usage": data.get("usage") or {},
                "paw": data.get("paw") or {}, "model": data.get("model", model)}
