"""Model-independent inference gateway.

Providers are OpenAI-compatible HTTP endpoints (cloud, llama.cpp server,
local transformer servers) configured ONLY via environment variables.
Keys are never hardcoded, logged, or returned.

Model policy (Stephen directive): NO Gemma models anywhere — hard-excluded
at the router. Default: NVIDIA Nemotron 3.5 Lightning where an NVIDIA key
is available; MiniMax M3.1 Flash fallback. With no provider configured, an
honestly-labelled local extractive fallback answers from retrieved context;
it is never presented as an LLM.
"""
from __future__ import annotations
import json, os, time, urllib.request, urllib.error
from .util import ValidationError

BANNED_MODEL_SUBSTRINGS = ("gemma",)

def is_banned_model(model_id: str) -> bool:
    return any(b in (model_id or "").lower() for b in BANNED_MODEL_SUBSTRINGS)

class ModelRegistry:
    def __init__(self):
        self.models = {}
        self._register_defaults()
    def _register_defaults(self):
        self.register({"model_id":"nvidia/nemotron-3.5-lightning","provider":"nvidia",
            "base_url_env":"NVIDIA_BASE_URL","api_key_env":"NVIDIA_API_KEY",
            "default_base_url":"https://integrate.api.nvidia.com/v1",
            "capabilities":{"chat":True,"streaming":True,"context_tokens":131072,"tools":True},
            "priority":1,"notes":"Default where an NVIDIA key is available (Stephen directive)."})
        self.register({"model_id":"minimax/m3.1-flash","provider":"minimax",
            "base_url_env":"MINIMAX_BASE_URL","api_key_env":"MINIMAX_API_KEY",
            "default_base_url":"https://api.minimax.io/v1",
            "capabilities":{"chat":True,"streaming":True,"context_tokens":131072,"tools":True},
            "priority":2,"notes":"Fallback (Stephen directive)."})
        self.register({"model_id":"local/llama.cpp","provider":"llama.cpp",
            "base_url_env":"LLAMACPP_BASE_URL","api_key_env":"LLAMACPP_API_KEY",
            "default_base_url":"http://127.0.0.1:8080/v1",
            "capabilities":{"chat":True,"streaming":True,"context_tokens":8192,"tools":False},
            "priority":3,"notes":"Local llama.cpp server (OpenAI-compatible). Android ARM64 path documented in docs/ANDROID_EDGE.md."})
        self.register({"model_id":"openai-compatible/custom","provider":"custom",
            "base_url_env":"MCA_X_LLM_BASE_URL","api_key_env":"MCA_X_LLM_API_KEY",
            "default_base_url":"","capabilities":{"chat":True,"streaming":True,"context_tokens":32768,"tools":True},
            "priority":4,"notes":"Any OpenAI-compatible endpoint via env. Optional Mamba/SSM or MLA-compatible servers plug in here; MCA-X does not retrofit MLA into arbitrary pretrained models."})
        self.register({"model_id":"local/extractive-fallback","provider":"local",
            "base_url_env":"","api_key_env":"","default_base_url":"",
            "capabilities":{"chat":False,"streaming":False,"context_tokens":0,"tools":False},
            "priority":99,"notes":"NOT an LLM. Extractive answer assembled from retrieved records when no provider is configured."})
    def register(self, model: dict):
        if is_banned_model(model.get("model_id","")):
            raise ValidationError(f"model '{model.get('model_id')}' is excluded by policy (no Gemma)")
        self.models[model["model_id"]] = model
        return model
    def list_models(self):
        out = []
        for m in sorted(self.models.values(), key=lambda x: x["priority"]):
            configured = bool(os.environ.get(m["api_key_env"])) if m["api_key_env"] else (m["provider"] == "local")
            if m["provider"] == "llama.cpp":
                configured = bool(os.environ.get(m["base_url_env"]))
            if m["provider"] == "custom":
                configured = bool(os.environ.get(m["base_url_env"]))
            out.append({**{k: v for k, v in m.items() if not k.endswith("_env")},
                        "configured": configured,
                        "api_key_env": m["api_key_env"] or None})
        return out
    def resolve_order(self, requested: str | None = None):
        if requested:
            if is_banned_model(requested):
                raise ValidationError(f"model '{requested}' is excluded by policy (no Gemma)")
            if requested not in self.models:
                # allow ad-hoc OpenAI-compatible model ids via custom provider
                return [{"model_id": requested, "provider": "custom",
                         "base_url_env": "MCA_X_LLM_BASE_URL", "api_key_env": "MCA_X_LLM_API_KEY",
                         "default_base_url": "", "capabilities": {}, "priority": 4}]
            return [self.models[requested]]
        return sorted(self.models.values(), key=lambda x: x["priority"])

REGISTRY = ModelRegistry()

def _approx_tokens(text: str) -> int: return max(1, len(text or "")//4)

def _extractive_answer(messages, context: str = "") -> str:
    question = ""
    for m in reversed(messages):
        if m.get("role") == "user": question = m.get("content",""); break
    if context.strip():
        lines = [l for l in context.splitlines() if l and not l.startswith("[record")]
        return ("[local extractive fallback — not an LLM; no provider configured] "
                "Based on retrieved MCA-X records: " + " ".join(lines[:4]))
    return ("[local extractive fallback — not an LLM; no provider configured] "
            f"No retrieved evidence available to answer: {question[:200]}")

def _call_openai_compatible(model, messages, timeout=30, max_tokens=1024, temperature=0.2):
    base = os.environ.get(model["base_url_env"], "") or model.get("default_base_url","")
    key = os.environ.get(model["api_key_env"], "") if model.get("api_key_env") else ""
    if not base: raise ValidationError(f"provider {model['provider']} not configured (set {model['base_url_env']})")
    if model["provider"] in ("nvidia","minimax") and not key:
        raise ValidationError(f"provider {model['provider']} not configured (set {model['api_key_env']})")
    payload = json.dumps({"model": model["model_id"], "messages": messages,
                          "max_tokens": max_tokens, "temperature": temperature}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=payload,
        headers={"Content-Type":"application/json",
                 **({"Authorization": f"Bearer {key}"} if key else {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
    text = data["choices"][0]["message"]["content"]
    usage = data.get("usage") or {}
    return text, usage

def generate(messages: list[dict], model_id: str | None = None, context: str = "",
             timeout: int = 30, retries: int = 1, max_tokens: int = 1024) -> dict:
    """Try providers in priority order with fallback; account tokens/cost approx."""
    if not messages: raise ValidationError("messages: required")
    order = REGISTRY.resolve_order(model_id)
    attempts, started = [], time.time()
    for model in order:
        if is_banned_model(model["model_id"]):
            attempts.append({"model_id": model["model_id"], "status": "excluded_by_policy"}); continue
        if model["provider"] == "local":
            text = _extractive_answer(messages, context)
            attempts.append({"model_id": model["model_id"], "status": "used"})
            return {"model_id": model["model_id"], "provider": "local", "text": text,
                    "is_llm": False, "attempts": attempts,
                    "usage": {"prompt_tokens_approx": _approx_tokens(json.dumps(messages)),
                              "completion_tokens_approx": _approx_tokens(text), "cost_usd_approx": 0.0},
                    "latency_ms": round((time.time()-started)*1000, 1)}
        for attempt in range(retries + 1):
            try:
                text, usage = _call_openai_compatible(model, messages, timeout, max_tokens)
                attempts.append({"model_id": model["model_id"], "status": "used", "attempt": attempt})
                return {"model_id": model["model_id"], "provider": model["provider"], "text": text,
                        "is_llm": True, "attempts": attempts,
                        "usage": {"prompt_tokens_approx": usage.get("prompt_tokens", _approx_tokens(json.dumps(messages))),
                                  "completion_tokens_approx": usage.get("completion_tokens", _approx_tokens(text)),
                                  "cost_usd_approx": None,
                                  "cost_note": "Provider pricing not hardcoded; token counts reported for operator costing."},
                        "latency_ms": round((time.time()-started)*1000, 1)}
            except Exception as e:  # not configured / network / provider error -> fallback
                attempts.append({"model_id": model["model_id"], "status": "failed",
                                 "attempt": attempt, "error": type(e).__name__ + ": " + str(e)[:200]})
                break  # do not hammer an unconfigured/failing provider
    raise ValidationError("no inference provider available and fallback disabled by request")

def health() -> dict:
    return {"models": REGISTRY.list_models(),
            "policy": "No Gemma (hard-excluded). Default NVIDIA Nemotron 3.5 Lightning, MiniMax M3.1 Flash fallback."}

# ---------------- streaming inference (SSE) (v0.3.0) ----------------
def _stream_openai_compatible(model, messages, timeout=60, max_tokens=1024,
                              temperature=0.2):
    """Yield delta text chunks from an OpenAI-compatible SSE stream."""
    base = os.environ.get(model["base_url_env"], "") or model.get("default_base_url", "")
    key = os.environ.get(model["api_key_env"], "") if model.get("api_key_env") else ""
    if not base:
        raise ValidationError(f"provider {model['provider']} not configured (set {model['base_url_env']})")
    if model["provider"] in ("nvidia", "minimax") and not key:
        raise ValidationError(f"provider {model['provider']} not configured (set {model['api_key_env']})")
    payload = json.dumps({"model": model["model_id"], "messages": messages,
                          "max_tokens": max_tokens, "temperature": temperature,
                          "stream": True}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream",
                 **({"Authorization": f"Bearer {key}"} if key else {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
                delta = obj["choices"][0].get("delta", {}).get("content") or ""
            except Exception:
                continue
            if delta:
                yield delta

def generate_stream(messages: list[dict], model_id: str | None = None,
                    context: str = "", timeout: int = 60,
                    max_tokens: int = 1024):
    """Yield {"type":"delta","text":...} events then a final
    {"type":"done", model_id, is_llm, usage...}. Provider fallback order
    and Gemma exclusion match generate(). A provider that fails before
    its first delta falls through to the next; the extractive fallback
    streams its labelled answer in chunks and is never presented as LLM."""
    if not messages:
        raise ValidationError("messages: required")
    order = REGISTRY.resolve_order(model_id)
    attempts, started = [], time.time()
    for model in order:
        if is_banned_model(model["model_id"]):
            attempts.append({"model_id": model["model_id"], "status": "excluded_by_policy"})
            continue
        if model["provider"] == "local":
            text = _extractive_answer(messages, context)
            attempts.append({"model_id": model["model_id"], "status": "used"})
            for i in range(0, len(text), 80):
                yield {"type": "delta", "text": text[i:i + 80]}
            yield {"type": "done", "model_id": model["model_id"], "provider": "local",
                   "is_llm": False, "attempts": attempts,
                   "usage": {"prompt_tokens_approx": _approx_tokens(json.dumps(messages)),
                             "completion_tokens_approx": _approx_tokens(text),
                             "cost_usd_approx": 0.0},
                   "latency_ms": round((time.time() - started) * 1000, 1)}
            return
        produced = False
        try:
            full = []
            for delta in _stream_openai_compatible(model, messages, timeout, max_tokens):
                produced = True
                full.append(delta)
                yield {"type": "delta", "text": delta}
            attempts.append({"model_id": model["model_id"], "status": "used"})
            yield {"type": "done", "model_id": model["model_id"],
                   "provider": model["provider"], "is_llm": True,
                   "attempts": attempts,
                   "usage": {"prompt_tokens_approx": _approx_tokens(json.dumps(messages)),
                             "completion_tokens_approx": _approx_tokens("".join(full)),
                             "cost_usd_approx": None},
                   "latency_ms": round((time.time() - started) * 1000, 1)}
            return
        except Exception as e:
            attempts.append({"model_id": model["model_id"], "status": "failed",
                             "error": type(e).__name__ + ": " + str(e)[:200]})
            if produced:
                yield {"type": "error", "model_id": model["model_id"],
                       "error": "stream interrupted after partial output",
                       "attempts": attempts}
                return
            continue
    yield {"type": "error", "error": "no inference provider available", "attempts": attempts}
