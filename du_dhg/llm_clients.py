"""Zero-dependency HTTP clients (vLLM / OpenAI / Retriever) + deterministic offline backends.

Uses Python stdlib `urllib.request` so the entire library imports and runs without
requiring `requests` or `numpy`, while remaining 100% OpenAI-compatible on GPU servers.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
import urllib.request
from typing import Any

from .bm25 import SimpleBM25, tokenize
from .config import DUDHGConfig

_rr_lock = threading.Lock()
_rr_idx = 0


def dot_product(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Robustly parse the outermost JSON object from LLM output."""
    s = (text or "").strip()
    if "```" in s:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S)
        if m:
            s = m.group(1)
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    cand = s[start : end + 1]
    try:
        obj = json.loads(cand)
        return obj if isinstance(obj, dict) else None
    except Exception:
        cand2 = re.sub(r",\s*([}\]])", r"\1", cand)
        try:
            obj = json.loads(cand2)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_json(url: str, headers: dict[str, str], timeout: int) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class VLLMClient:
    """Round-robin OpenAI-compatible client across local vLLM servers (e.g. Qwen3-8B).

    Supports explicit `port` pinning so `/tokenize` precheck, `/v1/models` max_model_len
    inspection, and `/v1/chat/completions` generation hit the EXACT same server instance.
    """

    def __init__(self, cfg: DUDHGConfig):
        self.cfg = cfg
        self._model_max_len_cache: dict[int, int | None] = {}

    def pin_port(self) -> int:
        return self._next_port()

    def _next_port(self) -> int:
        global _rr_idx
        with _rr_lock:
            p = self.cfg.vllm_ports[_rr_idx % len(self.cfg.vllm_ports)]
            _rr_idx += 1
            return p

    def get_model_max_len(self, *, port: int | None = None, timeout: int = 15) -> int | None:
        """Query vLLM `/v1/models` to read the server's real `max_model_len`."""
        p = port if port is not None else self._next_port()
        if p in self._model_max_len_cache:
            return self._model_max_len_cache[p]
        try:
            url = f"http://{self.cfg.vllm_host}:{p}/v1/models"
            data = _http_get_json(url, {"Content-Type": "application/json"}, timeout)
            items = data.get("data") or []
            chosen: int | None = None
            for m in items:
                if isinstance(m, dict):
                    ml = m.get("max_model_len")
                    if ml is not None:
                        if m.get("id") == self.cfg.vllm_model or chosen is None:
                            chosen = int(ml)
                            if m.get("id") == self.cfg.vllm_model:
                                break
            self._model_max_len_cache[p] = chosen
            return chosen
        except Exception:
            return None

    def count_tokens(
        self,
        prompt: str,
        *,
        system: str | None = None,
        port: int | None = None,
        strict: bool = False,
        timeout: int = 30,
    ) -> int | None:
        """Query vLLM `/tokenize` endpoint for exact prompt token verification (prevents silent truncation)."""
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {
            "model": self.cfg.vllm_model,
            "messages": msgs,
            "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": self.cfg.enable_thinking},
        }
        headers = {"Content-Type": "application/json"}
        p = port if port is not None else self._next_port()
        try:
            url = f"http://{self.cfg.vllm_host}:{p}/tokenize"
            data = _http_post_json(url, body, headers, timeout)
            if "count" in data and data["count"] is not None:
                return int(data["count"])
            if isinstance(data.get("tokens"), list):
                return len(data["tokens"])
            if strict:
                raise RuntimeError(f"vLLM /tokenize returned unexpected payload on port {p}: {list(data.keys())}")
        except Exception as exc:
            if strict:
                raise RuntimeError(f"vLLM /tokenize failed on port {p}: {exc}") from exc
            return None
        return None

    def generate_with_usage(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 900,
        repetition_penalty: float = 1.08,
        json_mode: bool = False,
        port: int | None = None,
        timeout: int = 180,
    ) -> tuple[str, str, dict[str, int]]:
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {
            "model": self.cfg.vllm_model,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "repetition_penalty": repetition_penalty,
            "chat_template_kwargs": {"enable_thinking": self.cfg.enable_thinking},
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        headers = {"Content-Type": "application/json"}
        last_err: Exception | None = None
        for attempt in range(5):
            p = port if port is not None else self._next_port()
            try:
                url = f"http://{self.cfg.vllm_host}:{p}/v1/chat/completions"
                data = _http_post_json(url, body, headers, timeout)
                ch = data["choices"][0]
                raw_usage = data.get("usage")
                usage: dict[str, int] = {}
                if isinstance(raw_usage, dict):
                    if raw_usage.get("prompt_tokens") is not None:
                        usage["prompt_tokens"] = int(raw_usage["prompt_tokens"])
                    if raw_usage.get("completion_tokens") is not None:
                        usage["completion_tokens"] = int(raw_usage["completion_tokens"])
                    if raw_usage.get("total_tokens") is not None:
                        usage["total_tokens"] = int(raw_usage["total_tokens"])
                return ch["message"]["content"].strip(), ch.get("finish_reason", "stop"), usage
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"vLLM call failed after 5 retries: {last_err}")

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 900,
        repetition_penalty: float = 1.08,
        json_mode: bool = False,
        timeout: int = 180,
    ) -> tuple[str, str]:
        text, finish, _ = self.generate_with_usage(
            prompt,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
            json_mode=json_mode,
            timeout=timeout,
        )
        return text, finish


class OpenAIChatClient:
    """Generic OpenAI-compatible Chat Completions client for strong teacher checks."""

    def __init__(self, cfg: DUDHGConfig):
        self.cfg = cfg

    def generate_with_usage(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 900,
        json_mode: bool = False,
        timeout: int = 120,
        **_: Any,
    ) -> tuple[str, str, dict[str, int]]:
        if not self.cfg.api_key:
            raise ValueError("OPENAI_API_KEY is not set.")
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {
            "model": self.cfg.api_model,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.cfg.api_base_url.rstrip('/')}/chat/completions"
        last_err: Exception | None = None
        for attempt in range(5):
            try:
                data = _http_post_json(url, body, headers, timeout)
                ch = data["choices"][0]
                raw_usage = data.get("usage")
                usage: dict[str, int] = {}
                if isinstance(raw_usage, dict):
                    if raw_usage.get("prompt_tokens") is not None:
                        usage["prompt_tokens"] = int(raw_usage["prompt_tokens"])
                    if raw_usage.get("completion_tokens") is not None:
                        usage["completion_tokens"] = int(raw_usage["completion_tokens"])
                    if raw_usage.get("total_tokens") is not None:
                        usage["total_tokens"] = int(raw_usage["total_tokens"])
                return ch["message"]["content"].strip(), ch.get("finish_reason", "stop"), usage
            except Exception as exc:
                last_err = exc
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"OpenAI API call failed after 5 retries: {last_err}")

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 900,
        json_mode: bool = False,
        timeout: int = 120,
        **kwargs: Any,
    ) -> tuple[str, str]:
        text, finish, _ = self.generate_with_usage(
            prompt,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            timeout=timeout,
            **kwargs,
        )
        return text, finish


class RetrieverServiceClient:
    """HTTP client for Qwen3-Embedding-4B + Qwen3-Reranker-4B FastAPI service."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def embed(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Content-Type": "application/json"}
        vecs: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            chunk = [t[:8000] for t in texts[start : start + batch_size]]
            for attempt in range(5):
                try:
                    data = _http_post_json(
                        f"{self.base_url}/v1/embeddings", {"input": chunk}, headers, timeout=180
                    )
                    items = sorted(data["data"], key=lambda x: x["index"])
                    vecs.extend(l2_normalize([float(v) for v in x["embedding"]]) for x in items)
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(1.5 * (attempt + 1))
        return vecs

    def rerank(self, query: str, documents: list[str], max_length: int = 1024) -> list[tuple[int, float]]:
        if not documents:
            return []
        headers = {"Content-Type": "application/json"}
        docs = [d[:2200] for d in documents]
        for attempt in range(5):
            try:
                data = _http_post_json(
                    f"{self.base_url}/v1/rerank",
                    {"query": query[:1200], "documents": docs, "max_length": max_length},
                    headers,
                    timeout=240,
                )
                return [(int(x["index"]), float(x["relevance_score"])) for x in data["results"]]
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return []


class LocalHashEmbedder:
    """Deterministic bag-of-tokens hashed embedding (zero external dependencies)."""

    def __init__(self, dim: int = 128):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for tok in tokenize(text):
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                idx = h % self.dim
                sign = 1.0 if (h >> 8) & 1 else -1.0
                vec[idx] += sign
            out.append(l2_normalize(vec))
        return out


class LocalBM25Reranker:
    """Deterministic bilingual lexical reranker calibrated to logit-like scores for offline tests."""

    def rerank(self, query: str, documents: list[str], max_length: int = 1024) -> list[tuple[int, float]]:
        if not documents:
            return []
        clipped = [d[:max_length] for d in documents]
        bm25 = SimpleBM25(clipped)
        q_toks = set(tokenize(query))
        raw_scores = bm25.scores(query)
        ranked: list[tuple[int, float]] = []
        for idx, b_sc in enumerate(raw_scores):
            d_toks = set(tokenize(clipped[idx]))
            overlap = len(q_toks & d_toks) / max(1, len(q_toks))
            # Calibrate roughly onto [-1, 5] so tests mirror Qwen3-Reranker logit gates
            score = round(b_sc * 0.9 + overlap * 3.5, 4)
            ranked.append((idx, score))
        ranked.sort(key=lambda x: (-x[1], x[0]))
        return ranked
