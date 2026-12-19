"""Free, key-less LLM backends.

* OllamaLLM   - talks to a local Ollama server (https://ollama.com). Runs
                Llama-3.x / Mistral / Qwen on a laptop CPU or GPU. JSON mode on.
* HFLocalLLM  - loads a small instruct model with Hugging Face transformers.
                Handy on Google Colab's free GPU where Ollama is awkward.

Both expose: generate(system: str, user: str) -> str
"""

from __future__ import annotations

import json
import logging

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class OllamaLLM:
    def __init__(self, model: str = "llama3.2:3b", url: str = "http://localhost:11434", timeout: int = 180):
        self.model, self.url, self.timeout = model, url.rstrip("/"), timeout

    def generate(self, system: str, user: str) -> str:
        import requests

        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "format": "json",          # constrain output to valid JSON
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 8192},
        }
        try:
            r = requests.post(f"{self.url}/api/chat", json=payload, timeout=self.timeout)
            r.raise_for_status()
        except Exception as e:
            raise LLMError(
                f"Could not reach Ollama at {self.url} ({e}). Is `ollama serve` running and "
                f"`ollama pull {self.model}` done?"
            ) from e
        return r.json()["message"]["content"]


class HFLocalLLM:
    def __init__(self, model: str = "Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens: int = 1024):
        try:
            from transformers import pipeline
            from transformers.utils import logging as hf_logging
        except ImportError as e:
            raise LLMError("pip install transformers accelerate torch") from e
        hf_logging.set_verbosity_error()  # hide "use a dataset" / sampling-flag chatter
        try:
            self._pipe = pipeline("text-generation", model=model, device_map="auto", torch_dtype="auto")
        except Exception as e:
            raise LLMError(f"Could not load {model}: {e}") from e
        # greedy decoding: drop the sampling defaults shipped in the model's generation_config
        for gc in {id(c): c for c in (self._pipe.model.generation_config,
                                      getattr(self._pipe, "generation_config", None)) if c is not None}.values():
            gc.temperature = gc.top_p = gc.top_k = None
            gc.do_sample = False
        self.max_new_tokens = max_new_tokens

    def generate(self, system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        out = self._pipe(messages, max_new_tokens=self.max_new_tokens, do_sample=False,
                         temperature=None, top_p=None, top_k=None)
        return out[0]["generated_text"][-1]["content"]


def parse_json_loose(text: str):
    """Parse JSON even if a model wraps it in prose or ```json fences."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("\n") + 1 :] if "\n" in text else text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start, end = text.find(open_ch), text.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    repaired = _repair_truncated(text)
    if repaired is not None:
        log.info("LLM output was cut off; kept the %d complete entries", len(repaired.get("results", [])))
        return repaired
    raise LLMError(f"Model did not return valid JSON: {text[:200]!r}")


def _repair_truncated(text: str):
    """Output cut off by the token limit: keep every complete entry before the cut."""
    start = text.find("{")
    if start == -1:
        return None
    ends = [i for i, ch in enumerate(text) if ch == "}" and i > start]
    for end in reversed(ends):
        for suffix in ("]}", "}"):
            try:
                data = json.loads(text[start : end + 1] + suffix)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data
    return None


def make_llm(backend: str, cfg) -> OllamaLLM | HFLocalLLM | None:
    if backend == "ollama":
        return OllamaLLM(cfg.ollama_model, cfg.ollama_url)
    if backend == "hf":
        return HFLocalLLM(cfg.hf_model)
    if backend == "rules":
        return None
    raise ValueError(f"Unknown backend {backend!r}; choose ollama | hf | rules")
