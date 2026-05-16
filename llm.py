import requests

DEFAULT_NUM_CTX = 8192


def ask(
    prompt: str,
    model: str,
    url: str = "http://localhost:11434",
    *,
    system: str | None = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repeat_penalty: float = 1.15,
    num_ctx: int = DEFAULT_NUM_CTX,
) -> str:
    """Single call to Ollama /api/generate.

    Phase 1 additions:
    - `system` — separate system prompt slot (we put shared style rules here).
    - `temperature` / `top_p` — caller-controlled sampling.
    - `repeat_penalty` — discourages the model from looping on long generations.
    - `num_ctx` — explicit context window so Ollama doesn't silently truncate.
    """
    payload: dict = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "repeat_penalty": repeat_penalty,
            "num_ctx": num_ctx,
        },
    }
    if system:
        payload["system"] = system
    resp = requests.post(f"{url}/api/generate", json=payload, timeout=600)
    resp.raise_for_status()
    return resp.json()["response"].strip()
