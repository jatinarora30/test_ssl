import os
import time
from openai import OpenAI, APIConnectionError, APITimeoutError, RateLimitError, InternalServerError

_HERE = os.path.dirname(os.path.abspath(__file__))

# Network/rate-limit/server errors are retried for up to this long before the run stops
# (a stopped run can be resumed by re-running the same command).
MAX_WAIT_S = 30 * 60
_RETRYABLE = (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)

PLACEHOLDER = "YOUR_OPENAI_API_KEY_HERE"

def load_api_key(path: str = "api.txt") -> str:
    # Key file first (./api.txt, then core/api.txt), environment as fallback.
    for p in (path, os.path.join(_HERE, os.path.basename(path))):
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                key = f.read().strip()
            if key and key != PLACEHOLDER:
                return key
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(f"No OpenAI key: put it in core/{path} or set OPENAI_API_KEY")
    return key

def _with_retry(create):
    def wrapped(*args, **kwargs):
        delay, waited = 2, 0
        while True:
            try:
                return create(*args, **kwargs)
            except _RETRYABLE as e:
                if waited >= MAX_WAIT_S:
                    raise
                print(f"[api] {type(e).__name__}: retrying in {delay}s (waited {waited}s so far)", flush=True)
                time.sleep(delay)
                waited += delay
                delay = min(delay * 2, 60)
    return wrapped

def make_client(api_key_path: str = "api.txt") -> OpenAI:
    # gzip only: the installed brotli package is incompatible with the HTTP client's decoder
    client = OpenAI(api_key=load_api_key(api_key_path), default_headers={"Accept-Encoding": "gzip"},
                    timeout=60.0, max_retries=0)
    client.chat.completions.create = _with_retry(client.chat.completions.create)
    return client
