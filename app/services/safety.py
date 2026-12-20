import threading
from functools import lru_cache
from pathlib import Path
from nemoguardrails import LLMRails, RailsConfig

_init_lock = threading.Lock()


@lru_cache(maxsize=1)
def _build():
    return LLMRails(RailsConfig.from_path(str(Path(__file__).resolve().parents[2] / 'guardrails')))


def rails():
    # NeMo registers global state on construction; building it from two threads at once fails.
    with _init_lock:
        return _build()


async def allowed(messages):
    result = await rails().check_async(messages=messages)
    return getattr(result.status, 'value', result.status).lower() == 'passed'
