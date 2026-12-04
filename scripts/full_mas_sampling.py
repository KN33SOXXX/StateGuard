"""Lock native Full MAS decoding at SDK construction and verify the serialized request."""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import math
import sys
from threading import Lock
import time
from unittest.mock import patch

MODELS = {8110: "Qwen/Qwen3.5-9B", 8112: "Qwen/Qwen3.5-27B"}
INTENT = ContextVar("full_mas_intent", default=None)
WIRE = ContextVar("full_mas_wire", default=None)


class Boundary(BaseException):
    """A protocol or ownership failure must escape native policy retries."""


def sampling_profile():
    roles = json.loads(Path(__file__).with_name("full_mas_role_profile.json").read_text())
    return {
        "service_sampling": {
            str(port): dict(model=model, enabled=True, temperature=0.0, top_p=0.9,
                            max_tokens=1500, seed=0, enable_thinking=False,
                            role_variants=roles,
                            role_resolution="native model argument selects frozen port; actual resolved values in native_sampling.jsonl")
            for port, model in MODELS.items()
        },
        "role_cap_policy": {
            "source": "native_role_request", "receipt": "native_sampling.jsonl",
            "default_max_tokens": 1500, "default_top_p_if_omitted": 0.9,
            "role_key": "native module and function", "feasibility_verdict_max_tokens": 6144,
            "feasibility_force_thinking": False,
        },
    }


def native_role():
    frame = sys._getframe(1)
    while frame:
        module = frame.f_globals.get("__name__", "")
        if module.startswith("mm_agents.") and not module.endswith(".utils.llm_client"):
            return module + "." + frame.f_code.co_name
        frame = frame.f_back
    raise Boundary("Cannot attribute model request to a native role")


def request_settings(port, role, kwargs):
    if port not in MODELS or kwargs.get("model") != MODELS[port]:
        raise Boundary("Native role used an unexpected model or port")
    if kwargs.get("stream") or "max_completion_tokens" in kwargs:
        raise Boundary("Unexpected native completion form")
    cap = kwargs.get("max_tokens")
    if type(cap) is not int or cap < 1:
        raise Boundary("Native role did not supply a positive output token cap")
    temperature = kwargs.get("temperature", 0.0)
    top_p = kwargs.get("top_p", 0.9)
    if not all(type(x) in (int, float) and math.isfinite(x) for x in (temperature, top_p)):
        raise Boundary("Invalid native role sampling parameter")
    return dict(port=port, role=role, model=MODELS[port], temperature=temperature,
                top_p=top_p, max_tokens=cap, seed=0, enable_thinking=False)


def verify_body(intent, method, url, data):
    if (not intent or url.scheme != "http" or url.host != "127.0.0.1"
            or url.path != "/v1/chat/completions" or url.port != intent["port"] or method != "POST"):
        raise Boundary("Unscoped local model request")
    payload = json.loads(data)
    for key in ("model", "temperature", "top_p", "max_tokens", "seed"):
        val = payload.get(key)
        if type(val) is bool or val != intent[key]:
            raise Boundary("Serialized sampling differs from native role: " + key)
    if (payload.get("stream", False) is not False
            or payload.get("chat_template_kwargs", {}).get("enable_thinking") is not False):
        raise Boundary("Serialized native request changed thinking or streaming")
    return dict(intent, unix=time.time(), request_sha256=hashlib.sha256(data).hexdigest())


@contextmanager
def lock_sampling(path, LLMClient, *, role_resolver=native_role):
    import httpx
    from openai._base_client import SyncAPIClient
    from openai.resources.chat.completions import Completions

    dispatch = LLMClient._call_llm_vllm
    create = Completions.create
    lock = Lock()

    def native_dispatch(self, payload):
        # The feasibility judge requests thinking separately. Keep its declared
        # role cap (6144 by default) without the transport's 15000 thinking floor.
        return dispatch(self, dict(payload, force_thinking=False))

    def completion(self, *args, **kwargs):
        url = self._client.base_url
        if args or url.scheme != "http" or url.host != "127.0.0.1":
            raise Boundary("Unexpected native OpenAI endpoint")
        intent = request_settings(url.port, role_resolver(), kwargs)
        kwargs.update({k: intent[k] for k in ("seed", "top_p", "temperature", "max_tokens")})
        body = dict(kwargs.get("extra_body") or {})
        body["chat_template_kwargs"] = dict(body.get("chat_template_kwargs") or {}, enable_thinking=False)
        token = INTENT.set(intent)
        try:
            return create(self, **dict(kwargs, extra_body=body))
        finally:
            INTENT.reset(token)

    def verify_send(send):
        def verified(self, request, **kwargs):
            url = request.url
            if url.port not in MODELS or WIRE.get() is request:
                return send(self, request, **kwargs)
            row = verify_body(INTENT.get(), request.method, url, request.content)
            with lock:
                receipt.write(json.dumps(row, allow_nan=False) + "\n")
            token = WIRE.set(request)
            try:
                return send(self, request, **kwargs)
            finally:
                WIRE.reset(token)
        return verified

    with path.open("x", buffering=1) as receipt, ExitStack() as stack:
        stack.enter_context(patch.object(LLMClient, "_call_llm_vllm", native_dispatch))
        stack.enter_context(patch.object(Completions, "create", completion))
        for cls, name in [(httpx.Client, "send"), (SyncAPIClient, "_send_request")]:
            if hasattr(cls, name):
                stack.enter_context(patch.object(cls, name, verify_send(getattr(cls, name))))
        yield
