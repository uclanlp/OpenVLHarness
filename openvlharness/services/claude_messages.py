"""Claude through Anthropic's Messages API: request encoding, transport and parsing.

ModelAdapter keeps the agent's history in each provider's native form. For a profile
with adapter "messages" it calls the functions here, which turn the harness's
chat-style messages and function schemas into Messages content blocks, send requests
with the Anthropic SDK (`pip install 'openvlharness[claude]'`) and read replies back.

Claude models since Claude 5 always think, and each thinking block is bound to the
conversation before it: a request whose earlier turns differ from the ones the block
was produced in is rejected. The history is therefore append-only, and every assistant
turn goes back exactly as Claude returned it, thinking blocks included.

Server-side fallbacks are on by default (`fallbacks: "default"`): when Claude's safety
classifiers decline a request, Anthropic re-runs it on the model it recommends for
that refusal category and returns that model's answer. fallback_info reports such
turns, and echo_content sends them back in the form the API requires.
"""
import base64
import binascii
import copy as cp
import io
import json
import math
import re

#: Claude 4.7 and later models read an image at up to 2,576 px on its long edge and
#: 4,784 visual tokens (one per 28 x 28 px patch); the API downsizes larger images.
MAX_EDGE = 2576
MAX_VISUAL_TOKENS = 4784
#: The API rejects an image over 10 MB once base64-encoded.
MAX_IMAGE_BASE64 = 10_000_000
MEDIA_TYPES = {"JPEG": "image/jpeg", "PNG": "image/png", "GIF": "image/gif", "WEBP": "image/webp"}
EFFORTS = ("low", "medium", "high", "xhigh", "max")
#: "default" lets Anthropic pick the fallback model for each refusal category.
FALLBACK_MODES = ("default", "none")
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MIN_SDK = (2, 15)
_DATA_URL = re.compile(r"data:[^,;]*(?:;[^,;]*)*;base64,(?P<data>.*)", re.DOTALL)


def resized_size(width, height, max_edge=MAX_EDGE, max_tokens=MAX_VISUAL_TOKENS):
    """Return the (width, height) the API resizes an image to, before its padding.

    Anthropic's reference rule: the largest aspect-preserving size whose sides, rounded
    up to whole 28 px patches, stay within max_edge and whose patch count stays within
    max_tokens. An image that already fits is returned unchanged.
    """
    def fits(w, h):
        return (math.ceil(w / 28) * 28 <= max_edge and math.ceil(h / 28) * 28 <= max_edge
                and math.ceil(w / 28) * math.ceil(h / 28) <= max_tokens)

    if fits(width, height):
        return width, height
    if height > width:
        resized_h, resized_w = resized_size(height, width, max_edge, max_tokens)
        return resized_w, resized_h
    aspect = width / height
    lo, hi = 1, width  # lo always fits; hi never does
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def image_block(url):
    """Return a Messages image block for a data URL or an HTTP(S) URL.

    A data URL image goes as base64. It is sent byte for byte when it is a JPEG, PNG,
    GIF or WebP that the model reads at full size; otherwise it is downsized to the
    size the API would read it at (so the model sees the same pixels) or converted,
    which also keeps every image under the per-image limit the API applies to requests
    with more than 20 images. HTTP(S) URLs are left for the API to fetch.

    Raises:
        ValueError: The URL is neither a base64 data URL nor HTTP(S), or does not decode.
        OSError: The image cannot be read.
    """
    if not isinstance(url, str) or not url:
        raise ValueError("An image_url item must carry a URL")
    if url.startswith(("http://", "https://")):
        return {"type": "image", "source": {"type": "url", "url": url}}
    match = _DATA_URL.fullmatch(url)
    if not match:
        raise ValueError("Claude takes images as base64 data URLs or HTTP(S) URLs")
    try:
        raw = base64.b64decode(re.sub(r"\s+", "", match["data"]), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Image data URL does not decode as base64") from exc
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as image:
        media = MEDIA_TYPES.get(image.format or "")
        size = resized_size(*image.size)
        encoded = base64.b64encode(raw).decode("ascii")
        if media and size == image.size and len(encoded) <= MAX_IMAGE_BASE64:
            return {"type": "image", "source": {"type": "base64", "media_type": media, "data": encoded}}
        alpha = image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info)
        frame = image.convert("RGBA" if alpha else "RGB")
    if size != frame.size:
        frame = frame.resize(size, Image.Resampling.LANCZOS)
    attempts = ([("JPEG", 95)] if media == "image/jpeg" and not alpha else [("PNG", None)]) + [("JPEG", 95), ("JPEG", 85)]
    for kind, quality in attempts:
        buffer = io.BytesIO()
        if kind == "JPEG":
            flat = frame
            if frame.mode == "RGBA":
                flat = Image.new("RGB", frame.size, "white")
                flat.paste(frame, mask=frame.getchannel("A"))
            flat.save(buffer, format="JPEG", quality=quality)
        else:
            frame.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        if len(encoded) <= MAX_IMAGE_BASE64:
            break
    return {"type": "image", "source": {"type": "base64", "media_type": MEDIA_TYPES[kind], "data": encoded}}


def content_blocks(content):
    """Translate chat-style content (a string, or text and image_url items) into Messages blocks.

    Empty text is dropped, since the API rejects empty text blocks. Items that are
    already Messages blocks pass through.
    """
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks = []
    for item in content if isinstance(content, list) else []:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "text":
            if item.get("text"):
                blocks.append({"type": "text", "text": item["text"]})
        elif kind == "image_url":
            url = item.get("image_url")
            blocks.append(image_block(url.get("url") if isinstance(url, dict) else url))
        elif kind in {"image", "document", "tool_result"}:
            blocks.append(cp.deepcopy(item))
    return blocks


def encode_message(message):
    """Copy a chat-style message into Messages form; system text stays a system item."""
    if message["role"] == "system":
        content = message.get("content")
        text = content if isinstance(content, str) else "\n".join(
            b["text"] for b in content_blocks(content) if b["type"] == "text")
        return {"role": "system", "content": text}
    return {"role": message["role"], "content": content_blocks(message.get("content"))}


def _tool(schema):
    function = schema["function"]
    parameters = cp.deepcopy(function.get("parameters") or {"type": "object", "properties": {}})
    # As for the Responses API: the input schema must be a plain object at the top level.
    for key in ("oneOf", "anyOf", "allOf", "enum", "not"):
        parameters.pop(key, None)
    parameters.setdefault("type", "object")
    tool = {"name": function["name"], "input_schema": parameters}
    if function.get("description"):
        tool["description"] = function["description"]
    return tool


def _tool_choice(choice):
    if isinstance(choice, dict):
        return cp.deepcopy(choice)
    if choice == "none":
        return {"type": "none"}
    # The harness runs one tool call per turn; "required" is forced tool use, which
    # Claude Fable 5.1 and later, Opus 5.5 and later and Sonnet 5.5 and later reject.
    return {"type": "any" if choice == "required" else "auto", "disable_parallel_tool_use": True}


def payload(model, messages, tools=None, tool_choice="auto", options=None):
    """Build a Messages request body without mutating messages or tool schemas.

    Leading system items become the top-level system prompt. Thinking is adaptive (on
    every Claude model since Claude 5 it cannot be turned off) and returns readable
    summaries for the trajectory; reasoning_effort sets output_config.effort. The whole
    request is cached, so each turn reads the previous turn's prefix from the cache.
    fallbacks "default" adds the server-side fallback beta.
    """
    options = options or {}
    rest = list(messages)
    system = []
    while rest and rest[0].get("role") == "system":
        system.append(rest.pop(0)["content"])
    body = {"model": model, "max_tokens": options["max_tokens"], "messages": cp.deepcopy(rest),
            "thinking": {"type": "adaptive", "display": "summarized"},
            "cache_control": {"type": "ephemeral"}}
    if system:
        body["system"] = "\n\n".join(system)
    if options.get("reasoning_effort"):
        body["output_config"] = {"effort": options["reasoning_effort"]}
    if tools:
        body["tools"] = [_tool(t) for t in tools]
        body["tool_choice"] = _tool_choice(tool_choice)
    if options.get("fallbacks", "none") == "default":
        body.update(betas=[FALLBACK_BETA], fallbacks="default")
    return body


def client(base, key, timeout, retry, workspace_id=None):
    """Create an Anthropic SDK client; with no key, the SDK finds credentials itself.

    Without a key the SDK reads ANTHROPIC_API_KEY or an `ant auth login` sign-in.
    workspace_id sends the anthropic-workspace-id header that an API key not scoped to
    one workspace needs.

    Raises:
        RuntimeError: The Anthropic SDK is missing or older than 2.15.
    """
    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError("Claude models need the Anthropic SDK: pip install 'openvlharness[claude]'") from exc
    version = tuple(int(part) for part in re.findall(r"\d+", anthropic.__version__)[:2])
    if version < MIN_SDK:
        raise RuntimeError(f"Claude models need anthropic>=2.15 (found {anthropic.__version__}): "
                           "pip install -U 'openvlharness[claude]'")
    settings = {"base_url": base, "timeout": timeout, "max_retries": retry}
    if key and str(key).lower() not in {"empty", "none"}:
        settings["api_key"] = key
    if workspace_id:
        settings["default_headers"] = {"anthropic-workspace-id": workspace_id}
    return anthropic.Anthropic(**settings)


def send(sdk_client, body, endpoint):
    """Send one request and return the final message as a plain dict.

    The request streams, which the SDK requires for large max_tokens, and only the
    final message is read. A body with betas (server-side fallbacks) goes through the
    SDK's beta Messages API. SDK errors become RuntimeError, as other providers' HTTP
    failures do, after the SDK's own retries.
    """
    import anthropic
    api = sdk_client.beta.messages if "betas" in body else sdk_client.messages
    try:
        with api.stream(**body) as stream:
            return stream.get_final_message().to_dict(mode="json")
    except anthropic.APIStatusError as exc:
        raise RuntimeError(f"Model request failed at endpoint {endpoint}: HTTP {exc.status_code}: {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise RuntimeError(f"Model request failed at endpoint {endpoint}: {exc}") from exc


def parse(response, turn_idx, logger=None):
    """Return (text, calls, content) from a Messages reply.

    content is the reply's block list, kept to go back unchanged. A refusal (by the whole
    fallback chain, when fallbacks are on) returns no text and no calls. A tool call runs
    only when the reply stopped for it: in a reply cut off at max_tokens the call becomes
    a parse_error, as do multiple calls in one turn. After a fallback mid-reply, text
    before the switch is kept (the fallback model continued from it) and tool calls
    before it are dropped.

    Raises:
        RuntimeError: The reply has no content list.
    """
    content = response.get("content")
    if not isinstance(content, list):
        raise RuntimeError("Invalid messages payload: content must be a list")
    stop = response.get("stop_reason")
    if stop == "refusal":
        if logger:
            logger.warning("Claude declined the request: %s", response.get("stop_details"))
        return "", [], content
    blocks = [b for b in content if isinstance(b, dict)]
    text = "".join(b.get("text") or "" for b in blocks if b.get("type") == "text").strip()
    switch = max((i for i, b in enumerate(blocks) if b.get("type") == "fallback"), default=-1)
    calls = []
    for idx, block in enumerate(b for b in blocks[switch + 1:] if b.get("type") == "tool_use"):
        args = block.get("input")
        error = None
        if not isinstance(args, dict):
            error = {"code": "invalid_tool_arguments_type", "message": "Tool call input must be a JSON object.",
                     "details": {"decoded_type": type(args).__name__}}
            args = {}
        if stop != "tool_use":
            error = {"code": "incomplete_tool_call",
                     "message": f"The reply stopped ({stop}) before the tool call was complete. Issue it again."}
        calls.append({"id": block.get("id") or f"toolu_{turn_idx + 1}_{idx + 1}", "name": block.get("name") or "",
                      "raw_arguments": json.dumps(args, ensure_ascii=False), "args": args, "parse_error": error})
    if len(calls) > 1:
        for call in calls:
            call["parse_error"] = {"code": "multiple_tool_calls_not_allowed",
                                   "message": "Multiple tool calls in one assistant message are not allowed. "
                                              "Call at most one tool per turn."}
    return text, calls, content


def echo_content(content):
    """Return a reply's content as it must go back in the next request.

    Without a fallback block this is the content unchanged. After a fallback mid-reply,
    the API takes back only text, fallback blocks and paired server-tool blocks from
    before the last switch, and everything after it.
    """
    content = cp.deepcopy(content)
    switch = max((i for i, b in enumerate(content) if isinstance(b, dict) and b.get("type") == "fallback"), default=-1)
    if switch < 0:
        return content
    before = [b for b in content[:switch] if isinstance(b, dict)]
    results = {b.get("tool_use_id") for b in before if str(b.get("type", "")).endswith("_tool_result")}
    used = {b.get("id") for b in before if b.get("type") == "server_tool_use"} & results
    kept = [b for b in before if b.get("type") in ("text", "fallback")
            or (b.get("type") == "server_tool_use" and b.get("id") in used)
            or (str(b.get("type", "")).endswith("_tool_result") and b.get("tool_use_id") in used)]
    return kept + content[switch:]


def fallback_info(response):
    """Return which model answered when a fallback model served the reply, else None.

    A fallback_message entry in usage.iterations marks a reply served by a fallback model,
    including later turns that Anthropic routes straight to it; fallback blocks mark
    where the switch happened. Top-level usage covers only the serving attempt, so the
    per-attempt usage is kept here.
    """
    if not isinstance(response, dict):
        return None
    iterations = (response.get("usage") or {}).get("iterations") or []
    switches = [{"from": (b.get("from") or {}).get("model"), "to": (b.get("to") or {}).get("model"),
                 "category": (b.get("trigger") or {}).get("category")}
                for b in response.get("content") or [] if isinstance(b, dict) and b.get("type") == "fallback"]
    if not switches and not any(isinstance(i, dict) and i.get("type") == "fallback_message" for i in iterations):
        return None
    return {"served_by": response.get("model"), "stop_reason": response.get("stop_reason"),
            "switches": switches, "iterations": cp.deepcopy(iterations)}


def incomplete_reason(response):
    """Return why a Messages reply did not end normally, or None."""
    return {"max_tokens": "max_tokens", "refusal": "refusal",
            "model_context_window_exceeded": "model_context_window_exceeded"}.get(response.get("stop_reason"))
