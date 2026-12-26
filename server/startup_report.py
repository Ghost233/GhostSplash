"""Startup options and confirmed native state, without loading model files."""

from .serve_options import SERVE_OPTIONS


def _text(value):
    return str(value).replace("\r", "\\r").replace("\n", "\\n")


def configuration_lines(args):
    yield "Startup configuration · on/off are configured flags; effective state follows Ready"
    for flag, value in (
        ("MODEL_DIRECTORY", args.model_root),
        ("--model", args.model),
        ("--chat-template", args.chat_template),
        ("--binary", args.binary),
        ("--port", args.port),
    ):
        yield f"  {flag} = {_text(value)}"
    automatic = {
        "max_memory",
        "expert_memory",
        "ple_memory",
        "sparse_kv_memory",
        "max_context",
        "default_reasoning_effort",
    }
    for option in SERVE_OPTIONS:
        value = getattr(args, option.dest)
        if option.secret:
            shown = "on (redacted)" if value else "off"
        elif isinstance(value, bool):
            shown = "on" if value else "off"
        elif value is None:
            shown = "auto" if option.dest in automatic else "off / unset"
            if option.dest == "idle_release":
                shown = "auto (default 600 s)"
            elif option.dest == "decode_share":
                shown = "default (0.5)"
        elif isinstance(value, list):
            shown = ", ".join(_text(option.text(item)) for item in value) or "none"
        else:
            shown = _text(option.text(value))
        yield f"  {option.flag} = {shown}"


def effective_lines(status, readiness, args=None):
    yield "Startup effective state · native snapshot after Ready"
    yield f"  Context = {readiness.max_context_tokens} tokens"
    yield f"  Native concurrent capacity = {readiness.max_concurrent_requests} (queue limit is separate)"
    yield f"  Vision = {'on' if readiness.vision else 'off'}"
    status = status if isinstance(status, dict) else {}
    transport = status.get("transport", {})
    stale = isinstance(transport, dict) and transport.get("status_stale") is True
    if stale:
        yield f"  Status = unknown (stale snapshot); {_text(transport.get('error', 'refresh pending'))}"
        status = {}
    elif not status:
        yield "  Status = unknown (native snapshot unavailable)"
    elif status.get("ready") is not True:
        yield "  Status = not ready; inspect /status and the engine error log"

    ane = status.get("ane_ffn", {})
    ane_state = {"split": "on", "off": "off", "stopped": "fallback"}.get(
        ane.get("state"), "unknown"
    )
    yield (
        f"  ANE = {ane_state}; share={ane.get('share', 'unknown')}; "
        f"minimum_rows={ane.get('minimum_rows', 'unknown')}; reason={_text(ane.get('reason') or 'none')}"
    )

    identity = status.get("identity", {})
    yield f"  KV = {_text(identity.get('kv', {}).get('format', 'unknown'))}"
    yield f"  Build = {_text(identity.get('cache', {}).get('build_id', 'unknown'))}"
    governor = status.get("memory_governor", {})
    yield (
        f"  macOS memory pressure = {_text(governor.get('system_pressure', 'unknown'))}; "
        f"growth_allowed={governor.get('growth_allowed', 'unknown')}"
    )
    if experts := status.get("streamed_experts"):
        yield (
            f"  Streamed experts = {experts.get('chunks', 'unknown')} live chunks; "
            f"floor={experts.get('floor_bytes', 'unknown')} bytes; "
            f"cap={experts.get('cap_bytes', 'unknown')} bytes"
        )
    yield f"  Metal budget = {governor.get('limit_bytes', 'unknown')} bytes"
    actual = status.get("memory_actual", {})
    yield f"  Metal allocated = {actual.get('allocated_bytes', 'unknown')} bytes"
    footprint = (governor.get("host_telemetry") or {}).get("phys_footprint_bytes")
    yield f"  Process physical footprint = {'unknown' if footprint is None else footprint} bytes"
    features = status.get("startup_features", {})
    drafter = features.get("drafter", "unknown")
    draft_state = (
        "off" if drafter == "none" else "unknown" if drafter == "unknown" else "on"
    )
    yield (
        f"  Drafter = {draft_state}; kind={_text(drafter)}; "
        f"layers={features.get('draft_layers', 'unknown')}; "
        f"block={features.get('draft_block_size', 'unknown')}; tokens={features.get('draft_tokens', 'unknown')}"
    )
    yield f"  Prefill block = {features.get('prefill_token_budget', 'unknown')} tokens (compiled)"
    yield f"  Prefill warmup geometry = {_text(status.get('warmup', {}).get('detail', 'unknown'))}"


def failure_line(stage, error, args):
    message = _text(error)
    # A diagnostic must not reveal a supplied API key, including an exception
    # whose message embeds one. Startup errors carry no request content.
    if args.api_key:
        message = message.replace(_text(args.api_key), "<redacted>")
    return f"Error · {message} · Startup state = error; stage={stage}; later stages unconfirmed"
