#!/usr/bin/env python3
"""Run a quick, single-request benchmark with selected local Splash launchers."""

import argparse
import contextlib
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def request(port, path, body=None, timeout=5):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def launcher_port(path):
    seen = set()
    while path not in seen:
        seen.add(path)
        source = path.read_text()
        matches = re.findall(r"^port=(\d+)\s*$", source, re.MULTILINE)
        if len(matches) == 1 and 1 <= int(matches[0]) <= 65535:
            return int(matches[0])
        # Compatibility launchers delegate to another script in this directory.
        target = re.findall(r'^exec sh "\$repo/([^/"\n]+)"', source, re.MULTILINE)
        if matches or len(target) != 1:
            break
        path = path.parent / target[0]
    raise ValueError(f"{path}: cannot determine a single launcher port")


def check_port(port):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("0.0.0.0", port))


def stop(process):
    # The launcher execs the server, which starts its native engine in the same
    # new process group. Never signal an existing service or another group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def wait_ready(process, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"launcher exited with status {process.returncode}")
        try:
            status = request(port, "/status", timeout=2)
            if status.get("instance", {}).get("pid") != process.pid:
                raise RuntimeError(
                    "port belongs to another process; refusing to benchmark it"
                )
            if status.get("ready") and not status.get("transport", {}).get(
                "status_stale", False
            ):
                return status
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"server was not ready within {timeout:g}s")


def make_prompt(port, target, nonce, timeout):
    prefix = f"Benchmark {nonce}. Read the following notes.\n"
    filler = "The project archive contains implementation notes, tests, and practical examples. "
    suffix = "\nWrite a detailed numbered list of practical software engineering recommendations."

    def candidate(length):
        text = prefix + (filler * (length // len(filler) + 1))[:length] + suffix
        messages = [{"role": "user", "content": text}]
        rendered = request(port, "/apply-template", {"messages": messages}, timeout)[
            "prompt"
        ]
        count = len(
            request(port, "/tokenize", {"content": rendered}, timeout)["tokens"]
        )
        return text, count

    low, high = 0, target * 8
    _, count = candidate(low)
    if count > target:
        raise ValueError(
            f"prompt template requires {count} tokens, more than target {target}"
        )
    while True:
        _, count = candidate(high)
        if count >= target:
            break
        high *= 2
        if high > target * 128:
            raise ValueError("could not construct prompt of requested length")
    while low <= high:
        mid = (low + high) // 2
        text, count = candidate(mid)
        if count == target:
            return text
        if count < target:
            low = mid + 1
        else:
            high = mid - 1
    # Tokenizers can merge across a boundary; inspect nearby character lengths.
    for length in range(max(0, high - 64), low + 65):
        text, count = candidate(length)
        if count == target:
            return text
    raise ValueError(f"could not construct a prompt of exactly {target} tokens")


def print_diagnostics(before, after):
    budget = after.get("memory_plan", {}).get("budget", {})
    total = budget.get("configured_memory_limit_bytes")
    shared = (budget.get("expert_ple_pool") or {}).get("limit_bytes")
    if total is not None and shared is not None:
        print(
            f"内存预算: 总计 {total / 2**30:.2f} GiB，专家与 PLE 共用 {shared / 2**30:.2f} GiB"
        )
    old, new = before["metrics"], after["metrics"]
    if all(k in old and k in new for k in ("drafted_tokens", "accepted_draft_tokens")):
        drafted = new["drafted_tokens"] - old["drafted_tokens"]
        accepted = new["accepted_draft_tokens"] - old["accepted_draft_tokens"]
        if drafted:
            print(f"草稿接受: {accepted}/{drafted} ({accepted / drafted:.1%})")
    for key, label in (("streamed_experts", "专家"), ("streamed_table", "PLE")):
        old_decode = (before.get(key) or {}).get("decode") or {}
        new_decode = (after.get(key) or {}).get("decode") or {}
        if "read_wait_ms" not in old_decode or "read_wait_ms" not in new_decode:
            continue
        wait = (new_decode["read_wait_ms"] - old_decode["read_wait_ms"]) / 1000
        if key == "streamed_experts":
            count_key, value_key = "routed", "read"
        else:
            count_key, value_key = "unique_rows", "hit_rows"
        if all(k in old_decode and k in new_decode for k in (count_key, value_key)):
            count = new_decode[count_key] - old_decode[count_key]
            value = new_decode[value_key] - old_decode[value_key]
            rate = (
                (1 - value / count if key == "streamed_experts" else value / count)
                if count
                else 0
            )
            hit = f"，命中率 {rate:.1%}" if count else ""
        else:
            hit = ""
        print(f"Decode {label}读取等待: {wait:.2f}s{hit}（可能与其他工作重叠）")


def run_one(path, args, nonce, input_text=None):
    port = launcher_port(path)
    check_port(port)
    with tempfile.TemporaryFile(mode="w+") as log:
        process = subprocess.Popen(
            ["/bin/sh", str(path)],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            print(f"\n启动 {path.name}（端口 {port}）…", flush=True)
            before = wait_ready(process, port, args.startup_timeout)
            model = before["instance"]["model"]
            if input_text is None:
                print(f"校准输入至 {args.prompt_tokens} tokens…", flush=True)
                prompt = make_prompt(
                    port, args.prompt_tokens, nonce, args.request_timeout
                )
            else:
                print("使用输入文件完整原文…", flush=True)
                prompt = input_text
            started = time.monotonic()
            body = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "stream": False,
            }
            if args.decode_tokens is not None:
                body["max_completion_tokens"] = args.decode_tokens
            if not args.natural_stop:
                body["ignore_eos"] = True
            response = request(
                port,
                "/v1/chat/completions",
                body,
                timeout=None if args.natural_stop else args.request_timeout,
            )
            elapsed = time.monotonic() - started
            after = request(port, "/status")
            if after.get("instance", {}).get("pid") != process.pid:
                raise RuntimeError("server instance changed during measurement")
            if after["requests"]["submitted"] - before["requests"]["submitted"] != 1:
                raise RuntimeError(
                    "other requests reached this instance during measurement"
                )
            a, b = before["metrics"], after["metrics"]
            prefill_n = b["prefill_input_tokens"] - a["prefill_input_tokens"]
            decode_n = b["decode_output_tokens"] - a["decode_output_tokens"]
            prefill_ms = b["prefill_wall_ms"] - a["prefill_wall_ms"]
            decode_ms = b["decode_wall_ms"] - a["decode_wall_ms"]
            if min(prefill_n, decode_n, prefill_ms, decode_ms) <= 0:
                raise RuntimeError("missing prefill or decode measurements")
            usage = response["usage"]
            cache = response["metrics"]["cache"]["matched_tokens"]
            reasoning = usage["completion_tokens_details"]["reasoning_tokens"]
            output_tokens = usage["completion_tokens"]
            total_tokens = usage["total_tokens"]
            if (
                not 0 <= reasoning <= output_tokens
                or total_tokens != usage["prompt_tokens"] + output_tokens
            ):
                raise RuntimeError("invalid token usage counts in response")
            non_reasoning = output_tokens - reasoning
            if input_text is None and usage["prompt_tokens"] != args.prompt_tokens:
                raise RuntimeError(
                    f"generation counted {usage['prompt_tokens']} input tokens, expected {args.prompt_tokens}"
                )
            print(f"模型: {model}")
            print(
                f"Prefill: {prefill_n * 1000 / prefill_ms:.1f} token/s "
                f"({prefill_n} tokens / {prefill_ms / 1000:.2f}s; 缓存复用 {cache})"
            )
            print(
                f"Decode:  {decode_n * 1000 / decode_ms:.1f} token/s "
                f"({decode_n} tokens / {decode_ms / 1000:.2f}s)"
            )
            print(
                f"请求: 输入 {usage['prompt_tokens']}，输出 {output_tokens} "
                f"（推理 {reasoning}，非推理 {non_reasoning}），"
                f"总计 {total_tokens} tokens，结束原因 {response['choices'][0].get('finish_reason')}，"
                f"HTTP 总耗时 {elapsed:.2f}s",
                flush=True,
            )
            diagnostic_buffer = io.StringIO()
            with contextlib.redirect_stdout(diagnostic_buffer):
                print_diagnostics(before, after)
            diagnostics = diagnostic_buffer.getvalue()
            print(diagnostics, end="", flush=True)
            if (not args.natural_stop and output_tokens != args.decode_tokens) or cache:
                print(
                    "注意：输出长度不足或发生缓存复用，此结果不宜直接与完整冷请求比较。",
                    flush=True,
                )
            return {
                "launcher": path.name,
                "model": model,
                "prompt_tokens": usage["prompt_tokens"],
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "reasoning_tokens": reasoning,
                "non_reasoning_tokens": non_reasoning,
                "requested_output_tokens": args.decode_tokens,
                "cached_tokens": cache,
                "prefill_tokens": prefill_n,
                "prefill_seconds": prefill_ms / 1000,
                "prefill_tokens_per_second": prefill_n * 1000 / prefill_ms,
                "decode_tokens": decode_n,
                "decode_seconds": decode_ms / 1000,
                "decode_tokens_per_second": decode_n * 1000 / decode_ms,
                "http_seconds": elapsed,
                "finish_reason": response["choices"][0].get("finish_reason"),
                "diagnostics": diagnostics,
                "message": response["choices"][0]["message"],
            }
        except Exception:
            log.seek(0)
            lines = log.read().splitlines()
            if lines:
                print(
                    "启动器日志（末尾 20 行）:\n" + "\n".join(lines[-20:]),
                    file=sys.stderr,
                )
            raise
        finally:
            stop(process)


def main():
    parser = argparse.ArgumentParser(
        description="依次运行指定的 Splash 启动器，测量单请求 prefill/decode 速度。"
    )
    parser.add_argument(
        "launchers", nargs="+", help="启动器路径，如 ./swift15flashnextq2_0splash.sh"
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=16384,
        help="输入 token 数，包括聊天模板（默认 16384）",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        help="使用 UTF-8 文件完整原文作为输入；忽略 --prompt-tokens",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        help="将测速结果及模型输出保存到新的 UTF-8 文本文件",
    )
    parser.add_argument(
        "--decode-tokens",
        type=int,
        help="最大输出 token 数（固定长度模式默认 1024；自然结束模式默认不指定）",
    )
    parser.add_argument(
        "--natural-stop",
        action="store_true",
        help="允许 EOS 自然结束；可与 --decode-tokens 设置最大输出",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=600,
        help="每个服务启动超时秒数（默认 600）",
    )
    parser.add_argument(
        "--request-timeout", type=float, default=600, help="请求超时秒数（默认 600）"
    )
    args = parser.parse_args()
    if args.decode_tokens is None and not args.natural_stop:
        args.decode_tokens = 1024
    if (
        min(
            args.prompt_tokens,
            args.decode_tokens if args.decode_tokens is not None else 1,
            args.startup_timeout,
            args.request_timeout,
        )
        <= 0
    ):
        parser.error("数量及超时时间必须大于零")
    paths = [Path(p).expanduser().resolve() for p in args.launchers]
    for path in paths:
        if not path.is_file():
            parser.error(f"启动器不存在: {path}")
    input_text = None
    if args.input_file is not None:
        try:
            with args.input_file.open("r", encoding="utf-8-sig", newline="") as source:
                input_text = source.read()
        except (OSError, UnicodeError) as error:
            parser.error(f"无法读取输入文件: {error}")
        if not input_text.strip():
            parser.error("输入文件为空")
    nonce = uuid.uuid4().hex
    failures = 0
    try:
        report = (
            args.output_file.open("x", encoding="utf-8") if args.output_file else None
        )
    except OSError as error:
        parser.error(f"无法创建输出文件: {error}")
    with report if report is not None else contextlib.nullcontext() as output:
        if output:
            output.write(
                f"Splash 测速结果\n输入文件: {args.input_file or '合成输入'}\n"
                f"输出模式: {'自然结束' if args.natural_stop else '固定输出'}；最大输出: {args.decode_tokens if args.decode_tokens is not None else '未指定'} tokens\n"
            )
            output.flush()
        for path in paths:
            try:
                result = run_one(path, args, nonce, input_text)
                if output:
                    output.write("\n" + "=" * 60 + "\n")
                    output.write(
                        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
                    )
                    output.flush()
            except (Exception, KeyboardInterrupt) as error:
                error_message = f"{path.name}: 测试失败: {error or '用户中断'}"
                print(error_message, file=sys.stderr, flush=True)
                if output:
                    output.write("\n" + error_message + "\n")
                    output.flush()
                if isinstance(error, KeyboardInterrupt):
                    return 130
                failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
