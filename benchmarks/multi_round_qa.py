#!/usr/bin/env python3
"""Multi-round QA serving benchmark for evaluating decode-stage KV cache offload.

Each simulated user runs consecutive conversation rounds and feeds the model's
actual generated output back into the next round's prompt so subsequent rounds
can hit decode-offloaded KV cache blocks.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
import math
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import openai

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class BenchmarkConfig:
    model: str
    base_url: str
    api_key: str
    num_users: int
    num_rounds: int
    qps: float
    shared_system_prompt: int
    user_history_prompt: int
    answer_len: int
    duration_s: float | None
    log_interval_s: float
    output: Path
    init_user_id: int
    request_with_user_id: bool
    enforce_strict_concurrent_users: bool
    use_chat_completions: bool
    ignore_eos: bool
    warmup: bool


@dataclass
class RoundRecord:
    user_id: int
    round_idx: int
    launch_time: float
    finish_time: float
    ttft_s: float
    e2e_s: float
    itl_s: float
    prompt_tokens: int
    generation_tokens: int


@dataclass
class UserSession:
    user_id: int
    system_prompt: str
    history_prompt: str
    num_rounds: int
    messages: list[dict[str, str]] = field(default_factory=list)
    completed_rounds: int = 0
    in_flight: bool = False
    last_finish_time: float = 0.0

    def __post_init__(self) -> None:
        self.messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.history_prompt},
        ]

    @property
    def finished(self) -> bool:
        return self.completed_rounds >= self.num_rounds

    def next_messages(self) -> list[dict[str, str]]:
        if self.completed_rounds > 0 and self.messages[-1]["role"] != "user":
            followup = (
                f"Round {self.completed_rounds + 1} follow-up for user "
                f"{self.user_id}: continue the technical analysis in detail."
            )
            self.messages.append({"role": "user", "content": followup})
        return list(self.messages)

    def record_response(self, text: str, finish_time: float) -> None:
        self.messages.append({"role": "assistant", "content": text})
        self.completed_rounds += 1
        self.in_flight = False
        self.last_finish_time = finish_time


def _make_filler_text(prefix: str, approx_tokens: int) -> str:
    if approx_tokens <= 0:
        return ""
    unit = "cache block prefix token decode offload benchmark "
    # Rough 1 word ~= 1 token estimate sufficient for configurable prompt lengths.
    words_needed = max(1, approx_tokens - len(prefix.split()))
    repeats = math.ceil(words_needed / len(unit.split()))
    body = " ".join((unit * repeats).split()[:words_needed])
    return f"{prefix} {body}".strip()


def format_completions_prompt(messages: list[dict[str, str]]) -> str:
    """Render messages with a trailing space after 'ASSISTANT:' for stable prefix tokenization."""
    lines = [f"{msg['role'].upper()}: {msg['content']}" for msg in messages]
    return "\n".join(lines) + "\nASSISTANT: "


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_vals[low]
    return sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * (rank - low)


async def send_round_request(
    client: openai.AsyncOpenAI,
    cfg: BenchmarkConfig,
    user_id: int,
    round_idx: int,
    messages: list[dict[str, str]],
) -> tuple[str, RoundRecord]:
    extra_headers = {"x-user-id": str(user_id)} if cfg.request_with_user_id else None
    extra_body: dict[str, Any] = {"ignore_eos": True} if cfg.ignore_eos else {}

    launch_time = time.time()
    first_token_time: float | None = None
    chunks: list[str] = []
    prompt_tokens = 0
    generation_tokens = 0

    if cfg.use_chat_completions:
        stream = await client.chat.completions.create(
            model=cfg.model,
            messages=messages,
            stream=True,
            max_tokens=cfg.answer_len,
            temperature=0.0,
            stream_options={"include_usage": True},
            extra_headers=extra_headers,
            extra_body=extra_body or None,
        )
        async for event in stream:
            if event.choices:
                delta = event.choices[0].delta
                piece = getattr(delta, "content", None) or ""
                if piece:
                    if first_token_time is None:
                        first_token_time = time.time()
                    chunks.append(piece)
            if event.usage is not None:
                prompt_tokens = event.usage.prompt_tokens or 0
                generation_tokens = event.usage.completion_tokens or 0
    else:
        prompt = format_completions_prompt(messages)
        stream = await client.completions.create(
            model=cfg.model,
            prompt=prompt,
            stream=True,
            max_tokens=cfg.answer_len,
            temperature=0.0,
            stream_options={"include_usage": True},
            extra_headers=extra_headers,
            extra_body=extra_body or None,
        )
        async for event in stream:
            if event.choices:
                piece = event.choices[0].text or ""
                if piece:
                    if first_token_time is None:
                        first_token_time = time.time()
                    chunks.append(piece)
            if event.usage is not None:
                prompt_tokens = event.usage.prompt_tokens or 0
                generation_tokens = event.usage.completion_tokens or 0

    finish_time = time.time()
    ttft_s = (
        (first_token_time - launch_time)
        if first_token_time is not None
        else (finish_time - launch_time)
    )
    e2e_s = finish_time - launch_time
    decode_s = max(0.0, e2e_s - ttft_s)
    itl_s = decode_s / max(1, generation_tokens - 1) if generation_tokens > 1 else 0.0
    text = "".join(chunks)

    return text, RoundRecord(
        user_id=user_id,
        round_idx=round_idx,
        launch_time=launch_time,
        finish_time=finish_time,
        ttft_s=ttft_s,
        e2e_s=e2e_s,
        itl_s=itl_s,
        prompt_tokens=prompt_tokens,
        generation_tokens=generation_tokens,
    )


def log_summary(
    records: list[RoundRecord],
    window_start: float,
    window_end: float,
    in_flight: int,
    label: str,
) -> None:
    window = [r for r in records if window_start <= r.finish_time <= window_end]
    if not window:
        logger.info("[%s] No completed requests (in_flight=%d)", label, in_flight)
        return

    elapsed = max(1e-6, window_end - window_start)
    ttfts = sorted(r.ttft_s for r in window)
    itls = sorted(r.itl_s for r in window if r.generation_tokens > 1)
    e2es = sorted(r.e2e_s for r in window)
    total_prompt = sum(r.prompt_tokens for r in window)
    total_gen = sum(r.generation_tokens for r in window)

    logger.info(
        "[%s] completed=%d in_flight=%d qps=%.2f out_tok/s=%.1f "
        "prompt_tok=%d gen_tok=%d | "
        "TTFT mean=%.3fs p50=%.3fs p90=%.3fs | "
        "ITL mean=%.2fms p50=%.2fms | E2E mean=%.3fs",
        label,
        len(window),
        in_flight,
        len(window) / elapsed,
        total_gen / elapsed,
        total_prompt,
        total_gen,
        statistics.mean(ttfts),
        _percentile(ttfts, 50),
        _percentile(ttfts, 90),
        (statistics.mean(itls) * 1000.0) if itls else 0.0,
        (_percentile(itls, 50) * 1000.0) if itls else 0.0,
        statistics.mean(e2es),
    )

    by_round: dict[int, list[RoundRecord]] = {}
    for rec in window:
        by_round.setdefault(rec.round_idx, []).append(rec)
    if len(by_round) > 1:
        for r_idx in sorted(by_round):
            r_recs = by_round[r_idx]
            r_ttfts = sorted(r.ttft_s for r in r_recs)
            r_itls = sorted(r.itl_s for r in r_recs if r.generation_tokens > 1)
            logger.info(
                "  Round %d: n=%d avg_prompt=%.0f avg_gen=%.0f "
                "TTFT mean=%.3fs p50=%.3fs | ITL mean=%.2fms",
                r_idx + 1,
                len(r_recs),
                statistics.mean(r.prompt_tokens for r in r_recs),
                statistics.mean(r.generation_tokens for r in r_recs),
                statistics.mean(r_ttfts),
                _percentile(r_ttfts, 50),
                (statistics.mean(r_itls) * 1000.0) if r_itls else 0.0,
            )


def write_csv(path: Path, records: list[RoundRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "user_id",
        "round_idx",
        "launch_time",
        "finish_time",
        "ttft_s",
        "e2e_s",
        "itl_s",
        "prompt_tokens",
        "generation_tokens",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(rec.__dict__)


async def run_benchmark(cfg: BenchmarkConfig) -> list[RoundRecord]:
    client = openai.AsyncOpenAI(api_key=cfg.api_key, base_url=cfg.base_url)
    shared_system = _make_filler_text(
        "Shared system instructions for multi-round evaluation:",
        cfg.shared_system_prompt,
    )

    if cfg.warmup:
        logger.info("Sending warmup request to %s...", cfg.base_url)
        await send_round_request(
            client,
            cfg,
            user_id=-1,
            round_idx=0,
            messages=[{"role": "user", "content": "Warmup ping."}],
        )

    next_user_id = cfg.init_user_id

    def spawn_session() -> UserSession:
        nonlocal next_user_id
        uid = next_user_id
        next_user_id += 1
        history = _make_filler_text(
            f"User {uid} unique document context:",
            cfg.user_history_prompt,
        )
        return UserSession(
            user_id=uid,
            system_prompt=shared_system,
            history_prompt=history,
            num_rounds=cfg.num_rounds,
        )

    sessions: list[UserSession] = []
    records: list[RoundRecord] = []
    pending_tasks: set[asyncio.Task[None]] = set()
    min_gap_s = cfg.num_users / max(cfg.qps, 1e-6)
    ramp_interval_s = 1.0 / max(cfg.qps, 1e-6)

    start_time = time.time()
    last_log_time = start_time
    last_spawn_time = 0.0

    async def run_one_round(session: UserSession) -> None:
        round_idx = session.completed_rounds
        messages = session.next_messages()
        try:
            text, rec = await send_round_request(
                client, cfg, session.user_id, round_idx, messages
            )
        except Exception:
            session.in_flight = False
            logger.exception(
                "Request failed for user=%d round=%d", session.user_id, round_idx + 1
            )
            return
        session.record_response(text, rec.finish_time)
        records.append(rec)

    try:
        while True:
            now = time.time()
            if cfg.duration_s is not None and (now - start_time) >= cfg.duration_s:
                break

            # Retire completed sessions; replace them only during timed runs.
            sessions = [s for s in sessions if not s.finished]
            can_spawn = cfg.duration_s is not None or (
                next_user_id < cfg.init_user_id + cfg.num_users
            )

            if can_spawn and cfg.enforce_strict_concurrent_users:
                while len(sessions) < cfg.num_users and (
                    cfg.duration_s is not None
                    or next_user_id < cfg.init_user_id + cfg.num_users
                ):
                    sessions.append(spawn_session())
            elif (
                can_spawn
                and len(sessions) < cfg.num_users
                and (now - last_spawn_time >= ramp_interval_s)
            ):
                sessions.append(spawn_session())
                last_spawn_time = now

            for session in sessions:
                if session.in_flight or session.finished:
                    continue
                if (
                    not cfg.enforce_strict_concurrent_users
                    and session.completed_rounds > 0
                    and (now - session.last_finish_time) < min_gap_s
                ):
                    continue
                session.in_flight = True
                task = asyncio.create_task(run_one_round(session))
                pending_tasks.add(task)
                task.add_done_callback(pending_tasks.discard)

            if now - last_log_time >= cfg.log_interval_s:
                log_summary(
                    records,
                    last_log_time,
                    now,
                    len(pending_tasks),
                    label="INTERVAL",
                )
                last_log_time = now

            if (
                cfg.duration_s is None
                and not pending_tasks
                and not sessions
                and next_user_id >= cfg.init_user_id + cfg.num_users
            ):
                break

            await asyncio.sleep(0.05)
    finally:
        if pending_tasks:
            logger.info(
                "Waiting for %d in-flight request(s) to finish...", len(pending_tasks)
            )
            await asyncio.gather(*list(pending_tasks), return_exceptions=True)
        await client.close()

    end_time = time.time()
    log_summary(records, start_time, end_time, in_flight=0, label="FINAL")
    write_csv(cfg.output, records)
    logger.info("Saved %d round records to %s", len(records), cfg.output)
    return records


def parse_args() -> BenchmarkConfig:
    parser = argparse.ArgumentParser(
        description="Multi-round QA benchmark for decode-stage KV cache offload."
    )
    parser.add_argument("--model", type=str, required=True, help="Served model name.")
    parser.add_argument(
        "--base-url",
        type=str,
        required=True,
        help="OpenAI-compatible server base URL (e.g. http://127.0.0.1:8000/v1).",
    )
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--num-users", type=int, default=16)
    parser.add_argument("--num-rounds", type=int, default=5)
    parser.add_argument("--qps", type=float, default=2.0)
    parser.add_argument("--shared-system-prompt", type=int, default=512)
    parser.add_argument("--user-history-prompt", type=int, default=1536)
    parser.add_argument("--answer-len", type=int, default=1000)
    parser.add_argument(
        "--time",
        type=float,
        default=None,
        help="Stop launching new rounds after this many seconds.",
    )
    parser.add_argument("--log-interval", type=float, default=30.0)
    parser.add_argument("--output", type=Path, default=Path("summary.csv"))
    parser.add_argument("--init-user-id", type=int, default=0)
    parser.add_argument("--request-with-user-id", action="store_true")
    parser.add_argument("--enforce-strict-concurrent-users", action="store_true")
    parser.add_argument("--use-chat-completions", action="store_true")
    parser.add_argument(
        "--no-ignore-eos",
        action="store_true",
        help="Allow generation to stop at EOS instead of forcing --answer-len tokens.",
    )
    parser.add_argument("--warmup", action="store_true")

    ns = parser.parse_args()
    return BenchmarkConfig(
        model=ns.model,
        base_url=ns.base_url,
        api_key=ns.api_key,
        num_users=ns.num_users,
        num_rounds=ns.num_rounds,
        qps=ns.qps,
        shared_system_prompt=ns.shared_system_prompt,
        user_history_prompt=ns.user_history_prompt,
        answer_len=ns.answer_len,
        duration_s=ns.time,
        log_interval_s=ns.log_interval,
        output=ns.output,
        init_user_id=ns.init_user_id,
        request_with_user_id=ns.request_with_user_id,
        enforce_strict_concurrent_users=ns.enforce_strict_concurrent_users,
        use_chat_completions=ns.use_chat_completions,
        ignore_eos=not ns.no_ignore_eos,
        warmup=ns.warmup,
    )


def main() -> None:
    cfg = parse_args()
    asyncio.run(run_benchmark(cfg))


if __name__ == "__main__":
    main()
