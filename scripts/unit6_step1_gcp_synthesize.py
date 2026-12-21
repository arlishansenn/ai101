import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

TEACHER_BASE_URL = "http://127.0.0.1:8080/v1"
GOLDEN_PATH = Path("/Users/admin/project/ai101/artifacts/unit6_golden_distill.jsonl")
STATS_PATH = Path("/Users/admin/project/ai101/artifacts/unit6_synth_stats.json")

TARGET_SEED_QUESTIONS = 120
MAX_REJECTION_ATTEMPTS = 2
MIN_THINK_WORDS = 8
MAX_THINK_WORDS = 105
MAX_GEN_TOKENS = 240

# Use neutral XML tags (<reasoning>/<final>) for the teacher to avoid colliding with
# Qwen4's native <think> special token & llama-server's Jinja reasoning parser, then
# canonicalize verified trajectories into SmolLM3-3B's <think>/<answer> student schema.
TEACHER_SYSTEM_PROMPT = (
    "You are a concise, precise math teacher generating short arithmetic solutions.\n"
    "Output ONLY the following two XML blocks with no extra text before or after:\n"
    "<reasoning>\n"
    "2 to 4 short lines of explicit arithmetic (strictly under 80 words).\n"
    "</reasoning>\n"
    "<final>NUMBER_ONLY</final>\n\n"
    "Example:\n"
    "Question: Natalia sold clips to 48 friends in April, and half as many in May. How many clips altogether?\n"
    "Output:\n"
    "<reasoning>\n"
    "April clips = 48.\n"
    "May clips = 48 / 2 = 24.\n"
    "Total clips = 48 + 24 = 72.\n"
    "</reasoning>\n"
    "<final>72</final>\n\n"
    "Rules:\n"
    "- Inside <final>...</final>, put ONLY the final number (no $, no units, no commas, no words).\n"
    "- Never output <think> or markdown code fences."
)

STUDENT_SYSTEM_PROMPT = (
    "/system_override You are a concise math solver. "
    "First write brief step-by-step arithmetic inside <think>...</think> (at most 4 short lines, under 80 words). "
    "Then write ONLY the final number inside <answer>...</answer> with no units or extra text."
)

TEACHER_STRICT_RE = re.compile(
    r"^\s*<reasoning>\s*(.+?)\s*</reasoning>\s*<final>\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)\s*</final>\s*$",
    re.DOTALL,
)
GOLD_RE = re.compile(r"####\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)")

# Bypass local HTTP proxy for SSH-tunneled localhost calls
NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def local_http_json(method: str, url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with NO_PROXY_OPENER.open(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_gsm8k_train_seeds(limit: int) -> list[dict]:
    seeds: list[dict] = []
    seen_q: set[str] = set()
    offset = 0
    page_size = 100

    while len(seeds) < limit and offset < 1200:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=openai%2Fgsm8k&config=main&split=train&offset={offset}&length={page_size}"
        )
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows = data.get("rows", [])
        if not rows:
            break

        for item in rows:
            row = item["row"]
            q = str(row["question"]).strip()
            m = GOLD_RE.search(str(row["answer"]))
            if not m:
                continue
            gold = m.group(1).replace(",", "").strip()
            if not (40 <= len(q) <= 280):
                continue
            q_key = re.sub(r"\s+", " ", q.lower())
            if q_key in seen_q:
                continue
            seen_q.add(q_key)
            seeds.append({"question": q, "gold_answer": gold})
            if len(seeds) >= limit:
                break
        offset += page_size

    return seeds


def verify_teacher_candidate(raw_text: str, finish_reason: str, gold_str: str) -> tuple[bool, str, str | None, int]:
    if finish_reason == "length":
        return False, "truncated", None, 0

    text = raw_text.strip()
    if (
        text.count("<reasoning>") != 1
        or text.count("</reasoning>") != 1
        or text.count("<final>") != 1
        or text.count("</final>") != 1
    ):
        return False, "tag_count_violation", None, 0

    m = TEACHER_STRICT_RE.match(text)
    if not m:
        return False, "format_mismatch", None, 0

    reasoning_body = m.group(1).strip()
    ans_raw = m.group(2).replace(",", "").strip()
    think_words = len(reasoning_body.split())

    if think_words < MIN_THINK_WORDS:
        return False, "think_too_short", None, think_words
    if think_words > MAX_THINK_WORDS:
        return False, "think_too_long_capacity_mismatch", None, think_words

    try:
        pred_val = float(ans_raw)
        gold_val = float(gold_str.replace(",", ""))
    except ValueError:
        return False, "number_parse_error", None, think_words

    if abs(pred_val - gold_val) > 1e-4:
        return False, "wrong_math_answer", None, think_words

    # Canonicalize verified teacher output into the student's <think>/<answer> format
    canonical_reply = f"<think>\n{reasoning_body}\n</think>\n<answer>{ans_raw}</answer>"
    return True, "accepted", canonical_reply, think_words


def generate_teacher_once(model_id: str, question: str, temperature: float) -> tuple[str, str, dict]:
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}\nOutput:"},
        ],
        "temperature": temperature,
        "max_tokens": MAX_GEN_TOKENS,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    res = local_http_json("POST", f"{TEACHER_BASE_URL}/chat/completions", payload)
    choice = res["choices"][0]
    finish_reason = str(choice.get("finish_reason") or "")
    msg = choice.get("message") or {}
    content = (msg.get("content") or "").strip()
    return content, finish_reason, res.get("timings") or {}


def main() -> None:
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)

    models_info = local_http_json("GET", f"{TEACHER_BASE_URL}/models")
    teacher_model_id = models_info["data"][0]["id"]
    print(f"[Unit 6 · Phase 1.1] 本地隧道连通 GCP 35B 教师模型 -> {teacher_model_id}", flush=True)

    seeds = fetch_gsm8k_train_seeds(TARGET_SEED_QUESTIONS)
    print(
        f"[Unit 6 · Phase 1.2] 拉取 {len(seeds)} 道 GSM8K 种子题干 (中性标签 <reasoning>/<final> 规避 Qwen4 特殊词冲突，经 Verifier 拒绝采样后规范化为学生 <think>/<answer> 格式)...",
        flush=True,
    )

    accepted_records: list[dict] = []
    seen_reply_hashes: set[str] = set()
    rejection_reasons: dict[str, int] = {}
    first_try_accepts = 0
    retry_accepts = 0
    total_calls = 0
    gen_speeds: list[float] = []
    cache_hits: list[int] = []
    think_word_counts: list[int] = []

    t0 = time.time()
    temps = [0.2, 0.7]

    for idx, seed in enumerate(seeds, 1):
        q = seed["question"]
        gold = seed["gold_answer"]
        accepted = False
        last_reason = "unknown"

        for attempt in range(MAX_REJECTION_ATTEMPTS):
            total_calls += 1
            raw_text, finish_reason, timings = generate_teacher_once(
                teacher_model_id, q, temperature=temps[min(attempt, len(temps) - 1)]
            )
            if timings.get("predicted_per_second"):
                gen_speeds.append(float(timings["predicted_per_second"]))
            if "cache_n" in timings:
                cache_hits.append(int(timings["cache_n"]))

            ok, reason, canonical, think_words = verify_teacher_candidate(raw_text, finish_reason, gold)
            if idx <= 2 and attempt == 0:
                print(
                    f"  [首样诊断 #{idx} | Gold={gold} | finish={finish_reason} | status={reason}]\n"
                    f"  RAW: {raw_text[:280]!r}",
                    flush=True,
                )

            if not ok or canonical is None:
                last_reason = reason
                rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
                continue

            reply_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
            if reply_hash in seen_reply_hashes:
                last_reason = "duplicate_trajectory"
                rejection_reasons["duplicate_trajectory"] = rejection_reasons.get("duplicate_trajectory", 0) + 1
                continue

            seen_reply_hashes.add(reply_hash)
            think_word_counts.append(think_words)
            accepted_records.append(
                {
                    "id": f"unit6_synth_{len(accepted_records) + 1:03d}",
                    "source": "qwen4_35b_rejection_sampled",
                    "question": q,
                    "gold_answer": gold,
                    "attempt": attempt + 1,
                    "think_words": think_words,
                    "prompt": [
                        {"role": "system", "content": STUDENT_SYSTEM_PROMPT},
                        {"role": "user", "content": q},
                    ],
                    "completion": [
                        {"role": "assistant", "content": canonical},
                    ],
                }
            )
            if attempt == 0:
                first_try_accepts += 1
            else:
                retry_accepts += 1
            accepted = True
            break

        if idx == 6 and len(accepted_records) == 0:
            raise RuntimeError(
                f"Fail-fast: 0/6 accepted in warmup probes. Rejection reasons: {rejection_reasons}"
            )

        if idx % 15 == 0 or idx == len(seeds):
            elapsed = time.time() - t0
            avg_tps = sum(gen_speeds) / len(gen_speeds) if gen_speeds else 0.0
            print(
                f"  [进度 {idx:>3}/{len(seeds)}] 验真通过={len(accepted_records)} "
                f"(一发命中={first_try_accepts}, 二次补采={retry_accepts}) | "
                f"已调用={total_calls} 次 | 均速={avg_tps:.1f} tok/s | 耗时={elapsed:.1f}s | "
                f"最近状态={'OK' if accepted else last_reason}",
                flush=True,
            )

    with GOLDEN_PATH.open("w", encoding="utf-8") as f:
        for rec in accepted_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    elapsed_total = time.time() - t0
    stats = {
        "teacher_model": teacher_model_id,
        "seed_questions": len(seeds),
        "max_attempts_per_question": MAX_REJECTION_ATTEMPTS,
        "total_teacher_calls": total_calls,
        "accepted_golden_samples": len(accepted_records),
        "acceptance_rate": round(len(accepted_records) / max(len(seeds), 1), 4),
        "first_try_accepts": first_try_accepts,
        "retry_accepts": retry_accepts,
        "failed_after_retries": len(seeds) - len(accepted_records),
        "rejection_reasons": rejection_reasons,
        "avg_think_words": round(sum(think_word_counts) / max(len(think_word_counts), 1), 1),
        "max_think_words_observed": max(think_word_counts) if think_word_counts else 0,
        "avg_teacher_tokens_per_sec": round(sum(gen_speeds) / max(len(gen_speeds), 1), 1),
        "max_prefix_cache_tokens": max(cache_hits) if cache_hits else 0,
        "elapsed_sec": round(elapsed_total, 2),
        "sample_preview": accepted_records[:2],
    }
    STATS_PATH.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ Unit 6 Phase 1 教师合成与拒绝采样汇总 ================", flush=True)
    print(f"教师模型      : {stats['teacher_model']}", flush=True)
    print(
        f"验真产出      : {stats['accepted_golden_samples']}/{stats['seed_questions']} "
        f"({stats['acceptance_rate']:.1%}) | 一发={first_try_accepts} | 二次补采={retry_accepts} | 淘汰={stats['failed_after_retries']}",
        flush=True,
    )
    print(f"漏斗拒收统计  : {json.dumps(rejection_reasons, ensure_ascii=False)}", flush=True)
    print(
        f"容量匹配均长  : {stats['avg_think_words']} words (上限 {MAX_THINK_WORDS}, 实测峰值 {stats['max_think_words_observed']})",
        flush=True,
    )
    print(
        f"推理吞吐      : {stats['avg_teacher_tokens_per_sec']} tok/s | Prefix KV Cache={stats['max_prefix_cache_tokens']} tok | 耗时={elapsed_total:.1f}s",
        flush=True,
    )
    print(f"Golden 落盘   : {GOLDEN_PATH} ({GOLDEN_PATH.stat().st_size} bytes)", flush=True)
    print("=========================================================================", flush=True)
    assert len(accepted_records) >= 60, f"Too few golden samples accepted ({len(accepted_records)}), aborting."


if __name__ == "__main__":
    main()
