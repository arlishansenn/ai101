import json
import re
import time
import urllib.request
from pathlib import Path

BUNDLE_PATH = Path("/Users/admin/project/ai101/artifacts/unit4_eval_bundle.json")
REPORT_PATH = Path("/Users/admin/project/ai101/artifacts/unit4_eval_report.json")
JUDGE_BASE_URL = "http://127.0.0.1:8080/v1"

SYSTEM_RUBRIC = (
    "You are an impartial, rigorous AI evaluation judge conducting a blind pairwise comparison. "
    "Evaluate Response A and Response B to the User Prompt strictly on:\n"
    "1. Instruction Following & Directness: Obeys every constraint (e.g., bullet counts, no fluff) immediately.\n"
    "2. Factual Accuracy & Helpfulness: Correct, concrete, actionable substance.\n"
    "3. Anti-Verbosity Rule: Do NOT reward longer answers. Penalize unnecessary filler, preambles, and repetition.\n"
    "4. Anti-Position-Bias Rule: Judge solely on content quality regardless of A/B order.\n\n"
    "Write one brief sentence comparing A and B, then end your reply with EXACTLY one verdict tag: "
    "[[A]] if Response A is clearly better, [[B]] if Response B is clearly better, or [[TIE]] if they are equally good."
)

NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(method: str, url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with NO_PROXY_OPENER.open(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_verdict(raw_text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    matches = re.findall(r"\[\[(A|B|TIE)\]\]", cleaned.upper())
    if matches:
        return matches[-1]
    fallback = re.findall(r"\b(RESPONSE A|RESPONSE B|TIE)\b", cleaned.upper())
    if fallback:
        last = fallback[-1]
        return "A" if last == "RESPONSE A" else ("B" if last == "RESPONSE B" else "TIE")
    return "TIE"


def judge_once(model_id: str, prompt: str, resp_a: str, resp_b: str) -> tuple[str, str, dict]:
    user_msg = (
        f"[User Prompt]\n{prompt}\n\n"
        f"[Response A]\n{resp_a}\n\n"
        f"[Response B]\n{resp_b}\n\n"
        "Compare Response A and Response B in one short sentence and output [[A]], [[B]], or [[TIE]]."
    )
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": SYSTEM_RUBRIC},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": 220,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    res = http_json("POST", f"{JUDGE_BASE_URL}/chat/completions", payload)
    content = res["choices"][0]["message"].get("content") or ""
    verdict = parse_verdict(content)
    timings = res.get("timings", {})
    return verdict, content.strip(), timings


def main() -> None:
    assert BUNDLE_PATH.exists(), f"Missing {BUNDLE_PATH}"
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))

    models_info = http_json("GET", f"{JUDGE_BASE_URL}/models")
    judge_model_id = models_info["data"][0]["id"]
    print(f"[Unit 4 · Step 2.1] 本地隧道连通 GCP 独立跨家族裁判 -> {judge_model_id}", flush=True)

    candidates = bundle["candidates"]
    dpo_wins = 0
    sft_wins = 0
    position_bias_ties = 0
    neutral_ties = 0
    gen_speeds: list[float] = []
    cache_hits: list[int] = []
    judged_items = []

    t0 = time.time()
    for item in candidates:
        idx = item["index"]
        if item["sft_reply"] == item["dpo_reply"]:
            outcome = "IDENTICAL_TIE"
            neutral_ties += 1
            r1_v, r2_v = "TIE", "TIE"
            r1_txt, r2_txt = "Identical outputs.", "Identical outputs."
        else:
            r1_v, r1_txt, t1 = judge_once(judge_model_id, item["prompt"], item["sft_reply"], item["dpo_reply"])
            r2_v, r2_txt, t2 = judge_once(judge_model_id, item["prompt"], item["dpo_reply"], item["sft_reply"])

            for tm in (t1, t2):
                if tm.get("predicted_per_second"):
                    gen_speeds.append(float(tm["predicted_per_second"]))
                if "cache_n" in tm:
                    cache_hits.append(int(tm["cache_n"]))

            if r1_v == "B" and r2_v == "A":
                outcome = "DPO_WIN"
                dpo_wins += 1
            elif r1_v == "A" and r2_v == "B":
                outcome = "SFT_WIN"
                sft_wins += 1
            elif (r1_v == "A" and r2_v == "A") or (r1_v == "B" and r2_v == "B"):
                outcome = "POSITION_BIAS_TIE"
                position_bias_ties += 1
            else:
                outcome = "NEUTRAL_TIE"
                neutral_ties += 1

        print(
            f"  [题 {idx:02d}/16] R1(SFT,DPO)={r1_v:<3} | R2(DPO,SFT)={r2_v:<3} -> {outcome:<17} "
            f"(words SFT={item['sft_words']} vs DPO={item['dpo_words']})",
            flush=True,
        )
        judged_items.append(
            {
                **item,
                "round1_sft_first": r1_v,
                "round1_rationale": r1_txt,
                "round2_dpo_first": r2_v,
                "round2_rationale": r2_txt,
                "final_outcome": outcome,
            }
        )

    judge_elapsed = time.time() - t0
    total_ties = position_bias_ties + neutral_ties
    n = len(candidates)
    decisive = dpo_wins + sft_wins
    dpo_decisive_win_rate = (dpo_wins / decisive) if decisive > 0 else 0.5
    dpo_score_rate = (dpo_wins + 0.5 * total_ties) / n

    avg_sft_words = sum(x["sft_words"] for x in candidates) / n
    avg_dpo_words = sum(x["dpo_words"] for x in candidates) / n
    avg_tok_s = sum(gen_speeds) / len(gen_speeds) if gen_speeds else 0.0
    max_cache_n = max(cache_hits) if cache_hits else 0

    arc = bundle["arc_challenge"]
    track1_pass = dpo_wins > sft_wins
    track2_pass = arc["delta_pp"] >= -2.0
    release_gate = "PASS" if (track1_pass and track2_pass) else "BLOCK"

    report = {
        "judge_model": judge_model_id,
        "colab_gpu": bundle["gpu"],
        "colab_precision": bundle["precision"],
        "evaluated_base": bundle["base_model"],
        "evaluated_adapter": bundle["dpo_adapter"],
        "track1_pairwise_judge": {
            "num_prompts": n,
            "total_judge_calls": 2 * sum(1 for x in candidates if x["sft_reply"] != x["dpo_reply"]),
            "dpo_wins": dpo_wins,
            "sft_wins": sft_wins,
            "position_bias_ties_caught": position_bias_ties,
            "neutral_ties": neutral_ties,
            "dpo_decisive_win_rate": round(dpo_decisive_win_rate, 4),
            "dpo_tie_adjusted_win_rate": round(dpo_score_rate, 4),
            "avg_sft_words": round(avg_sft_words, 1),
            "avg_dpo_words": round(avg_dpo_words, 1),
            "avg_judge_tokens_per_sec": round(avg_tok_s, 1),
            "max_prefix_cache_tokens": max_cache_n,
            "elapsed_sec": round(judge_elapsed, 2),
        },
        "track2_arc_challenge_loglikelihood": arc,
        "dual_track_release_gate": {
            "track1_preference_gain": track1_pass,
            "track2_no_catastrophic_forgetting": track2_pass,
            "verdict": release_gate,
        },
        "items": judged_items,
    }

    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\n================ Unit 4 双轨上线门禁正式成绩单 ================\n"
        f"[轨道 1 · Qwen4-35B-A3B 正反双轮盲评 ({n} 题 / {report['track1_pairwise_judge']['total_judge_calls']} 次执裁, {judge_elapsed:.1f}s)]\n"
        f"  DPO 净胜: {dpo_wins} | SFT 净胜: {sft_wins} | 平局: {total_ties} (其中当场拦截位置偏置: {position_bias_ties} 次)\n"
        f"  决胜局胜率: {dpo_decisive_win_rate:.1%} | 含平局综合胜率: {dpo_score_rate:.1%}\n"
        f"  平均词数  : SFT {avg_sft_words:.1f} words vs DPO {avg_dpo_words:.1f} words\n"
        f"  裁判吞吐  : {avg_tok_s:.1f} tokens/s (Prefix KV Cache 复用 {max_cache_n} tokens)\n"
        f"[轨道 2 · ARC-Challenge 100 题单次前向 Log-Likelihood 防退化]\n"
        f"  SFT 准确率: {arc['sft_accuracy']:.1%} ({arc['sft_correct']}/{arc['num_questions']}) -> "
        f"DPO 准确率: {arc['dpo_accuracy']:.1%} ({arc['dpo_correct']}/{arc['num_questions']}) | "
        f"Delta: {arc['delta_pp']:+.2f} pp (门禁红线 >= -2.00 pp)\n"
        f"[最终裁决] Dual-Track Release Gate = {release_gate}\n"
        f"===============================================================",
        flush=True,
    )


if __name__ == "__main__":
    main()
