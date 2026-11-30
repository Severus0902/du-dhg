"""Prepare strictly zero-leakage small-batch pilot slices for:
  1. PAL-Bench (6 distinct users from local /Users/weixirun/Downloads/input.json)
  2. PersonaMem-v2 32K (6 stratified real cases from bowen-upenn/PersonaMem-v2)

Strict Zero-Leakage Isolation:
  - `*_visible.json`: ONLY legal visible history + query (ZERO gold, ZERO MCQ options,
    ZERO current-session dialogue, ZERO action labels or hidden personas).
  - `*_options.json`: Fixed 4-option MCQ choices for Reader subagents ONLY.
  - `*_gold.json`: Official labels stored separately for blind grading ONLY.
"""
from __future__ import annotations

import ast
import csv
import io
import json
import random
import re
import urllib.request
from pathlib import Path
from typing import Any

OUT_DIR = Path("/Users/weixirun/Downloads/memory/du-dhg/pilot_data")
PAL_INPUT = Path("/Users/weixirun/Downloads/input.json")
HF_REV = "ed956dea41521fc4499acbc63f966e0fd3c053ba"
HF_BASE = f"https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/resolve/{HF_REV}"

# 6 stratified PersonaMem-v2 cases from frozen Phase 0 manifest (2 others, 2 ask_to_forget, 2 self non-forget)
TARGET_PERSONA_ROWS = [1538, 2450, 1094, 627, 2368, 3153]
TARGET_PAL_USERS = ["0000", "0001", "0002", "0003", "0004", "0005"]


def _turn_sort_key(k: str) -> int:
    m = re.search(r"(\d+)", k)
    return int(m.group(1)) if m else 0


def prepare_pal_pilot() -> None:
    raw = json.loads(PAL_INPUT.read_text(encoding="utf-8"))
    visible_cases: list[dict[str, Any]] = []
    gold_cases: dict[str, Any] = {}

    for uid in TARGET_PAL_USERS:
        u_obj = raw[uid]
        q_sess = u_obj["query"][0]
        cutoff = q_sess["dialogue_timestamp"]
        t_key, t_obj = next(iter(q_sess["topics"].items()))
        case_id = f"pal/{uid}/{q_sess['sample_id']}/{t_key}"

        units: list[dict[str, Any]] = []
        unit_idx = 0
        # 1. All prior finished history sessions (chronological)
        hist_sessions = sorted(u_obj.get("history", []), key=lambda s: s.get("dialogue_timestamp", ""))
        for hs in hist_sessions:
            ts = hs.get("dialogue_timestamp", "")
            if ts >= cutoff:
                continue
            sid_prefix = hs.get("sample_id", f"{uid}_h")
            # Compact session logs into chronological log units (strictly < cutoff)
            logs = [lg for lg in (hs.get("logs") or []) if lg.get("timestamp", "") < cutoff]
            if logs:
                log_lines = [f"[{lg.get('timestamp', '')}] {lg.get('content', '')}" for lg in logs]
                units.append(
                    {
                        "source_id": f"U{unit_idx:03d}",
                        "unit_type": "log",
                        "session_id": sid_prefix,
                        "timestamp": ts,
                        "text": f"行为日志 ({sid_prefix}):\n" + "\n".join(log_lines),
                    }
                )
                unit_idx += 1

            # Dialogue turns (preserve speaker user/assistant, strip generation action tags!)
            diag = hs.get("dialogue") or {}
            if isinstance(diag, dict):
                turn_lines: list[str] = []
                for tk in sorted(diag.keys(), key=_turn_sort_key):
                    t_item = diag[tk]
                    if isinstance(t_item, dict):
                        u_txt = (t_item.get("user") or {}).get("content", "")
                        a_txt = (t_item.get("assistant") or {}).get("content", "")
                        if u_txt:
                            turn_lines.append(f"User: {u_txt}")
                        if a_txt:
                            turn_lines.append(f"Assistant: {a_txt}")
                if turn_lines:
                    units.append(
                        {
                            "source_id": f"U{unit_idx:03d}",
                            "unit_type": "dialogue",
                            "session_id": sid_prefix,
                            "timestamp": ts,
                            "text": f"历史对话 ({sid_prefix} | {ts}):\n" + "\n".join(turn_lines),
                        }
                    )
                    unit_idx += 1

        # 2. Strict < cutoff current-session logs ONLY (ZERO current dialogue leakage!)
        curr_logs = [lg for lg in (q_sess.get("logs") or []) if lg.get("timestamp", "") < cutoff]
        if curr_logs:
            units.append(
                {
                    "source_id": f"U{unit_idx:03d}",
                    "unit_type": "log",
                    "session_id": q_sess["sample_id"],
                    "timestamp": cutoff,
                    "text": f"当期可见行为日志 ({q_sess['sample_id']}):\n"
                    + "\n".join(f"[{lg.get('timestamp', '')}] {lg.get('content', '')}" for lg in curr_logs),
                }
            )

        visible_cases.append(
            {
                "case_id": case_id,
                "user_id": uid,
                "cutoff_timestamp": cutoff,
                "query": t_obj["user_query"],
                "n_units": len(units),
                "units": units,
            }
        )
        gold_cases[case_id] = {
            "case_id": case_id,
            "query": t_obj["user_query"],
            "implicit_needs": t_obj["implicit_needs"],
            "requirement": t_obj["requirement"],
        }

    (OUT_DIR / "pal_pilot_6_visible.json").write_text(
        json.dumps(visible_cases, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "pal_pilot_6_gold.json").write_text(
        json.dumps(gold_cases, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Prepared PAL-Bench pilot: {len(visible_cases)} cases, units={[c['n_units'] for c in visible_cases]}")


def _http_get_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "du-dhg-pilot/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read().decode("utf-8")


def prepare_persona_pilot() -> None:
    csv_url = f"{HF_BASE}/benchmark/text/benchmark.csv"
    print(f"Fetching PersonaMem-v2 benchmark.csv from {csv_url} ...")
    csv_text = _http_get_text(csv_url)
    reader = csv.DictReader(io.StringIO(csv_text))
    target_set = set(TARGET_PERSONA_ROWS)
    selected_rows: dict[int, dict[str, str]] = {}
    for row_idx, row in enumerate(reader):
        if row_idx in target_set:
            selected_rows[row_idx] = row
        if len(selected_rows) == len(target_set):
            break

    print("Found PersonaMem-v2 rows:", sorted(selected_rows.keys()))
    visible_cases: list[dict[str, Any]] = []
    reader_options: dict[str, Any] = {}
    gold_cases: dict[str, Any] = {}

    for row_idx in TARGET_PERSONA_ROWS:
        row = selected_rows[row_idx]
        case_id = f"personamem-v2/benchmark_text/{row_idx}"
        hist_link = (row.get("chat_history_32k_link") or "").strip().lstrip("/")
        if not hist_link.startswith("data/"):
            hist_link = "data/chat_history_32k/" + Path(hist_link).name
        hist_url = f"{HF_BASE}/{hist_link}"
        print(f"  Fetching 32K history for row {row_idx}: {hist_link}")
        hist_obj = json.loads(_http_get_text(hist_url))
        msgs = hist_obj.get("chat_history") or []

        # Pack consecutive user+assistant messages into atomic L0 dialogue units (ZERO hidden persona!)
        units: list[dict[str, Any]] = []
        i = 0
        u_idx = 0
        while i < len(msgs):
            m = msgs[i]
            role = (m.get("role") or "").strip().lower()
            content = (m.get("content") or "").strip()
            if role == "user" and i + 1 < len(msgs) and (msgs[i + 1].get("role") or "").strip().lower() == "assistant":
                a_content = (msgs[i + 1].get("content") or "").strip()
                units.append(
                    {
                        "source_id": f"U{u_idx:03d}",
                        "msg_indices": [i, i + 1],
                        "text": f"User: {content}\nAssistant: {a_content}",
                    }
                )
                i += 2
            else:
                units.append(
                    {
                        "source_id": f"U{u_idx:03d}",
                        "msg_indices": [i],
                        "text": f"{role.capitalize()}: {content}",
                    }
                )
                i += 1
            u_idx += 1

        # Parse query (stored as JSON/dict string or plain string)
        raw_q = row.get("user_query", "")
        try:
            q_parsed = ast.literal_eval(raw_q)
            query_text = q_parsed.get("content", str(q_parsed)) if isinstance(q_parsed, dict) else str(q_parsed)
        except Exception:
            query_text = raw_q

        # Parse 1 correct + 3 incorrect options with deterministic per-case shuffle (stored ONLY in options/gold!)
        correct_ans = row["correct_answer"].strip()
        inc_raw = row["incorrect_answers"].strip()
        try:
            incorrect_list = ast.literal_eval(inc_raw)
            if not isinstance(incorrect_list, list):
                incorrect_list = [str(incorrect_list)]
        except Exception:
            incorrect_list = [inc_raw]

        choices = [correct_ans] + [str(x).strip() for x in incorrect_list[:3]]
        rng = random.Random(20261130 + row_idx)
        rng.shuffle(choices)
        letters = ["A", "B", "C", "D"]
        opt_map = {letters[k]: choices[k] for k in range(len(choices))}
        gold_letter = next(letters[k] for k in range(len(choices)) if choices[k] == correct_ans)

        visible_cases.append(
            {
                "case_id": case_id,
                "row_idx": row_idx,
                "persona_id": row.get("persona_id", ""),
                "query": query_text,
                "n_units": len(units),
                "units": units,
            }
        )
        reader_options[case_id] = {
            "case_id": case_id,
            "query": query_text,
            "options": opt_map,
        }
        gold_cases[case_id] = {
            "case_id": case_id,
            "gold_letter": gold_letter,
            "correct_answer": correct_ans,
            "pref_type": row.get("pref_type", ""),
            "who": row.get("who", ""),
            "updated": row.get("updated", ""),
            "preference": row.get("preference", ""),
        }

    (OUT_DIR / "persona_pilot_6_visible.json").write_text(
        json.dumps(visible_cases, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "persona_pilot_6_options.json").write_text(
        json.dumps(reader_options, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "persona_pilot_6_gold.json").write_text(
        json.dumps(gold_cases, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Prepared PersonaMem-v2 pilot: {len(visible_cases)} cases, units={[c['n_units'] for c in visible_cases]}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prepare_pal_pilot()
    prepare_persona_pilot()


if __name__ == "__main__":
    main()
