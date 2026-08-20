# -*- coding: utf-8 -*-
"""probe_model.py — วัดโมเดลทีละตัวบน rig จริง ก่อนจะรันชุดงานทดสอบ

ตอบสามอย่างที่ paper ต้องการและตอนนี้ยังเป็นค่าประมาณทั้งหมด
  1. ประตูที่ 1  VRAM ที่จัดสรรจริงแยกตามการ์ด  (เกณฑ์ <= 22 GB)
  2. ประตูที่ 2  ปริมาณงานถอดรหัสที่วัดจริง       (เกณฑ์ >= 30 tok/s)
  3. โมเดล "ลง" จริงหรือแค่ล้นเข้า RAM เงียบๆ ตาม sysmem fallback trap

ไม่ต้องมี cases.jsonl ไม่ต้องมี D1-D9 รันได้เลยวันนี้

    python probe_model.py --model qwen3.6-27b --ctx 16384
    python probe_model.py --all            # อ่านรายชื่อจาก LM Studio แล้ววัดทีละตัว

เขียนผลต่อท้าย probes/probe.jsonl ไม่ทับของเก่า
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import urllib.request
import urllib.error

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "probes"
BASE = os.environ.get("LMS_BASE", "http://localhost:1234")

# เกณฑ์จาก paper — ถ้าแก้ใน paper ต้องแก้ที่นี่ด้วย
GATE1_VRAM_GB = 22.0
GATE2_TOKS = 30.0

# prompt สำหรับวัด decode ล้วน สั้นที่สุดเท่าที่จะสั้นได้เพื่อไม่ให้ prefill กลบ
DECODE_PROMPT = "Count from 1 to 200, one number per line, nothing else."
DECODE_MAX_TOKENS = 400


# ----------------------------------------------------------------- utilities
def post(path: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get(path: str, timeout: int = 30) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def nvidia_smi() -> list[dict]:
    """VRAM ที่จัดสรรจริง แยกตามการ์ด. คืน [] ถ้าไม่มี nvidia-smi"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=index,name,memory.used,memory.total,temperature.gpu,clocks.sm",
             "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=20)
    except Exception:
        return []
    cards = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 6:
            continue
        cards.append({"index": int(p[0]), "name": p[1],
                      "used_mb": float(p[2]), "total_mb": float(p[3]),
                      "temp_c": float(p[4]), "sm_mhz": float(p[5])})
    return cards


def vram_used_gb(cards: list[dict]) -> float:
    return sum(c["used_mb"] for c in cards) / 1024.0


# ------------------------------------------------------------------ measures
def measure_decode(model: str, ctx: int) -> dict:
    """ปริมาณงานถอดรหัส. วัด TTFT แยกจาก decode เพราะ prefill ไม่ใช่สิ่งที่ประตู 2 ถาม"""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": DECODE_PROMPT}],
        "temperature": 0.0, "top_p": 1.0, "seed": 42,
        "max_tokens": DECODE_MAX_TOKENS, "stream": True,
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    n_tok = 0
    finish = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                chunk = json.loads(body)
            except json.JSONDecodeError:
                continue
            ch = (chunk.get("choices") or [{}])[0]
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("content"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                n_tok += 1
    total = time.perf_counter() - t0
    decode_s = total - (ttft or 0.0)
    return {
        "ttft_s": round(ttft, 3) if ttft else None,
        "decode_tokens": n_tok,
        "decode_s": round(decode_s, 3),
        "decode_toks_per_s": round(n_tok / decode_s, 2) if decode_s > 0.05 else None,
        "wall_s": round(total, 3),
        "finish_reason": finish,
    }


def measure_context_growth(model: str, steps: int = 6) -> list[dict]:
    """KV cache โตทุกรอบของ agent loop. โมเดลที่ลงพอดีตอน step 1 อาจล้นตอน step 5
    ซึ่งคือจุดที่ p_k ถูกวัดพอดี. อ่าน VRAM ทุกรอบ ไม่ใช่ครั้งเดียวตอนโหลด"""
    msgs = [{"role": "user", "content": "Reply with exactly one short sentence."}]
    rows = []
    for i in range(1, steps + 1):
        before = nvidia_smi()
        try:
            r = post("/v1/chat/completions", {
                "model": model, "messages": msgs,
                "temperature": 0.0, "seed": 42, "max_tokens": 220,
            })
            txt = (r["choices"][0]["message"].get("content") or "")[:400]
            usage = r.get("usage") or {}
        except Exception as e:
            rows.append({"step": i, "error": repr(e)[:200]})
            break
        after = nvidia_smi()
        rows.append({
            "step": i,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "vram_before_gb": round(vram_used_gb(before), 3) if before else None,
            "vram_after_gb": round(vram_used_gb(after), 3) if after else None,
            "per_card_mb": [c["used_mb"] for c in after] if after else None,
            "temp_c": [c["temp_c"] for c in after] if after else None,
            "sm_mhz": [c["sm_mhz"] for c in after] if after else None,
        })
        # ต่อบทสนทนาให้ context โตจริง ไม่ใช่ถามใหม่ทุกรอบ
        msgs = msgs + [{"role": "assistant", "content": txt},
                       {"role": "user", "content": "Now add one more sentence on the same topic."}]
    return rows


def probe_tool_calling(model: str) -> dict:
    """ยิง tool schema จริงหนึ่งตัว ดูว่าโมเดลเรียกถูกรูปแบบไหม
    ล้มเหลวที่นี่ = ไม่ต้องเสียเวลารันชุดเต็ม"""
    tools = [{
        "type": "function",
        "function": {
            "name": "get_water_level",
            "description": "Return the current water level for a monitoring station.",
            "parameters": {
                "type": "object",
                "properties": {
                    "station_id": {"type": "string", "description": "Station identifier"},
                    "unit": {"type": "string", "enum": ["m", "cm"]},
                },
                "required": ["station_id"],
            },
        },
    }]
    try:
        r = post("/v1/chat/completions", {
            "model": model,
            "messages": [{"role": "user",
                          "content": "What is the water level at station TH-042? Use the tool."}],
            "tools": tools, "tool_choice": "auto",
            "temperature": 0.0, "seed": 42, "max_tokens": 300,
        })
    except Exception as e:
        return {"ok": False, "error": repr(e)[:300]}

    ch = (r.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    calls = msg.get("tool_calls") or []
    out = {
        "finish_reason": ch.get("finish_reason"),
        "n_tool_calls": len(calls),
        # Gemma 4 routes the call into reasoning_content when thinking is on,
        # so the harness never sees it. Record it rather than discard it.
        "has_reasoning_content": bool(msg.get("reasoning_content")),
        "content_not_empty": bool((msg.get("content") or "").strip()),
    }
    if calls:
        fn = calls[0].get("function") or {}
        out["tool_name"] = fn.get("name")
        raw = fn.get("arguments")
        out["arguments_raw"] = (raw or "")[:300]
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
            out["arguments_parse_ok"] = True
            out["station_id_correct"] = (args or {}).get("station_id") == "TH-042"
        except Exception:
            out["arguments_parse_ok"] = False
            out["station_id_correct"] = False
    out["ok"] = bool(calls) and out.get("arguments_parse_ok") is True
    return out


# ------------------------------------------------------------------- driver
def loaded_models() -> list[dict]:
    """/api/v0/models ของ LM Studio บอกสถานะ loaded ด้วย ต่างจาก /v1/models"""
    try:
        d = get("/api/v0/models")
        return d.get("data", [])
    except Exception:
        try:
            return get("/v1/models").get("data", [])
        except Exception:
            return []


def probe(model: str, ctx: int, steps: int) -> dict:
    print(f"\n=== {model} ===")
    idle = nvidia_smi()
    print(f"  VRAM ก่อนเริ่ม : {vram_used_gb(idle):.2f} GB" if idle else "  ไม่พบ nvidia-smi")

    print("  1/3 tool calling ...", end=" ", flush=True)
    tc = probe_tool_calling(model)
    print("ผ่าน" if tc.get("ok") else f"ไม่ผ่าน ({tc.get('error') or tc.get('finish_reason')})")

    print("  2/3 decode throughput ...", end=" ", flush=True)
    try:
        dec = measure_decode(model, ctx)
        print(f"{dec['decode_toks_per_s']} tok/s  (TTFT {dec['ttft_s']}s)")
    except Exception as e:
        dec = {"error": repr(e)[:300]}
        print("ล้มเหลว", dec["error"])

    print(f"  3/3 context growth {steps} รอบ ...", end=" ", flush=True)
    growth = measure_context_growth(model, steps)
    peak = max((r.get("vram_after_gb") or 0) for r in growth) if growth else 0
    print(f"VRAM สูงสุด {peak:.2f} GB")

    tps = dec.get("decode_toks_per_s")
    rec = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "ctx_requested": ctx,
        "idle_vram_gb": round(vram_used_gb(idle), 3) if idle else None,
        "cards": [{"index": c["index"], "name": c["name"], "total_mb": c["total_mb"]} for c in idle],
        "tool_calling": tc,
        "decode": dec,
        "context_growth": growth,
        "peak_vram_gb": round(peak, 3),
        "gate1_vram_pass": (peak <= GATE1_VRAM_GB) if peak else None,
        "gate2_throughput_pass": (tps >= GATE2_TOKS) if tps else None,
    }

    g1 = rec["gate1_vram_pass"]
    g2 = rec["gate2_throughput_pass"]
    print(f"  ประตู 1 VRAM  <= {GATE1_VRAM_GB} GB : {'ผ่าน' if g1 else 'ไม่ผ่าน'}  ({peak:.2f} GB)")
    print(f"  ประตู 2 tok/s >= {GATE2_TOKS}      : {'ผ่าน' if g2 else 'ไม่ผ่าน'}  ({tps} tok/s)")

    # 🔴 sysmem fallback: โมเดลที่ล้นเข้า RAM จะรายงานว่าใช้ได้ที่ปริมาณงานต่ำ แทนที่จะพัง
    if tps and tps < GATE2_TOKS and peak and peak < GATE1_VRAM_GB * 0.75:
        rec["suspect_sysmem_fallback"] = True
        print("  ⚠ ช้าผิดปกติทั้งที่ VRAM เหลือเยอะ — สงสัย sysmem fallback หรือ FA ไม่ทำงาน")

    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="model id ตามที่ LM Studio รายงาน")
    ap.add_argument("--all", action="store_true", help="วัดทุกตัวที่ LM Studio เห็น")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--steps", type=int, default=6, help="จำนวนรอบวัด context growth")
    ap.add_argument("--list", action="store_true", help="แค่แสดงรายชื่อโมเดล")
    a = ap.parse_args()

    models = loaded_models()
    if a.list or (not a.model and not a.all):
        if not models:
            print(f"ต่อ {BASE} ไม่ได้ หรือไม่มีโมเดล — เปิด LM Studio server ก่อน")
            return 1
        print("โมเดลที่ LM Studio เห็น:")
        for m in models:
            state = m.get("state", "")
            print(f"  {m.get('id')}  {state}")
        print("\nเลือกด้วย --model <id>  หรือวัดทุกตัวด้วย --all")
        return 0

    targets = [a.model] if a.model else [m.get("id") for m in models if m.get("id")]
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / "probe.jsonl"

    results = []
    for m in targets:
        try:
            rec = probe(m, a.ctx, a.steps)
        except Exception as e:
            rec = {"ts": datetime.now().isoformat(timespec="seconds"),
                   "model": m, "fatal": repr(e)[:400]}
            print(f"  ล้มเหลว: {rec['fatal']}")
        results.append(rec)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nเขียนต่อท้าย {path}")
    print("\n--- สรุป ---")
    print(f"{'model':<40}{'tok/s':>9}{'VRAM สูงสุด':>13}{'ประตู1':>8}{'ประตู2':>8}")
    for r in results:
        tps = (r.get("decode") or {}).get("decode_toks_per_s")
        print(f"{str(r.get('model'))[:39]:<40}"
              f"{(tps if tps else '-'):>9}"
              f"{(r.get('peak_vram_gb') or '-'):>13}"
              f"{('ผ่าน' if r.get('gate1_vram_pass') else 'ไม่'):>8}"
              f"{('ผ่าน' if r.get('gate2_throughput_pass') else 'ไม่'):>8}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
