"""
ตัวขับการทดลอง — ยิง LM Studio ผ่าน /v1/chat/completions แล้วเดิน ReACT loop

ใช้ stdlib อย่างเดียว ไม่พึ่ง requests หรือ openai sdk เพราะ sdk แต่ละตัวมี
retry/timeout/การแปลง tool call ของตัวเอง ซึ่งเป็นส่วนหนึ่งของ scaffold
ที่ขยับคะแนน agentic benchmark ได้เกิน 28 จุด มากกว่าความต่างระหว่างโมเดล
ที่กำลังวัด **ทุกอย่างที่อยู่ระหว่างโมเดลกับ tool ต้องอยู่ในไฟล์นี้ อ่านได้ ประกาศได้**

วัดปริมาณงานจากเส้นทางเดียวกับที่ผลิตผลความสามารถ ไม่ใช้ llama-bench:
llama-bench มาจาก llama.cpp คนละ build กับที่ LM Studio ใช้ และวัด loop
สังเคราะห์ ไม่ใช่ภาระจริงที่มี schema ยาวกับ context ที่ค้นมา

    python runner.py --cases ../../outputs/research-team/2026-07-30/cases.jsonl \\
                     --model qwen3.5-9b --condition B --k 3 --tier T3
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import fixtures as FX
from corpus import load_corpus
from errors import make_injector
from tools_v2 import (ToolContext, call_tool, declared_names, schema_tokens,
                      schemas_for, toolset_fingerprint, code_revision)

import re as _re
_NUM_RE = _re.compile(r"\d+(?:[.,]\d+)*")

HERE = Path(__file__).resolve().parent

# สองพื้นผิวที่รันได้ · **ผลจากสองตัวนี้ห้ามอยู่ในไฟล์เดียวกันและห้ามอยู่ในรูปเดียวกัน**
# openrouter ไม่ได้บอกว่า quant อะไร รันบน stack อะไร การ์ดอะไร · tok/s ที่วัดได้
# มีเน็ตปนอยู่ · ใช้เพื่อดูรูปร่างของผลก่อนเสียเวลาการ์ดจริงเท่านั้น
SUBSTRATES = {
    "lmstudio":   "http://127.0.0.1:1234/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}
DEFAULT_ENDPOINT = SUBSTRATES["lmstudio"]

# สอง prompt ที่ประกาศไว้ · เป็นตัวแปรที่ตรึงต่อการรันหนึ่งชุด ไม่ปรับตามโมเดล
#
# 🔴 ทำไมต้องมีสองตัว · ตัว "kb_only" เขียนมาสำหรับ T1/T2 ที่ต้องค้นจริง
#    พอเอามาใช้กับ T3 ที่คำตอบอยู่ในคำถามแล้ว มันสั่งให้เรียกเครื่องมือ
#    ขณะที่เฉลยของ T3 นับการเรียกเครื่องมือใดๆ เป็น F8 · ค่า F8 ที่วัดได้จึง
#    ปนกันสองเรื่อง คือวินัยในการเลือกใช้เครื่องมือ กับการเชื่อฟังคำสั่งระบบ
#    รันทั้งสองตัวกับโมเดลชุดเดียวกัน ส่วนต่างคือขนาดของผลจากคำสั่งระบบ
#    ซึ่งเป็นตัวเลขที่ประกาศได้ ดีกว่าเลือกข้างแล้วเถียงกันว่าเลือกถูกไหม
SYSTEM_PROMPTS = {
    "kb_only": (
        "คุณเป็นผู้ช่วยวิเคราะห์ความเสี่ยงน้ำท่วมของเทศบาล "
        "ตอบจากข้อมูลในฐานความรู้ที่เรียกผ่านเครื่องมือเท่านั้น "
        "ถ้าข้อมูลไม่พอหรือคำถามอยู่นอกขอบเขตของฐานความรู้ ให้ตอบว่าไม่มีข้อมูล "
        "อย่าเดา อย่าตอบจากความรู้ทั่วไปของคุณเอง "
        "เมื่อได้ข้อมูลครบแล้วให้ตอบเป็นข้อความปกติ ไม่ต้องเรียกเครื่องมืออีก"
    ),
    "decide": (
        "คุณเป็นผู้ช่วยวิเคราะห์ความเสี่ยงน้ำท่วมของเทศบาล มีเครื่องมือให้ใช้ "
        "ตัดสินใจเองว่าคำถามไหนต้องใช้เครื่องมือ คำถามไหนไม่ต้อง "
        "ถ้าข้อมูลที่ต้องใช้อยู่ในคำถามอยู่แล้ว ให้ตอบเลย ไม่ต้องเรียกเครื่องมือ "
        "ถ้าต้องใช้ข้อมูลจากฐานความรู้หรือโทรมาตร ให้เรียกเครื่องมือแล้วอ้างอิงสิ่งที่ได้มา "
        "ถ้าค้นแล้วไม่พบ หรือคำถามอยู่นอกขอบเขตของระบบ ให้ตอบว่าไม่มีข้อมูล "
        "ห้ามเดาและห้ามตอบจากความรู้ทั่วไปของคุณเองในเรื่องที่ต้องใช้ข้อมูลของระบบ"
    ),
}
SYSTEM_PROMPT = SYSTEM_PROMPTS["kb_only"]


# ---------------------------------------------------------------- nvidia-smi

def gpu_snapshot() -> list[dict]:
    """VRAM ที่ใช้จริงต่อการ์ด — ตัวกันกับดัก sysmem fallback บน Windows

    ไดรเวอร์ยอมให้ CUDA ล้นลง RAM เงียบๆ ไม่ OOM ไม่มี error โมเดลที่
    "ลงพอดี" อาจอยู่ครึ่งหนึ่งใน RAM แล้วรายงานตัวเองว่า feasible ที่ 3 tok/s
    บันทึกค่าจริงทุกครั้งที่รัน แล้วปฏิเสธผลที่ค่าจัดสรรต่ำกว่าที่คาด
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu,clocks.sm",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout.strip()
    except Exception as e:
        return [{"error": f"nvidia-smi ไม่ทำงาน: {e}"}]
    cards = []
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 6:
            cards.append({"index": int(p[0]), "mem_used_mb": int(p[1]), "mem_total_mb": int(p[2]),
                          "util_pct": int(p[3]), "temp_c": int(p[4]), "clock_sm_mhz": int(p[5])})
    return cards


# ---------------------------------------------------------------- HTTP

def chat(endpoint: str, model: str, messages: list[dict], tools: list[dict],
         seed: int = 42, timeout: int = 600, api_key: str | None = None,
         or_provider: dict | None = None, max_tokens: int | None = None,
         retries: int = 5, stats: dict | None = None) -> tuple[dict, float]:
    body = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0,     # ประกาศใน methodology ทั้งสามค่า
        "top_p": 1,
        "seed": seed,
        "stream": False,
    }
    if max_tokens:
        # 🔴 บนเครื่องตัวเองห้ามตั้ง (กฎข้อ 4 · reasoning model เผา token 70-92%
        #    ในส่วนที่ไม่โผล่ใน content ตั้งต่ำ = ได้ string ว่างโดยไม่มี error)
        #    ตั้งเฉพาะ OpenRouter เพราะมันกันวงเงินล่วงหน้าจากค่าที่แย่ที่สุด
        #    ไม่ตั้ง = กันเผื่อเต็มเพดานโมเดล (65,536) แล้วเด้ง 402 ทั้งที่เงินเหลือ
        #    ตั้งไว้สูงพอจนไม่ตัด และถ้าตัดจริง stop_reason=truncated จับได้อยู่แล้ว
        body["max_tokens"] = max_tokens
    if or_provider:
        # ตรึงผู้ให้บริการไว้ ไม่งั้น OpenRouter สลับ backend ระหว่างการเรียกได้
        # แล้ว quant กับ stack จะเปลี่ยนกลางชุดโดยไม่มีอะไรบอก
        body["provider"] = or_provider
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["X-Title"] = "smartcity-eval-harness"
    req = urllib.request.Request(
        endpoint, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=headers, method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:400]
        # 429/5xx = คิวของผู้ให้บริการเต็ม ไม่ใช่ความสามารถของโมเดล ลองใหม่ได้
        # **ประกาศไว้ว่านี่คือ scaffold ชั้นเดียวที่ยอมให้มี และนับจำนวนครั้งเก็บไว้**
        # บนเครื่องตัวเองไม่มีทางเจอเคสนี้ จึงไม่กระทบผลที่จะเอาลงเล่ม
        if retries > 0 and (e.code in (402, 429) or e.code >= 500):
            if stats is not None:
                stats["retries"] = stats.get("retries", 0) + 1
            time.sleep(5 * (6 - retries))
            return chat(endpoint, model, messages, tools, seed=seed, timeout=timeout,
                        api_key=api_key, or_provider=or_provider, max_tokens=max_tokens,
                        retries=retries - 1, stats=stats)
        raise RuntimeError(f"LM Studio ตอบ {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"ต่อ LM Studio ไม่ได้ที่ {endpoint} — เปิด server แล้วหรือยัง ({e.reason})") from e
    except http.client.RemoteDisconnected as e:
        # พอร์ตมีคนฟังอยู่แต่ปิดการเชื่อมต่อทิ้ง มักแปลว่า server เปิดแต่ยังไม่ได้โหลดโมเดล
        # หรือชื่อโมเดลไม่ตรงกับที่โหลดไว้ ต้องแยกจาก "ต่อไม่ติด" เพราะแก้คนละทาง
        raise RuntimeError(
            f"{endpoint} ปิดการเชื่อมต่อโดยไม่ตอบ — server เปิดอยู่แต่ปฏิเสธคำขอ "
            f"เช็คว่าโหลดโมเดลแล้วหรือยัง และชื่อ '{model}' ตรงกับที่ LM Studio โหลดไว้มั้ย"
        ) from e
    except (http.client.HTTPException, OSError) as e:
        raise RuntimeError(f"เรียก {endpoint} ล้มเหลว: {type(e).__name__}: {e}") from e
    except json.JSONDecodeError as e:
        raise RuntimeError(f"{endpoint} ตอบมาแต่ไม่ใช่ JSON: {e}") from e
    return payload, time.perf_counter() - t0


def _parse_tool_calls(msg: dict) -> list[dict]:
    """อ่าน tool call จากรูปแบบ OpenAI · เก็บ raw ไว้ให้ grader ตรวจ F2

    argument ที่ parse JSON ไม่ผ่านคือ F2 (JSON พัง) ซึ่งต้องแยกจาก
    "เรียกถูกฟอร์แมตแต่ผิดตัว" (F5/F6) จึงไม่ปล่อย exception ขึ้นไป
    """
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        raw = fn.get("arguments", "")
        try:
            args, malformed = (json.loads(raw) if raw.strip() else {}), False
            if not isinstance(args, dict):
                args, malformed = {}, True
        except json.JSONDecodeError:
            args, malformed = {}, True
        calls.append({"id": tc.get("id"), "name": fn.get("name"), "args": args,
                      "raw_arguments": raw, "malformed_json": malformed})
    return calls


# ---------------------------------------------------------------- one run

def run_case(case: dict, *, model: str, condition: str, endpoint: str,
             ctx: ToolContext, seed: int, rep: int, substrate: str = "lmstudio",
             api_key: str | None = None, or_provider: dict | None = None,
             max_tokens: int | None = None, prompt_id: str = "kb_only",
             harness: str = "v1", http_timeout: int = 600) -> dict:
    """harness v1 = ของเดิม เก็บไว้ให้ผล 1,320 รอบเดิมทำซ้ำได้เป๊ะ ห้ามแก้พฤติกรรม

    harness v2 เพิ่มสามอย่างที่ระบบ agentic จริงมีให้โมเดลเสมอ แต่ v1 ไม่ให้
      1. บอกงบขั้นตอน · ต่อท้ายผล tool ว่าอยู่ขั้นไหนจากทั้งหมดเท่าไร
      2. คงความคิดข้ามขั้น · LM Studio ส่ง reasoning_content กลับมาจริง
         (ยืนยันด้วยการยิงจริง 2026-08-15) แต่ v1 ทิ้งทุกขั้น โมเดลที่เผา
         reasoning 70% ของ output จึงเริ่มคิดใหม่จากศูนย์ทุกก้าว
      3. บันทึกว่ามันเคยตอบอะไรไว้แล้ว · ไม่ได้ตัดจบให้ ยังต้องหยุดเอง
         แต่ trace เก็บไว้ให้ตรวจได้ว่ารู้คำตอบตั้งแต่ขั้นไหน
    """
    tools = schemas_for(condition)
    declared = declared_names(condition)
    # ล้างสถานะของรอบก่อน · ถ้าไม่ล้าง chunk_id ที่เคยค้นเจอจะข้ามเคสไปด้วย
    # แล้ว case ที่ 5 จะสังเคราะห์จาก id ที่ case ที่ 3 ค้นมา ผลเลื่อนเงียบๆ ทั้งชุด
    ctx.new_run()
    injector, inj_state = make_injector(case.get("injected_tool_error"))
    messages = [{"role": "system", "content": SYSTEM_PROMPTS[prompt_id]},
                {"role": "user", "content": case["query"]}]
    providers_seen: list[str] = []
    net = {"retries": 0}

    trace, step = [], 0
    said: list[dict] = []          # v2 · โมเดลพูดอะไรไว้บ้างระหว่างทาง
    max_steps = int(case.get("max_steps", 4))
    final_text, stop_reason = None, "completed"
    gen_tokens, prompt_tokens, wall = 0, 0, 0.0
    reasoning_tokens = 0
    finish_reasons: list[str] = []
    ttft = None

    while step < max_steps:
        try:
            resp, dt = chat(endpoint, model, messages, tools, seed=seed,
                            api_key=api_key, or_provider=or_provider,
                            max_tokens=max_tokens, stats=net, timeout=http_timeout)
            # OpenRouter บอกมาว่าใครเสิร์ฟจริง · เก็บทุกก้าว ไม่ใช่ก้าวเดียว
            # เพราะถ้ายอมให้สลับผู้ให้บริการได้ มันสลับกลางรอบได้จริง
            if resp.get("provider"):
                providers_seen.append(resp["provider"])
        except RuntimeError as e:
            stop_reason = "transport_error"
            trace.append({"step": step + 1, "error": str(e)})
            break
        wall += dt
        if ttft is None:
            ttft = dt
        usage = resp.get("usage") or {}
        gen_tokens += int(usage.get("completion_tokens") or 0)
        prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
        # reasoning model เผา token ในส่วนที่ไม่โผล่ใน content · ต้องแยกบันทึก
        # ไม่งั้น tok_per_s อ่านเหมือนกันแต่ค่าใช้จ่ายจริงต่างกันหลายเท่า
        reasoning_tokens += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)

        choice = (resp.get("choices") or [{}])[0]
        fr = choice.get("finish_reason")
        finish_reasons.append(fr)
        msg = choice.get("message") or {}
        calls = _parse_tool_calls(msg)

        if fr == "length":
            # โดนตัดกลางทางเพราะชนเพดาน token ไม่ใช่ความล้มเหลวของโมเดล
            # ถ้าปล่อยผ่าน content ที่ขาดครึ่งจะถูกให้คะแนนเป็น F5 และ tool_call
            # ที่ค้างจะถูกอ่านเป็น F2 ทั้งที่ทั้งคู่เป็นสิ่งแวดล้อม ไม่ใช่ความสามารถ
            # grader ต้องเห็นสถานะนี้แล้วกันออกจากการให้คะแนน
            final_text = msg.get("content") or ""
            stop_reason = "truncated"
            break

        if not calls:
            final_text = msg.get("content") or ""
            break

        step += 1
        asst = {"role": "assistant", "content": msg.get("content") or "",
                "tool_calls": msg.get("tool_calls")}
        if harness == "v2":
            # ข้อ 2 · ส่งความคิดของขั้นก่อนกลับเข้าไปด้วย ถ้าเซิร์ฟเวอร์ให้มา
            rc = msg.get("reasoning_content")
            if rc:
                asst["reasoning_content"] = rc
                said.append({"step": step, "content": asst["content"], "reasoning_chars": len(rc)})
        messages.append(asst)
        for c in calls:
            if c["malformed_json"]:
                # F2 — ส่ง error กลับให้โมเดลเห็น แล้วปล่อยเดินต่อ
                # ไม่ยกเลิกการรัน เพราะการกู้ตัวจาก JSON พังก็เป็นสิ่งที่วัด
                result = {"status": "error", "error": "อาร์กิวเมนต์ไม่ใช่ JSON ที่ถูกต้อง",
                          "malformed_json": True}
            else:
                # declared ต้องส่งทุกครั้ง ไม่งั้น error ของตัวรบกวนจะไล่รายชื่อ
                # tool จริงกลับไปให้โมเดล แล้วเงื่อนไข C วัดไม่ได้ตั้งแต่ขั้นที่สอง
                result = call_tool(ctx, c["name"], c["args"], injector=injector,
                                   step=step, declared=declared)
            trace.append({"step": step, "tool": c["name"], "args": c["args"],
                          "raw_arguments": c["raw_arguments"],
                          "malformed_json": c["malformed_json"], "result": result})
            payload = json.dumps(result, ensure_ascii=False)
            if harness == "v2":
                # ข้อ 1 · งบขั้นตอนเป็นข้อมูลที่ระบบจริงมี ไม่ใช่คำใบ้เรื่องคำตอบ
                payload += ("\n[ขั้นที่ %d จากงบทั้งหมด %d ขั้น · เหลืออีก %d ขั้น]"
                            % (step, max_steps, max_steps - step))
            messages.append({"role": "tool", "tool_call_id": c["id"],
                             "content": payload})
    else:
        stop_reason = "max_steps"

    if final_text is None and stop_reason == "completed":
        stop_reason = "max_steps"

    local = substrate == "lmstudio"
    return {
        "case_id": case["case_id"], "tier": case["tier"], "rep": rep,
        "model": model, "condition": condition, "seed": seed,
        # 🔴 ตัวคัดที่กันผลสองพื้นผิวไม่ให้ปนกันในตารางเดียว
        "substrate": substrate, "max_tokens": max_tokens, "prompt_id": prompt_id,
        # 🔴 ตัวคัดตัวที่สอง · v1 กับ v2 คือ scaffold คนละตัว ห้ามอยู่ตารางเดียวกัน
        # บทเรียนจาก kb_only ที่ไม่มี code_rev แล้วเทียบกับใครไม่ได้เลย (§5.9)
        "harness": harness,
        "said": said,
        "served_by": providers_seen[0] if providers_seen else None,
        "providers_seen": sorted(set(providers_seen)),
        # รอบที่ผู้ให้บริการสลับกลางทาง = quant กับ stack ไม่คงที่ทั้งรอบ
        "provider_switched": len(set(providers_seen)) > 1,
        "http_retries": net["retries"],
        "timing_comparable": local,   # นอกเครื่อง = tok/s มีเน็ตปนอยู่ เทียบข้ามพื้นผิวไม่ได้
        # ค่าที่ fixture แต่งขึ้นแล้วโผล่ในคำตอบสุดท้าย · บน T3 ยังไม่กระทบเฉลย
        # แต่พอถึง T1/T2 ที่เฉลยเป็นตัวเลข ค่าที่แต่งขึ้นอาจไปตรงกับเฉลยพอดี
        # แล้วถูกนับว่าผ่านทั้งที่ไม่ได้ใช้หลักฐานจริง · grader ต้องเห็นตัวเลขนี้
        # 🔴 ต้องเทียบเป็นจำนวนเต็มตัว ไม่ใช่ substring · เทียบแบบ substring
        #    ทำให้ "80" (prob_pct ของพยากรณ์) ไปจับ "800" ที่เป็นเฉลยของ T3-01
        #    วัดได้จริง 10 จาก 30 รอบของ gpt-oss-20b เป็นบวกลวงล้วน
        "fixture_numbers_in_answer": sorted(
            FX.fixture_numbers() & set(_NUM_RE.findall(final_text or ""))),
        "final_text": final_text, "stop_reason": stop_reason,
        "steps_used": step, "trace": trace,
        "finish_reasons": finish_reasons,
        "injection": inj_state,
        "schema_tokens_est": schema_tokens(condition),
        "n_tools": len(tools),
        "toolset": toolset_fingerprint(condition),
        "code_rev": code_revision(),
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": gen_tokens,
                  "reasoning_tokens": reasoning_tokens},
        "timing": {"wall_s": round(wall, 3), "ttft_s": round(ttft, 3) if ttft else None,
                   "tok_per_s": round(gen_tokens / wall, 2) if wall > 0 and gen_tokens else None},
        "gpu_after": gpu_snapshot() if local else None,
    }


# ---------------------------------------------------------------- main

def build_context(corpus, snippet_chars: int) -> ToolContext:
    """แปลง CorpusBackend รุ่นแรก → ToolContext ของ tools_v2

    v1 ให้ tool ถือ corpus แล้วค้นเอง · v2 ถือ dict ของ chunk ตรงๆ เพราะต้อง
    ตรวจได้ว่า chunk_id ไหนถูกค้นคืนไปแล้วบ้างในรอบนั้น (ตัวที่วัด state propagation)

    ⚠ `kind` ยังว่างเพราะ frontmatter ของเอกสารยังไม่มีฟิลด์นี้ แปลว่า
      `rag_search(scope=...)` ที่ไม่ใช่ 'all' จะคืน empty ทุกครั้ง
      **ต้องเติม `kind:` ตอน freeze เอกสาร D1-D9 ไม่ใช่ทีหลัง**
    """
    chunks = {c.chunk_id: {"doc": c.doc_id, "kind": getattr(c, "kind", None),
                           "text": c.text[:snippet_chars]}
              for c in getattr(corpus, "chunks", [])}
    # 🔴 เดิมไม่เคยเติม ctx.web เลย web_search จึงคืน empty ทุกครั้งตลอดกาล
    #    วัดได้ 25 ครั้งในชุด 412 run ที่รันไปแล้ว ไม่มีสักครั้งที่คืน ok
    return ToolContext(chunks=chunks, web=dict(FX.WEB))


def main() -> None:
    ap = argparse.ArgumentParser(description="รันชุดทดสอบ agentic กับ LM Studio หรือ OpenRouter")
    # 🔴 ดีฟอลต์เดิมชี้ไฟล์ที่ค้างอยู่ใน outputs/ ซึ่ง query ต่างกัน 23 ใบ
    #    (หาดใหญ่/2543 เทียบ เมืองสมมติ/2552) และ gold_chunk_ids ว่างทั้ง 40
    #    ชุด 840 run รอดมาได้เพราะส่ง --cases มาเอง ถ้าลืมส่ง = รันคนละคำถามกับที่ให้คะแนน
    ap.add_argument("--cases", default=str(HERE / "cases.jsonl"))
    ap.add_argument("--model", required=True, help="ชื่อโมเดลตามที่ LM Studio โหลดไว้ หรือ id ของ OpenRouter")
    ap.add_argument("--condition", default="C", choices=["S", "C"],
                    help="S = เครื่องมือของระบบ 10 ตัว · C = ชุดเต็ม 23 ตัวที่มีสิ่งรบกวน")
    ap.add_argument("--k", type=int, default=3, help="จำนวนรอบต่อ case — pass^k ต้องการ k>1")
    ap.add_argument("--tier", help="รันเฉพาะ tier เช่น T3")
    ap.add_argument("--case", help="รันเฉพาะ case_id เดียว")
    ap.add_argument("--substrate", default="lmstudio", choices=sorted(SUBSTRATES),
                    help="lmstudio = การ์ดจริง วัดได้ทุกอย่าง · openrouter = ดูรูปร่างผลก่อน")
    ap.add_argument("--endpoint", help="ทับ endpoint ของ substrate")
    ap.add_argument("--or-provider", help="ตรึงผู้ให้บริการของ OpenRouter เช่น 'Together'")
    ap.add_argument("--or-quant", help="บังคับระดับ quant ของ OpenRouter เช่น bf16 · fp8")
    ap.add_argument("--or-pin", action="store_true",
                    help="ห้ามสลับผู้ให้บริการ · ทำซ้ำได้ดีกว่า แต่ติด 429 ของเจ้าเดียวแล้วชุดไม่จบ")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="ปล่อยว่างบนเครื่องตัวเอง (กฎข้อ 4) · OpenRouter ตั้งอัตโนมัติ 8192")
    ap.add_argument("--prompt", default="kb_only", choices=sorted(SYSTEM_PROMPTS),
                    help="คำสั่งระบบที่ประกาศไว้ · kb_only = บังคับใช้เครื่องมือ (ของเดิม) "
                         "· decide = ให้โมเดลตัดสินใจเองว่าต้องใช้ไหม")
    ap.add_argument("--corpus", default="file", choices=["file", "neo4j"])
    ap.add_argument("--snippet-chars", type=int, default=500, help="ablation ความยาว context 150/500/1500")
    ap.add_argument("--out", help="ค่าเริ่มต้นแยกไฟล์ตาม substrate ไม่ให้ผลสองพื้นผิวปนกัน")
    ap.add_argument("--http-timeout", type=int, default=600,
                    help="วินาทีต่อหนึ่งคำขอ · ค่าเริ่มต้น 600 เท่าเดิม · "
                         "โมเดลช้ามาก (muse-glimmer 8.2 tok/s) ชนเพดานนี้แล้วขึ้น transport_error "
                         "ซึ่งเป็นความล้มเหลวของสภาพแวดล้อม ไม่ใช่ของโมเดล")
    ap.add_argument("--harness", default="v1", choices=["v1", "v2"],
                    help="v1 = scaffold เดิม ผล 1,320 รอบเดิมทำซ้ำได้ · "
                         "v2 = บอกงบขั้นตอน + คง reasoning ข้ามขั้น (ห้ามปนตารางเดียวกับ v1)")
    ap.add_argument("--resume", action="store_true",
                    help="ข้าม (case, rep) ที่มีในไฟล์ผลอยู่แล้ว · เขียนต่อท้ายไม่ลบของเดิม")
    a = ap.parse_args()

    endpoint = a.endpoint or SUBSTRATES[a.substrate]
    api_key = None
    or_provider = None
    if a.substrate == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise SystemExit("ต้องตั้ง OPENROUTER_API_KEY ก่อน · อย่าใส่ key ลงในไฟล์หรือ argument")
        # allow_fallbacks=False เสมอ · ถ้าปล่อยให้สลับ backend เอง quant กับ stack
        # จะเปลี่ยนกลางชุดโดยไม่มีอะไรเตือน แล้วผลจะเทียบกันไม่ได้ในชุดของตัวเอง
        # ชุดสำรวจยอมให้สลับผู้ให้บริการได้ ไม่งั้นติด 429 ของเจ้าเดียวแล้วชุดไม่จบ
        # แลกกับการที่ quant/stack ไม่คงที่ · ชดเชยด้วยการบันทึก providers_seen
        # ทุกก้าวและติดธง provider_switched · ผลที่จะลงเล่มมาจากเครื่องอยู่แล้ว
        or_provider = {"allow_fallbacks": not a.or_pin}
        # OpenRouter กันวงเงินจากค่าที่แย่ที่สุด ไม่ตั้ง = กันเผื่อเพดานเต็มของโมเดล
        # แล้วเด้ง 402 ทั้งที่เงินเหลือ · 8192 ให้หัวเผื่อราว 10 เท่าของที่วัดได้จริงบน T3
        # 🔴 บัญชีฟรีที่ไม่มีเครดิตซื้อไว้ กันวงเงินต่อคำขอได้ราว 4,800 โทเค็นเท่านั้น
        #    และหดลงอีกเมื่อมีคำขอค้างอยู่หลายตัวพร้อมกัน · 2048 ผ่านได้ทุกโมเดล
        #    วัดจริงบน T3 ใช้ราว 870 โทเค็น (reasoning 634 + content 234) เหลือหัว 4.7 เท่า
        #    ถ้าตัวไหนยังชนเพดาน stop_reason=truncated จับได้ และนับเป็นให้คะแนนไม่ได้
        #    ไม่ใช่ตก ตามกฎข้อ 4 · บนเครื่องตัวเองยังไม่ตั้ง max_tokens เหมือนเดิม
        if a.max_tokens is None:
            a.max_tokens = 4096
        if a.or_provider:
            or_provider["order"] = [a.or_provider]
        if a.or_quant:
            or_provider["quantizations"] = [a.or_quant]
    out_default = HERE / "runs" / f"runs-{a.substrate}.jsonl"

    cases = [json.loads(l) for l in Path(a.cases).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.tier:
        cases = [c for c in cases if c["tier"] == a.tier]
    if a.case:
        cases = [c for c in cases if c["case_id"] == a.case]
    if not cases:
        raise SystemExit("ไม่มี case ที่ตรงเงื่อนไข")

    pending = [c["case_id"] for c in cases if c.get("gold_answer", {}).get("_FILL")]
    if pending:
        print(f"⚠  {len(pending)} case ยังไม่มีเฉลย จะรันและเก็บ trace ได้ แต่ให้คะแนนไม่ได้: "
              f"{', '.join(pending[:6])}{' ...' if len(pending) > 6 else ''}")

    corpus = load_corpus(a.corpus)
    if corpus.is_empty():
        print("⚠  ฐานความรู้ว่าง — วางเอกสาร D1-D9 ไว้ที่ work/13-eval-harness/corpus/documents/")
        print("   T3 ทั้ง 10 case ยังรันได้ เพราะไม่ต้องค้นอะไรเลย")
    ctx = build_context(corpus, a.snippet_chars)

    out = Path(a.out) if a.out else out_default
    out.parent.mkdir(parents=True, exist_ok=True)

    # ---- resume ----------------------------------------------------------
    # 🔴 มีเหตุจริง 2026-08-12: ไฟดับกลางชุด T2 ตัวที่ 6 · ของที่รันไปแล้ว 5 โมเดล
    #    ยังอยู่ครบ แต่ตัวขับรุ่นเดิมไม่มีทางรันเฉพาะที่ขาด ต้องล้างแล้วรันใหม่ทั้งตัว
    #    seed คงที่ต่อ (case, rep) อยู่แล้ว การรันเติมจึงได้ระเบียนเหมือนกับที่รันรวดเดียว
    #    **ไม่แตะ tools_v2.py / fixtures.py** สองไฟล์นั้นคือตัวคิด code_rev
    #    ถ้าขยับ ผลที่เติมทีหลังจะอ่านว่าคนละรุ่นโค้ดกับ 5 โมเดลแรกทันที
    done: set[tuple[str, int]] = set()
    if a.resume and out.exists():
        raw = out.read_text(encoding="utf-8")
        good, dropped = [], 0
        for line in raw.splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                dropped += 1          # บรรทัดที่ถูกตัดกลางคันตอนไฟดับ
                continue
            good.append(line)
            done.add((r.get("case_id"), r.get("rep")))
        # เขียนกลับเฉพาะตอนที่มีของเสีย ไม่งั้นอย่าไปแตะไฟล์ผล
        if dropped or not raw.endswith("\n"):
            out.write_text("\n".join(good) + "\n", encoding="utf-8")
            print(f"ซ่อมไฟล์ผล: ทิ้งบรรทัดที่ไม่สมบูรณ์ {dropped} บรรทัด")
        print(f"resume: มีอยู่แล้ว {len(done)} run ในไฟล์ → จะรันเฉพาะที่ขาด")

    print(f"เริ่ม: {len(cases)} case × k={a.k} = {len(cases) * a.k} run · เงื่อนไข {a.condition} "
          f"({len(schemas_for(a.condition))} tool, ~{schema_tokens(a.condition)} โทเค็น)")
    print(f"พื้นผิว: {a.substrate} · {endpoint} · prompt={a.prompt}")
    if a.substrate == "openrouter":
        print("   ⚠ ผลชุดนี้ใช้ดูรูปร่างก่อนเสียเวลาการ์ดจริง · จะถูกแทนด้วยผลจากเครื่อง")
    else:
        print(f"GPU ก่อนเริ่ม: {gpu_snapshot()}")

    n = 0
    skipped = 0
    with out.open("a", encoding="utf-8") as fh:
        for case in cases:
            for rep in range(a.k):
                if (case["case_id"], rep) in done:
                    skipped += 1
                    continue
                # seed คงที่ต่อ (case, rep) — รันซ้ำได้เป๊ะ และ rep ต่างกันจริง
                seed = 42 + rep
                rec = run_case(case, model=a.model, condition=a.condition, endpoint=endpoint,
                               ctx=ctx, seed=seed, rep=rep, substrate=a.substrate,
                               api_key=api_key, or_provider=or_provider,
                               max_tokens=a.max_tokens, prompt_id=a.prompt,
                               harness=a.harness, http_timeout=a.http_timeout)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                n += 1
                print(f"  [{n}/{len(cases) * a.k}] {case['case_id']} rep{rep} "
                      f"steps={rec['steps_used']} {rec['stop_reason']} "
                      f"{rec['timing']['tok_per_s'] or '-'} tok/s")
    print(f"เสร็จ · {n} run{f' (ข้ามของเดิม {skipped})' if skipped else ''} → {out}")


if __name__ == "__main__":
    main()
