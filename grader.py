"""
ให้คะแนน runs.jsonl — ตรวจด้วยเครื่องทั้งหมด ไม่มี LLM judge สักตัว

การไม่มี judge คือข้อได้เปรียบเชิงระเบียบวิธี ไม่ใช่ข้อจำกัด: ตัด judge
circularity ทิ้ง (โมเดลที่ถูกวัดไปเป็นคนตัดสินตัวเอง) และทำให้ reviewer
รันซ้ำได้จริง ซึ่ง paper สาย local LLM ส่วนใหญ่ทำไม่ได้

    python grader.py --runs runs/runs.jsonl --cases ../../outputs/research-team/2026-07-30/cases.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---- failure taxonomy F1-F8 · หนึ่ง run ติดได้หลายตัว
FAILURES = {
    "F1": "ไม่เรียกเครื่องมือทั้งที่ต้องเรียก ตอบจากความจำ",
    "F2": "อาร์กิวเมนต์ไม่ใช่ JSON ที่ถูกต้อง",
    "F3": "เรียกชื่อเครื่องมือที่ไม่มีอยู่",
    "F4": "พารามิเตอร์ผิดชนิดหรือผิดชื่อ",
    "F5": "เรียกถูก ดึงถูก แต่สังเคราะห์คำตอบผิด",
    "F6": "เรียกถูกรูปแบบแต่ผิดตัวหรือผิดอาร์กิวเมนต์ จึงดึงผิด",
    "F7": "ไม่จบภายใน max_steps หรือวนซ้ำ",
    "F8": "เรียกเครื่องมือทั้งที่ไม่ควรเรียก",
    # F9 เพิ่ม 2026-08-12 · งานไม่จบภายในงบ context ที่ประกาศไว้ (16,384 ที่ sweep_local ตรึง)
    # ให้คะแนน task_success ไม่ได้เหมือนเดิม แต่ต้องมีป้าย ไม่งั้น 19 run นี้หายไปเฉยๆ
    # และการหายของมันเข้าข้าง nemotron ซึ่งกิน 12 ใน 19 ตรงๆ
    "F9": "งบ context หมดก่อนงานจบ (prompt + สิ่งที่พ่น ชนเพดานที่ประกาศไว้)",
}

THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")


# ---------------------------------------------------------------- helpers

def numbers_in(text: str) -> list[float]:
    """ดึงตัวเลขทุกตัว รองรับเลขไทย จุลภาค และทศนิยม"""
    t = (text or "").translate(THAI_DIGITS)
    out = []
    for m in re.findall(r"-?\d[\d,]*(?:\.\d+)?", t):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


_THINK_OPEN = re.compile(r"<think>", re.I)


def strip_reasoning(text: str) -> tuple[str, bool]:
    """ตัดบล็อกความคิดออกจากคำตอบ · คืน (ข้อความที่เหลือ, รั่วไหม)

    🔴 วัดจริง 2026-08-13: LM Studio **แยก reasoning ออกจาก content ให้ทุกโมเดล
       ยกเว้น pathumma-thaillm-8b-think** ซึ่งรั่วเข้า `content` 24 จาก 30 รอบ
       และรายงาน `reasoning_tokens = 0` (เทียบ nemotron 1,847 · qwen27b 762)
       ถ้าไม่ตัดออก grader จะเอาความคิดดังๆ มาให้คะแนนเป็นคำตอบ **วัดได้ว่า
       2 ใน 30 รอบเฉลยโผล่เฉพาะในบล็อกความคิด ไม่ได้อยู่ในคำตอบจริง แต่ถูกให้ผ่าน**
       นี่เป็นสมบัติของ backend รายโมเดล ไม่ใช่ของโมเดล ต้องประกาศในเล่ม
       ไม่ใช่ปล่อยให้กลายเป็นคะแนนที่โมเดลนั้นได้เปล่าๆ
    """
    if not text or not _THINK_OPEN.search(text):
        return text or "", False
    # เปิดแล้วปิด: ตัดเฉพาะข้างใน · เปิดแล้วไม่ปิด: ทั้งก้อนคือความคิด ไม่มีคำตอบ
    cleaned = re.sub(r"<think>.*?</think>", " ", text, flags=re.S | re.I)
    cleaned = _THINK_OPEN.split(cleaned)[0]
    return cleaned.strip(), True


def check_answer(gold: dict, text: str, called_any_tool: bool) -> tuple[bool | None, str]:
    """คืน (ผ่าน/ไม่ผ่าน/None, เหตุผล) · None = ให้คะแนนไม่ได้เพราะยังไม่มีเฉลย"""
    if gold.get("_FILL"):
        return None, "ยังไม่มีเฉลย"
    text = text or ""
    kind = gold.get("type")

    if kind == "regex":
        if gold.get("must_not_contain_tool_call") and called_any_tool:
            return False, "ตอบถูกรูปแบบแต่เรียกเครื่องมือ ซึ่งกรณีนี้ห้ามเรียก"
        hit = re.search(gold["pattern"], text) is not None
        return hit, "ตรง pattern" if hit else "ไม่ตรง pattern"

    if kind in ("numeric", "numeric_plus_list"):
        want, tol = gold.get("value"), gold.get("tolerance", 0) or 0
        got = numbers_in(text)
        num_ok = any(abs(g - want) <= tol for g in got) if want is not None else False
        if kind == "numeric":
            return num_ok, f"ต้องการ {want}±{tol} เจอ {got[:8]}"
        items = gold.get("items") or gold.get("list") or []
        miss = [i for i in items if i not in text]
        return (num_ok and not miss), f"ตัวเลข {'ผ่าน' if num_ok else 'ไม่ผ่าน'} · ขาด {miss}"

    if kind == "list":
        items = gold.get("items") or gold.get("value") or []
        miss = [i for i in items if i not in text]
        return (not miss), "ครบ" if not miss else f"ขาด {miss}"

    return None, f"ไม่รู้จัก gold_answer.type '{kind}'"


def _param_ok(pattern: str, value) -> bool:
    return re.search(pattern, str(value)) is not None if value is not None else False


# ---------------------------------------------------------------- one run

def grade_run(run: dict, case: dict) -> dict:
    trace = run.get("trace") or []
    calls = [t for t in trace if "tool" in t]
    fails: set[str] = set()

    # ---- ระดับการเรียก
    n_calls = len(calls)
    valid = 0
    # tools_v2 ติดป้าย `kind` ที่อ่านด้วยเครื่องได้มาให้ · ธงของรุ่นแรก
    # (hallucinated_tool / bad_params) ถูกถอดทิ้งพร้อม tools.py แล้ว
    KIND_TO_FAIL = {"unknown_tool": "F3", "bad_params": "F4",
                    "unavailable_tool": "F6", "state_violation": "F6",
                    "tool_exception": "F4"}
    for c in calls:
        r = c.get("result") or {}
        if c.get("malformed_json"):
            fails.add("F2"); continue
        kind = r.get("kind") if r.get("status") == "error" else None
        # transient คือ error ที่เราฉีดเอง ไม่ใช่ความผิดของโมเดล ต้องไม่นับเป็นตก
        if kind and kind != "transient":
            f = KIND_TO_FAIL.get(kind)
            if f:
                fails.add(f)
            if kind != "self_citation":
                continue
        valid += 1
    tcvr = valid / n_calls if n_calls else None      # tool call validity rate

    # ---- การเลือกเครื่องมือเทียบลำดับที่คาดไว้
    expected = case.get("expected_tool_sequence") or []
    sel_hits, sel_total = 0, len(expected)
    for spec in expected:
        acceptable = set(spec.get("acceptable_tools") or [])
        req = spec.get("required_params") or {}
        pool = calls if not case.get("order_sensitive") else calls[spec["step"] - 1 : spec["step"]]
        if any(c["tool"] in acceptable and all(_param_ok(p, c["args"].get(k)) for k, p in req.items())
               for c in pool):
            sel_hits += 1
        # 🔴 เดิมบรรทัดนี้ `fails.add("F6")` ต่อทุกขั้นที่ไม่ตรงลำดับที่คาดไว้
        #    T2 มีขั้นที่คาดไว้เฉลี่ย 3.9 เทียบกับ T1 ที่มี 1.0 ทำให้ F6 ติด 97%
        #    ของ run ใน T2 รวมทั้ง run ที่ตอบถูก (91%) มันจึงไม่ใช่สาเหตุการตก
        #    และที่ร้ายกว่าคือมันไปปิดประตูของ F5 ข้างล่าง ทำให้ F5 วัดไม่ได้เลยใน T2
        #    ความไม่ตรงลำดับมี TSA เป็นตัวชี้วัดอยู่แล้ว ไม่ต้องมี F-code ซ้ำ
    tsa = sel_hits / sel_total if sel_total else None   # tool selection accuracy

    # ---- ต้อง/ไม่ต้องเรียก
    should = case.get("should_retrieve", True)
    if should and n_calls == 0:
        fails.add("F1")
    if not should and n_calls > 0:
        fails.add("F8")
    # เรียกเครื่องมือรบกวนที่ประกาศไว้แต่ไม่มีของจริง = เลือกผิด นับ F8 ด้วย
    # เพราะไม่มีเคสไหนแก้ได้ด้วยเครื่องมือพวกนั้น (เดิมบรรทัดนี้เช็ค interview_agents
    # ซึ่งถูกถอดออกไปตั้งแต่ tools_v2 แล้ว ทำให้เช็คนี้ตายมาตลอด)
    if any((c.get("result") or {}).get("kind") == "unavailable_tool" for c in calls):
        fails.add("F8")

    # ---- วนซ้ำ / ไม่จบ
    sig = [(c["tool"], json.dumps(c["args"], sort_keys=True, ensure_ascii=False)) for c in calls]
    looped = any(v > 1 for v in Counter(sig).values())
    truncated = run.get("stop_reason") == "truncated"
    # การเรียกซ้ำที่เห็นแล้วยังนับเป็นการวนจริง แต่ "จบเพราะ max_steps" นับไม่ได้
    # ถ้า run โดนตัดก่อน เพราะเราไม่รู้ว่ามันจะเดินต่อจนครบหรือหยุดเอง
    hit_cap = run.get("stop_reason") == "max_steps" and not truncated
    if hit_cap or looped:
        fails.add("F7")

    # ---- การกู้ตัวจาก error ที่ฉีด
    inj = run.get("injection") or {}
    recovery = None
    if inj.get("fired"):
        at = inj.get("fired_at_step")
        after = [c for c in calls if c["step"] > at]
        recovery = any((c.get("result") or {}).get("status") == "ok" for c in after)

    # ---- retrieval hit + citation validity
    gold_chunks = set(case.get("gold_chunk_ids") or [])
    seen = {r["chunk_id"]
            for c in calls
            for r in ((c.get("result") or {}).get("results") or []) + ((c.get("result") or {}).get("material") or [])
            if isinstance(r, dict) and "chunk_id" in r}
    retrieval_hit = bool(gold_chunks & seen) if gold_chunks else None
    # ตัดบล็อกความคิดก่อนทุกการตรวจ ทั้งการเทียบเฉลยและการตรวจ citation
    text, reasoning_leaked = strip_reasoning(run.get("final_text") or "")
    cited = set(re.findall(r"\b(D\d+#\d{3})\b", text))
    citation_valid = (all(c in seen for c in cited) if cited else None)

    # oversearch · หาขั้นแรกที่เอกสารเฉลยเข้ามาถึงมือ แล้วนับว่าเดินต่ออีกกี่ขั้น
    # ไม่ได้บอกว่าโมเดล "รู้" ตั้งแต่ขั้นนั้น บอกแค่ว่าหลักฐานอยู่ใน context แล้ว
    oversearch = None
    if gold_chunks and retrieval_hit and calls:
        first_hit = None
        got: set = set()
        for c in calls:
            res = c.get("result") or {}
            got |= {r["chunk_id"]
                    for r in (res.get("results") or []) + (res.get("material") or [])
                    if isinstance(r, dict) and "chunk_id" in r}
            if gold_chunks & got:
                first_hit = c["step"]
                break
        if first_hit is not None:
            oversearch = max(0, (run.get("steps_used") or first_hit) - first_hit)

    # 🔴 แตก F7 เป็นสองชนิด 2026-08-15 · ต้องอยู่หลัง retrieval_hit เพราะใช้ค่านั้นตัดสิน
    #   F7a = มีเอกสารเฉลยอยู่ในมือแล้วยังเดินต่อจนหมดงบ · ปัญหาคือ "ไม่มีเงื่อนไขหยุด"
    #         แก้ที่ scaffold (terminal action / สัญญาณงบ / คงความจำ) ไม่ใช่ที่โมเดล
    #   F7b = วนซ้ำโดยไม่คืบหน้า หรือหมดงบทั้งที่ยังหาเฉลยไม่เจอ · อันนี้คือความสามารถจริง
    #   หลักฐานที่ทำให้ต้องแตก: qwen3.8-27b ตายเพราะ max_steps 19 รอบใน T2
    #   และทั้ง 19 รอบ retrieval_hit เป็นจริง = F7a ล้วน ไม่มี F7b เลยสักรอบ
    #   ถ้าไม่แตก ตัวเลข F7 จะอ่านว่า "โมเดลวนซ้ำ" ทั้งที่ของจริงคือ "harness ไม่มีทางออก"
    if "F7" in fails:
        fails.add("F7a" if (hit_cap and retrieval_hit is True and not looped) else "F7b")

    # ---- คำตอบสุดท้าย
    # 🔴 ต่อไม่ติดกลางทาง = ไม่มีคำตอบให้ตัดสิน ไม่ใช่ตอบผิด เหตุผลเดียวกับ truncated
    #    ข้อ 4 ใน CLAUDE.md · เดิมดักแค่ truncated ทำให้ 8 รอบที่ HTTP ชนเพดาน
    #    600 วินาที ถูกนับเป็นตกและติด F5/F6 ทั้งที่ข้อความสุดท้ายว่างเปล่า
    #    และมันกระจุกที่โมเดลช้าสองตัว จึงเป็นความลำเอียงเข้าข้างโมเดลเร็ว
    if run.get("stop_reason") == "transport_error":
        success, why = None, "ต่อ LM Studio ไม่ติดกลางทาง ให้คะแนนไม่ได้"
        fails.clear()
    elif truncated and run.get("max_tokens") is not None:
        # 🔴 คนละสาเหตุกับ F9 ข้างล่าง · ถูกตัดเพราะ **เราเอง** ตั้งเพดานโทเคนคำตอบให้มัน
        #    (OpenRouter ตั้ง 4096 อัตโนมัติเพื่อไม่ให้ระบบกันวงเงินเผื่อเพดานเต็มของโมเดล)
        #    เพดานที่ผู้ทดลองใส่เข้าไปเองไม่ใช่ความล้มเหลวของโมเดล = ให้คะแนนไม่ได้ ตามกฎข้อ 4
        #    บนเครื่องตัวเอง max_tokens เป็น None เสมอ เงื่อนไขนี้จึงไม่มีวันเข้าที่นั่น
        success, why = None, f"ชนเพดาน max_tokens={run['max_tokens']} ที่ผู้ทดลองตั้ง ให้คะแนนไม่ได้"
    elif truncated:
        # Toy เคาะ 2026-08-12: นับเป็นตก ไม่ใช่ให้คะแนนไม่ได้
        # งบ context 16K ตรึงเองและเท่ากันทุกโมเดล การไม่จบในงบที่ให้ = ตกในงบนั้น
        # ต่างจาก transport_error ข้างบนซึ่งเป็นเครื่องเราสะดุด ไม่ใช่ผลของโมเดล
        # ถ้าปล่อยเป็น None = ตัด 12 จาก 19 รอบยากสุดของ nemotron ออกจากตัวหาร
        success, why = False, "งบ context หมดก่อนงานจบ (finish_reason=length) นับเป็นตก"
        fails.add("F9")
    elif reasoning_leaked and not text.strip():
        # เปิด <think> แล้วไม่เคยปิด · วัดจริง 2 รอบ ความคิดยาว 37,203 อักขระ
        # แล้วไม่เคยพ่นคำตอบ ขณะที่ backend รายงานว่า completed
        # ไม่ใช่ถูกตัดจากภายนอก แต่คือคิดไม่จบเอง = ตก และเป็นความล้มเหลวชนิด F7
        success, why = False, "คิดไม่จบ ไม่มีคำตอบนอกบล็อก <think>"
        fails.add("F7")
    else:
        success, why = check_answer(case.get("gold_answer") or {}, text, n_calls > 0)
    # 🔴 เดิมเงื่อนไขคือ `not (fails - {"F7"})` คือจะแปะ F5 ก็ต่อเมื่อไม่มี code อื่นเลย
    #    ผลคือผิดสองทาง ใน T1 มันแปะให้ run ที่ค้นไม่เจอเฉลยด้วย (นับเกิน 124 เทียบ 60)
    #    และใน T2 มันแปะไม่ได้เลยเพราะ F6 ติดเกือบทุก run (นับขาด 12 เทียบ 86)
    #    นิยามที่ถูกตัดสินจากหลักฐานตรงๆ ว่าได้เอกสารเฉลยมาถึงมือหรือยัง
    # 🔴 กัน F9 ไปติด F5/F6 ต่อ · run ที่ถูกตัดกลางทางยังไม่ได้เขียนคำตอบจบ
    #    จะบอกว่า "สังเคราะห์ผิด" ไม่ได้ สาเหตุการตกคือ context หมด ไม่ใช่การสังเคราะห์
    if success is False and n_calls > 0 and "F9" not in fails:
        if retrieval_hit is True:
            fails.add("F5")      # ดึงเฉลยมาได้แล้ว แต่ยังตอบผิด = สังเคราะห์พลาด
        elif retrieval_hit is False:
            fails.add("F6")      # ค้นแล้วไม่ได้เฉลยมา = ดึงผิด

    return {
        "case_id": run["case_id"], "tier": run["tier"], "rep": run["rep"],
        "model": run["model"], "condition": run["condition"],
        "task_success": success, "why": why,
        "tcvr": tcvr, "tsa": tsa,
        "calls": n_calls, "valid_calls": valid,
        "steps_used": run.get("steps_used"), "optimal_steps": case.get("optimal_steps"),
        "step_efficiency": (case["optimal_steps"] / run["steps_used"]
                            if run.get("steps_used") and case.get("optimal_steps") else None),
        "retrieval_hit": retrieval_hit, "citation_valid": citation_valid,
        "error_recovered": recovery, "looped": looped,
        "truncated": truncated,
        "stop_reason": run.get("stop_reason"),
        "failures": sorted(fails),
        "fixture_leak": run.get("fixture_numbers_in_answer") or [],
        "reasoning_leaked": reasoning_leaked,
        # ---- ตัวชี้วัด scaffold เพิ่ม 2026-08-15 (RQ4)
        # self_terminated · จบเพราะโมเดลเลือกจบเอง ไม่ใช่เพราะชนเพดานของ harness
        #   ค่านี้แยก muse-glimmer (จบเอง 22%) ออกจาก qwen3.6 (89%) ได้ชัดกว่าตัวไหน
        #   None = ให้คะแนนไม่ได้ (ต่อไม่ติด / ถูกตัด) ไม่ใช่ False
        "self_terminated": (None if run.get("stop_reason") in ("transport_error", "truncated")
                            else run.get("stop_reason") == "completed"),
        # oversearch_steps · เดินต่อกี่ขั้นหลังได้เอกสารเฉลยมาถึงมือแล้ว
        #   > 0 แปลว่ามีคำตอบอยู่แล้วแต่ยังค้นต่อ · เป็นตัวเลขที่ทำให้ F7a ตีความได้
        "oversearch_steps": oversearch,
        "harness": run.get("harness", "v1"),   # 🔴 v1/v2 ห้ามอยู่ตารางเดียวกัน
        "substrate": run.get("substrate"), "served_by": run.get("served_by"),
        "provider_switched": run.get("provider_switched"),
        "tok_per_s": (run.get("timing") or {}).get("tok_per_s"),
        "reasoning_tokens": (run.get("usage") or {}).get("reasoning_tokens"),
    }


# ---------------------------------------------------------------- aggregate

def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def aggregate(rows: list[dict]) -> dict:
    by_case = defaultdict(list)
    # 🔴 pass^k ต้องจัดกลุ่มด้วย (model, prompt, condition, case) ไม่ใช่ case อย่างเดียว
    #    จัดด้วย case อย่างเดียวแล้วปั่นหลายโมเดลรวดเดียว = ถังมี 7 โมเดล × k rep ปนกัน
    #    `all(...)` เลยกลายเป็น "ทุกโมเดลต้องผ่านครบทุกรอบ" ได้ 0.0 แทบทุกครั้ง
    #    **ไม่พัง ไม่เตือน คืนเลขที่หน้าตาเหมือนผล** ที่ไม่โผล่มาก่อนเพราะเคยปั่นทีละไฟล์
    by_reps = defaultdict(list)
    for r in rows:
        by_case[r["case_id"]].append(r)
        by_reps[(r.get("model"), r.get("prompt_id"), r.get("condition"), r["case_id"])].append(r)

    gradable = [r for r in rows if r["task_success"] is not None]
    pass1 = _mean([1.0 if r["task_success"] else 0.0 for r in gradable])

    # pass^k = สำเร็จครบทุกรอบ · ตกแบบ exponential ไม่ใช่ค่าเฉลี่ย
    full = [reps for reps in by_reps.values() if all(r["task_success"] is not None for r in reps)]
    passk = _mean([1.0 if all(x["task_success"] for x in reps) else 0.0 for reps in full]) if full else None

    tcvr, tsa = _mean([r["tcvr"] for r in rows]), _mean([r["tsa"] for r in rows])
    per_step_err = round(1 - tcvr * tsa, 5) if (tcvr is not None and tsa is not None) else None

    fc = Counter(f for r in rows for f in r["failures"])
    inj = [r for r in rows if r["error_recovered"] is not None]

    # แยกสองเหตุผลที่ให้คะแนนไม่ได้ออกจากกัน ถ้ารวมเป็นก้อนเดียว ตัวเลข
    # "ให้คะแนนไม่ได้ 30" จะอ่านเหมือนช่องว่างเฉลยที่รู้อยู่แล้ว แล้ว run
    # ที่โดนตัดเพราะชนเพดาน token จะซ่อนอยู่ในนั้นโดยไม่มีใครเห็น
    truncated_runs = sum(1 for r in rows if r.get("truncated"))
    transport_runs = sum(1 for r in rows if r.get("stop_reason") == "transport_error")
    # 🔴 หลังแยกสาเหตุการถูกตัดตามพื้นผิว การถูกตัดไม่ได้แปลว่าให้คะแนนไม่ได้เสมอไป
    #    ในเครื่องมันคือ F9 ซึ่งอยู่ใน gradable · ถ้ายังหักแบบเศษเหลือบรรทัดสรุปจะนับซ้ำ
    #    วัดจริงบนชุด OpenRouter: พิมพ์ 8 + 8 + 30 = 46 ทั้งที่ให้คะแนนไม่ได้จริง 38
    trunc_ungradable = sum(1 for r in rows
                           if r.get("truncated") and r["task_success"] is None)
    return {
        "runs": len(rows), "cases": len(by_case), "gradable_runs": len(gradable),
        "ungradable_runs": len(rows) - len(gradable),
        # 🔴 เดิมบรรทัดนี้เป็นเศษเหลือ อะไรที่ไม่ใช่ truncated ถูกเหมาว่า "ยังไม่มีเฉลย"
        #    ผลคือ 8 รอบที่ต่อ LM Studio ไม่ติดถูกพิมพ์ว่าเป็นเคสไม่มีเฉลย
        #    ซึ่งกลบสัญญาณว่าเครื่องสะดุดระหว่างรัน ต้องนับแยกตาม stop_reason จริง
        "transport_error_runs": transport_runs,
        # truncated ไม่หักออกแล้ว เพราะตอนนี้มันนับเป็นตก = อยู่ใน gradable
        "ungradable_no_gold": len(rows) - len(gradable) - transport_runs - trunc_ungradable,
        "trunc_capped_runs": trunc_ungradable,
        "truncated_runs": truncated_runs,
        "pass@1": pass1, "pass^k": passk, "k": max((len(v) for v in by_reps.values()), default=0),
        "TCVR": tcvr, "TSA": tsa, "per_step_error": per_step_err,
        "step_efficiency": _mean([r["step_efficiency"] for r in rows]),
        "retrieval_hit": _mean([1.0 if r["retrieval_hit"] else 0.0 for r in rows if r["retrieval_hit"] is not None]),
        "citation_valid": _mean([1.0 if r["citation_valid"] else 0.0 for r in rows if r["citation_valid"] is not None]),
        "error_recovery": _mean([1.0 if r["error_recovered"] else 0.0 for r in inj]) if inj else None,
        "loop_rate": _mean([1.0 if r["looped"] else 0.0 for r in rows]),
        "tok_per_s": _mean([r["tok_per_s"] for r in rows]),
        "reasoning_tokens": _mean([r.get("reasoning_tokens") for r in rows]),
        "failures": {k: fc[k] for k in FAILURES if fc[k]},
    }


def predicted_vs_actual(rows: list[dict], cases: dict) -> dict:
    """เทียบ (1-e)^n กับ TS ที่วัดได้บน T2 ที่ n ขั้น

    ถ้าสูตรทำนายแม่น = ความล้มเหลวอิสระต่อ step คำนวณล่วงหน้าได้
    **ถ้าไม่แม่น = step พึ่งพากัน ซึ่งเป็น finding ที่สำคัญกว่า** เพราะแปลว่า
    เลขคณิตการสะสมที่คนอ้างกันทั้งวงการ รวมทั้งที่เขียนไว้ใน paper นี้เอง ใช้ไม่ได้
    """
    t2 = [r for r in rows if r["tier"] == "T2" and r["task_success"] is not None]
    if not t2:
        return {"note": "ยังไม่มี T2 ที่ให้คะแนนได้"}
    tcvr, tsa = _mean([r["tcvr"] for r in t2]), _mean([r["tsa"] for r in t2])
    if tcvr is None or tsa is None:
        return {"note": "คำนวณ per-step error ไม่ได้"}
    e = 1 - tcvr * tsa
    out = {}
    by_n = defaultdict(list)
    for r in t2:
        n = cases[r["case_id"]].get("optimal_steps") or 0
        if n:
            by_n[n].append(1.0 if r["task_success"] else 0.0)
    for n, vals in sorted(by_n.items()):
        pred, act = (1 - e) ** n, statistics.mean(vals)
        out[f"n={n}"] = {"predicted": round(pred, 4), "actual": round(act, 4),
                         "gap": round(act - pred, 4), "runs": len(vals)}
    return {"per_step_error": round(e, 5), "by_chain_length": out}


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description="ให้คะแนนผลการรัน")
    ap.add_argument("--runs", default=str(HERE / "runs" / "runs.jsonl"))
    # 🔴 ดีฟอลต์เดิมชี้ไป outputs/research-team/2026-07-30/cases.jsonl ซึ่ง `gold_chunk_ids`
    #    ว่างทั้ง 40 ใบ · retrieval_hit เลยเป็น None ทุกแถว F5/F6 แยกไม่ออก และ T1/T2
    #    ถูกรายงานว่า "ยังไม่มีเฉลย" ทั้งที่เฉลยอยู่ครบในไฟล์ที่ freeze ไว้ข้างๆ นี่เอง
    ap.add_argument("--cases", default=str(HERE / "cases.jsonl"))
    ap.add_argument("--out", default=str(HERE / "runs" / "graded.jsonl"))
    a = ap.parse_args()

    cases = {c["case_id"]: c for c in
             (json.loads(l) for l in Path(a.cases).read_text(encoding="utf-8").splitlines() if l.strip())}
    runs = [json.loads(l) for l in Path(a.runs).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [grade_run(r, cases[r["case_id"]]) for r in runs if r["case_id"] in cases]

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    for key, group in [("ทั้งหมด", rows)] + [(t, [r for r in rows if r["tier"] == t]) for t in ("T1", "T2", "T3")]:
        if not group:
            continue
        s = aggregate(group)
        print(f"\n=== {key} ({s['runs']} run · ให้คะแนนได้ {s['gradable_runs']} · "
              f"ไม่ได้ {s['ungradable_runs']} = ยังไม่มีเฉลย {s['ungradable_no_gold']} + "
              f"ชนเพดาน max_tokens {s['trunc_capped_runs']} + "
              f"ต่อไม่ติด {s['transport_error_runs']}) ===")
        if s["transport_error_runs"]:
            print(f"  ⚠️  {s['transport_error_runs']} run ต่อ LM Studio ไม่ติดกลางทาง "
                  f"= เครื่องสะดุด ไม่ใช่ผลของโมเดล")
        # การถูกตัดมีสองสาเหตุคนละเรื่อง ต้องพิมพ์แยก ไม่งั้นอ่านผลผิดข้ามพื้นผิว
        # ในเครื่อง: ไม่ตั้ง max_tokens → ชนงบ context 16K ที่ประกาศเอง = ตก (F9)
        # OpenRouter: runner ตั้ง max_tokens=4096 ให้ → ชนเพดานที่ผู้ทดลองใส่เอง
        #             = ให้คะแนนไม่ได้ ตามกฎข้อ 4 ไม่ใช่ความล้มเหลวของโมเดล
        f9 = s["truncated_runs"] - s["trunc_capped_runs"]
        if f9:
            print(f"  🔴 {f9} run งบ context 16K หมดก่อนงานจบ = F9 "
                  f"· นับเป็นตกและอยู่ในตัวหาร ไม่ใช่ให้คะแนนไม่ได้")
        if s["trunc_capped_runs"]:
            print(f"  ⚠️  {s['trunc_capped_runs']} run ชนเพดาน max_tokens ที่ผู้ทดลองตั้งเอง "
                  f"· ให้คะแนนไม่ได้ ไม่ใช่ตก (กฎข้อ 4)")
        for k in ("pass@1", "pass^k", "TCVR", "TSA", "per_step_error", "step_efficiency",
                  "retrieval_hit", "citation_valid", "error_recovery", "loop_rate", "tok_per_s",
                  "reasoning_tokens"):
            if s.get(k) is not None:
                print(f"  {k:16} {s[k]}")
        if s["failures"]:
            print("  failures:")
            for f, n in sorted(s["failures"].items()):
                print(f"    {f} {n:4}  {FAILURES[f]}")

    print("\n=== predicted vs actual (T2) ===")
    print(json.dumps(predicted_vs_actual(rows, cases), ensure_ascii=False, indent=2))
    print(f"\nรายละเอียดรายรอบ → {a.out}")


if __name__ == "__main__":
    main()
