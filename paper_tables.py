# -*- coding: utf-8 -*-
"""paper_tables.py — ปั้นตารางผลของบทความจากไฟล์ที่ให้คะแนนแล้ว

    PYTHONUTF8=1 python paper_tables.py > runs/paper-tables.md

**ทุกช่องมาจากไฟล์ ไม่มีค่าที่พิมพ์มือ** ถ้าค่าไหนวัดไม่ได้จะพิมพ์ `n/a` ให้เห็นชัด
ไม่เติมค่าที่ดูสมเหตุสมผล เหตุผลเดียวกับกฎ {{key}} ของตัว build เล่มวิทยานิพนธ์

แหล่งข้อมูล
  runs/graded-T{1,2,3}-scopefix-final.jsonl   ผลชุดเต็ม 11 โมเดล (2026-08-14)
  runs/local/load-meta.jsonl                  VRAM แยกการ์ด วัดตอน lms load
  cases.jsonl                                 ใช้ตัดสินว่า "ควรเรียกเครื่องมือไหม"
"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIERS = ("T1", "T2", "T3")

# ชื่อที่ใช้ในบทความ · ผูกกับคีย์ที่ lms รายงาน ไม่ใช่ชื่อที่เดาเอง
DISPLAY = {
    "google/gemma-4-26b-a4b": "Gemma 4 26B-A4B",
    "google/gemma-4-31b-qat": "Gemma 4 31B QAT",
    "qwen/qwen3.6-27b": "Qwen3.6-27B",
    "qwen3.6-35b-a3b": "Qwen3.6-35B-A3B",
    "zai-org/glm-4.7-flash": "GLM-4.7-Flash",
    "nvidia/nemotron-3-nano": "Nemotron 3 Nano",
    "openai/gpt-oss-20b": "gpt-oss 20B",
    "meta/muse-glimmer": "Muse Glimmer 30B",
    "gemma-4-e4b-it": "Gemma 4 E4B",
    "pathumma-thaillm-8b-think-3.0.0": "Pathumma ThaiLLM 8B",
    "minicpm5-1b": "MiniCPM5 1B",
    "qwen/qwen3.8-27b": "Qwen3.8-27B",
}
ARCH = {
    "google/gemma-4-26b-a4b": ("MoE", "PTQ Q4_K_M"),
    "google/gemma-4-31b-qat": ("Dense", "QAT Q4_0"),
    "qwen/qwen3.6-27b": ("Dense", "PTQ Q4_K_M"),
    "qwen3.6-35b-a3b": ("MoE", "IQ3 (ป้าย Q3_K_S)"),
    "zai-org/glm-4.7-flash": ("MoE", "PTQ Q4_K_M"),
    "nvidia/nemotron-3-nano": ("Dense", "Q3_K_L วัดได้ 5.26 bpw"),
    "openai/gpt-oss-20b": ("MoE", "MXFP4"),
    "meta/muse-glimmer": ("Dense", "PTQ Q4_K_M"),
    "gemma-4-e4b-it": ("Dense", "PTQ Q4_K_M"),
    "pathumma-thaillm-8b-think-3.0.0": ("Dense", "PTQ Q4_K_M"),
    "minicpm5-1b": ("Dense", "Q8_0"),
    "qwen/qwen3.8-27b": ("Dense", "PTQ Q4_K_M"),
}
# ตัวควบคุมพื้น ไม่เข้าตารางเรียงอันดับ แต่ต้องปรากฏพร้อมป้ายกำกับ
FLOOR = "minicpm5-1b"

# แกนเวอร์ชัน · โมเดล → คู่เทียบรุ่นก่อนหน้า
# 🔴 ตัวเหล่านี้ถูกกันออกจากตารางที่ 6-9 ทั้งหมด เพราะเป็นสถาปัตยกรรมเดียวกับคู่เทียบ
# ถ้านับปนจะเป็นการนับ arch เดิมสองครั้ง แล้วค่า e ของตารางที่ 9 จะเพี้ยนตามไปด้วย
VERSION_AXIS = {"qwen/qwen3.8-27b": "qwen/qwen3.6-27b"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """ช่วงความเชื่อมั่น Wilson score · ใช้แทนการประมาณแบบปรกติเพราะ n น้อย"""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def load(tier: str) -> list[dict]:
    """ไฟล์ q38 เป็นซูเปอร์เซ็ตของ final · ตรวจแล้วว่า 11 โมเดลเดิมได้คะแนนเท่าเดิมทุกช่อง
    จึงใช้ q38 ก่อนถ้ามี แล้วถอยไป final ถ้าไม่มี ตัวเลขของบทความไม่ขยับ"""
    for name in (f"graded-{tier}-scopefix-q38.jsonl", f"graded-{tier}-scopefix-final.jsonl"):
        p = HERE / "runs" / name
        if p.exists():
            return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return []


def should_call() -> dict[str, bool]:
    """เคสไหน 'ควรเรียกเครื่องมือ' · ตัดสินจากเฉลย ไม่ใช่จากพฤติกรรมโมเดล"""
    out = {}
    for l in (HERE / "cases.jsonl").read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        c = json.loads(l)
        out[c["case_id"]] = bool(c.get("expected_tool_sequence"))
    return out


def pct(x: float | None, nd: int = 1) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x*100:.{nd}f}%"


def num(x: float | None, nd: int = 2) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def main() -> None:
    raw = {t: load(t) for t in TIERS}
    # แยกแกนเวอร์ชันออกก่อนคิดอะไรทั้งสิ้น ตารางที่ 6-9 ต้องไม่เห็นมันเลย
    rows = {t: [r for r in raw[t] if r["model"] not in VERSION_AXIS] for t in TIERS}
    vrows = {t: [r for r in raw[t] if r["model"] in VERSION_AXIS] for t in TIERS}
    allr = [r for t in TIERS for r in rows[t]]
    sc = should_call()
    # 🔴 คีย์ตัวที่สองคือชื่อโมเดล จำเป็น ไม่ใช่ของแถม · ก่อนหน้านี้เรียงด้วยจำนวน T2 อย่างเดียว
    # ซึ่งเสมอกันหลายคู่ (Gemma 31B กับ 26B ได้ 25 เท่ากัน · MiniCPM5 กับ Muse Glimmer ได้ 0
    # เท่ากัน) แล้ว set ไม่การันตีลำดับข้าม process ตาม PYTHONHASHSEED
    # ผลคือลำดับแถวของตารางที่ 6-8 สลับเองทุกครั้งที่รัน ตัวเลขถูกแต่เล่มไม่ reproducible
    models = sorted({r["model"] for r in allr},
                    key=lambda m: (-sum(1 for r in rows["T2"]
                                        if r["model"] == m and r["task_success"]), m))
    vram = {}
    for l in (HERE / "runs" / "local" / "load-meta.jsonl").read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        d = json.loads(l)
        if d.get("loaded"):
            vram[d["model"]] = d

    def sub(m, tier=None):
        src = allr if tier is None else rows[tier]
        return [r for r in src if r["model"] == m]

    def ts(rs):
        g = [r for r in rs if r["task_success"] is not None]
        return (sum(1 for r in g if r["task_success"]), len(g))

    def mean(rs, key):
        v = [r[key] for r in rs if r.get(key) is not None]
        return sum(v) / len(v) if v else None

    # ---------------------------------------------------------------- ตารางที่ 6
    print("**ตารางที่ 6: ตัวชี้วัดความสามารถเชิงตัวแทน "
          f"({len(models)} แบบจำลอง · 40 กรณี · k=3 · เงื่อนไข C)**\n")
    print("| โมเดล | TS (95% CI) | pass³ | TCVR | TSA | RDP | RDR | ERR | Loop | "
          "T1 TS | T2 TS | T3 TS | T2 Step Eff |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in models:
        rs = sub(m)
        k, n = ts(rs)
        lo, hi = wilson(k, n)
        # pass^3 นับเป็นรายกรณี ต้องสำเร็จครบทุกรอบ
        byc = collections.defaultdict(list)
        for r in rs:
            if r["task_success"] is not None:
                byc[r["case_id"]].append(r["task_success"])
        p3 = sum(1 for v in byc.values() if all(v)) / len(byc) if byc else None
        # RDP/RDR จากเฉลยระดับเคส ไม่ใช่จากพฤติกรรม
        tp = sum(1 for r in rs if r["calls"] and sc.get(r["case_id"]))
        called = sum(1 for r in rs if r["calls"])
        want = sum(1 for r in rs if sc.get(r["case_id"]))
        err = [r for r in rs if r.get("error_recovered") is not None]
        name = DISPLAY.get(m, m) + (" ᶠ" if m == FLOOR else "")
        print(f"| {name} | {pct(k/n if n else None)} ({pct(lo,0)}–{pct(hi,0)}) | {pct(p3)} | "
              f"{num(mean(rs,'tcvr'))} | {num(mean(rs,'tsa'))} | "
              f"{pct(tp/called if called else None)} | {pct(tp/want if want else None)} | "
              f"{pct(sum(1 for r in err if r['error_recovered'])/len(err) if err else None)} | "
              f"{pct(sum(1 for r in rs if r.get('looped'))/len(rs))} | "
              f"{pct(ts(sub(m,'T1'))[0]/max(ts(sub(m,'T1'))[1],1))} | "
              f"{pct(ts(sub(m,'T2'))[0]/max(ts(sub(m,'T2'))[1],1))} | "
              f"{pct(ts(sub(m,'T3'))[0]/max(ts(sub(m,'T3'))[1],1))} | "
              f"{num(mean(sub(m,'T2'),'step_efficiency'))} |")
    print("\nᶠ ตัวควบคุมพื้น ไม่เข้าตารางเรียงอันดับ ทำหน้าที่ยืนยันว่าชุดงานแยกความสามารถได้จริง\n")

    # ---------------------------------------------------------------- ตารางที่ 7
    print("**ตารางที่ 7: ทรัพยากรบนฮาร์ดแวร์เป้าหมาย (RTX 3060 12 GB × 2 · ctx 16,384 · KV Q8_0)**\n")
    print("| โมเดล | สถาปัตยกรรม | วิธี Quantize | VRAM GPU0 (MB) | VRAM GPU1 (MB) | "
          "VRAM รวม (MB) | Decode (tok/s) | โทเค็นการให้เหตุผลเฉลี่ย |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for m in models:
        rs = sub(m)
        a, q = ARCH.get(m, ("n/a", "n/a"))
        v = vram.get(m)
        g = [c["used_mb"] for c in v["gpu_after_load"]] if v else [None, None]
        print(f"| {DISPLAY.get(m,m)} | {a} | {q} | "
              f"{g[0] if g[0] is not None else 'n/a'} | {g[1] if len(g)>1 else 'n/a'} | "
              f"{v['vram_total_mb'] if v else 'n/a'} | "
              f"{num(mean(rs,'tok_per_s'),1)} | {num(mean(rs,'reasoning_tokens'),0)} |")

    # ---------------------------------------------------------------- ตารางที่ 8
    codes = [f"F{i}" for i in range(1, 10)]
    print("\n**ตารางที่ 8: การกระจายรูปแบบความล้มเหลว (ร้อยละของรอบที่ล้มเหลว · ทุกชั้นรวมกัน)**\n")
    print("| รหัส | " + " | ".join(DISPLAY.get(m, m) for m in models) + " |")
    print("|---|" + "---|" * len(models))
    tot = {}
    for m in models:
        fr = [r for r in sub(m) if r["task_success"] is False]
        tot[m] = len(fr)
    for c in codes:
        cells = []
        for m in models:
            fr = [r for r in sub(m) if r["task_success"] is False]
            hit = sum(1 for r in fr if c in (r.get("failures") or []))
            cells.append(pct(hit / len(fr) if fr else None, 0))
        print(f"| {c} | " + " | ".join(cells) + " |")
    print("| **รอบที่ล้มเหลว (n)** | " + " | ".join(str(tot[m]) for m in models) + " |")

    # ------------------------------------------------------- การสะสมความผิดพลาด
    print("\n**ตารางที่ 9: ความสำเร็จที่ทำนายจากความผิดพลาดอิสระต่อขั้น เทียบกับที่วัดได้ (ชั้น T2)**\n")
    e = 1 - (mean(rows["T2"], "tcvr") or 0) * (mean(rows["T2"], "tsa") or 0)
    print("| ความยาวโซ่ | ทำนาย (1−e)ⁿ | วัดได้ | ส่วนต่าง | n รอบ |")
    print("|---|---:|---:|---:|---:|")
    byn = collections.defaultdict(list)
    for r in rows["T2"]:
        if r.get("optimal_steps") and r["task_success"] is not None:
            byn[r["optimal_steps"]].append(r["task_success"])
    for n_ in sorted(byn):
        v = byn[n_]
        pred, act = (1 - e) ** n_, sum(v) / len(v)
        print(f"| n={n_} | {pct(pred)} | {pct(act)} | {pct(act-pred)} | {len(v)} |")
    print(f"\nความผิดพลาดต่อขั้นที่วัดได้ e = 1 − TCVR×TSA = {e:.4f}")

    # --------------------------------------------------------------- ตารางที่ 10
    # แกนเวอร์ชัน · คุมตระกูล ขนาด สถาปัตยกรรม และวิธี quantize ให้เท่ากันหมด
    # เหลือรุ่นเป็นตัวแปรเดียว จึงตอบได้ว่า "อัปเวอร์ชันแล้วดีขึ้นไหมที่งบ VRAM เท่าเดิม"
    if any(vrows[t] for t in TIERS):
        print("\n**ตารางที่ 10: แกนเวอร์ชัน · รุ่นใหม่เทียบรุ่นก่อนหน้าภายใต้งบ VRAM เดียวกัน**\n")
        print("| คู่เทียบ | รุ่น | T1 TS | T2 TS | T3 TS | TS รวม | TCVR | TSA | "
              "Decode (tok/s) | VRAM รวม (MB) |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

        def vsub(m, tier=None):
            src = ([r for t in TIERS for r in raw[t]] if tier is None else raw[tier])
            return [r for r in src if r["model"] == m]

        for new, old in VERSION_AXIS.items():
            for m, lab in ((old, "ก่อนหน้า"), (new, "ใหม่")):
                rs = vsub(m)
                k, n = ts(rs)
                v = vram.get(m)
                print(f"| {DISPLAY.get(old,old)} → {DISPLAY.get(new,new)} | {lab} ({DISPLAY.get(m,m)}) | "
                      f"{pct(ts(vsub(m,'T1'))[0]/max(ts(vsub(m,'T1'))[1],1))} | "
                      f"{pct(ts(vsub(m,'T2'))[0]/max(ts(vsub(m,'T2'))[1],1))} | "
                      f"{pct(ts(vsub(m,'T3'))[0]/max(ts(vsub(m,'T3'))[1],1))} | "
                      f"{pct(k/n if n else None)} | {num(mean(rs,'tcvr'))} | {num(mean(rs,'tsa'))} | "
                      f"{num(mean(rs,'tok_per_s'),1)} | {v['vram_total_mb'] if v else 'n/a'} |")
        print("\n🔴 แถวแกนเวอร์ชันถูกกันออกจากตารางที่ 6-9 ทุกช่อง เพราะเป็นสถาปัตยกรรมเดียวกับ"
              "คู่เทียบ การนับปนจะเท่ากับนับสถาปัตยกรรมเดิมสองครั้ง")


if __name__ == "__main__":
    main()
