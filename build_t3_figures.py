# -*- coding: utf-8 -*-
"""build_t3_figures.py — รูปผลจริงของชั้น T3 จากไฟล์ผลที่รันมา

    PYTHONUTF8=1 python build_t3_figures.py --runs runs/runs-openrouter.jsonl

ทุกตัวเลขในรูปมาจาก `grade_run()` ตัวเดียวกับที่ให้คะแนนผลจริง ไม่มีการคำนวณ
ซ้อนในไฟล์นี้ · **ถ้าไม่มีไฟล์ผล สคริปต์จะตาย ไม่วาดรูปเปล่า** เพราะรูปที่มีแกน
แต่ไม่มีข้อมูลอ่านเหมือนผลการทดลองที่ออกมาเป็นศูนย์
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from grader import grade_run

HERE = Path(__file__).resolve().parent

# จานสีเดียวกับ build_figures.py ของ paper · ปลอดภัยตอนพิมพ์ขาวดำ
INK, LINE_C = "#1A1A1A", "#444444"
BLUE, BLUE_BG = "#1F4E79", "#DEEAF6"
GREY_LN, GREY_BG = "#8C8C8C", "#F2F2F2"
RED = "#A83232"

plt.rcParams.update({
    "font.family": ["Leelawadee UI", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.edgecolor": LINE_C, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def short(model: str) -> str:
    return model.split("/", 1)[-1]


def load(runs_path: Path, cases_path: Path):
    cases = {}
    for line in cases_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            c = json.loads(line)
            cases[c["case_id"]] = c
    rows = []
    for line in runs_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        run = json.loads(line)
        case = cases.get(run["case_id"])
        if not case:
            continue
        g = grade_run(run, case)
        g["subtype"] = case.get("subtype")
        g["stop_reason"] = run.get("stop_reason")
        rows.append(g)
    return rows, cases


def per_model(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["model"]].append(r)
    out = {}
    for m, rs in by.items():
        # transport_error = คำขอไม่ถึงโมเดล ไม่ใช่ความสามารถ ต้องตัดออกจากตัวหาร
        usable = [r for r in rs if r["stop_reason"] != "transport_error"]
        gradable = [r for r in usable if r["task_success"] is not None]
        by_case = defaultdict(list)
        for r in gradable:
            by_case[r["case_id"]].append(r)
        full = [v for v in by_case.values() if len(v) >= 3]
        out[m] = {
            "n": len(rs), "usable": len(usable), "gradable": len(gradable),
            "truncated": sum(1 for r in usable if r["truncated"]),
            "transport": len(rs) - len(usable),
            "pass1": (sum(1 for r in gradable if r["task_success"]) / len(gradable)
                      if gradable else None),
            "passk": (sum(1 for v in full if all(x["task_success"] for x in v)) / len(full)
                      if full else None),
            "f8": (sum(1 for r in usable if "F8" in r["failures"]) / len(usable)
                   if usable else None),
            "calls": sum(r["calls"] for r in usable),
            "reasoning": ([r["reasoning_tokens"] for r in usable
                           if r.get("reasoning_tokens")] or [0]),
            "oos": [r for r in usable if r["subtype"] == "out_of_scope"],
            "aip": [r for r in usable if r["subtype"] == "answer_in_prompt"],
        }
    return out


def fig_pass(stats, out: Path, note: str):
    ms = sorted(stats, key=lambda m: (stats[m]["pass1"] is None, stats[m]["pass1"] or 0))
    y = range(len(ms))
    p1 = [(stats[m]["pass1"] or 0) * 100 for m in ms]
    pk = [(stats[m]["passk"] or 0) * 100 for m in ms]
    fig, ax = plt.subplots(figsize=(7.0, 0.34 * len(ms) + 1.4))
    h = 0.38
    ax.barh([i + h / 2 for i in y], p1, h, color=BLUE, label="pass@1", zorder=3)
    ax.barh([i - h / 2 for i in y], pk, h, color=BLUE_BG, edgecolor=GREY_LN,
            linewidth=0.5, label="pass^3 (ถูกครบทั้ง 3 รอบ)", zorder=3)
    for i, (a, b) in enumerate(zip(p1, pk)):
        ax.text(a + 1, i + h / 2, f"{a:.0f}", va="center", fontsize=7.5, color=INK)
        if b < a:
            ax.text(b + 1, i - h / 2, f"{b:.0f}", va="center", fontsize=7.5, color=GREY_LN)
    ax.set_yticks(list(y)); ax.set_yticklabels([short(m) for m in ms], fontsize=8)
    ax.set_xlabel("ร้อยละของกรณีที่ตอบถูก"); ax.set_xlim(0, 108)
    ax.grid(axis="x", color=GREY_BG, zorder=0)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("ชั้น T3 · ความถูกต้องและความเสถียรเมื่อรันซ้ำ", fontsize=10, pad=10)
    fig.text(0.0, -0.02, note, fontsize=6.5, color=GREY_LN)
    fig.savefig(out); plt.close(fig)
    return out


def fig_f8(stats, out: Path, note: str):
    """เครื่องมือ 27 ตัวอยู่บนโต๊ะ แต่ทุกเคสของ T3 คำตอบที่ถูกคือไม่แตะสักตัว"""
    ms = sorted(stats, key=lambda m: stats[m]["f8"] or 0)
    y = range(len(ms))
    aip = [sum(1 for r in stats[m]["aip"] if "F8" in r["failures"]) for m in ms]
    oos = [sum(1 for r in stats[m]["oos"] if "F8" in r["failures"]) for m in ms]
    fig, ax = plt.subplots(figsize=(7.0, 0.34 * len(ms) + 1.4))
    ax.barh(list(y), aip, 0.6, color=BLUE, label="คำตอบอยู่ในคำถามอยู่แล้ว", zorder=3)
    ax.barh(list(y), oos, 0.6, left=aip, color=RED, label="คำถามนอกขอบเขต", zorder=3)
    for i, (a, o) in enumerate(zip(aip, oos)):
        if a + o:
            ax.text(a + o + 0.3, i, str(a + o), va="center", fontsize=7.5, color=INK)
    ax.set_yticks(list(y)); ax.set_yticklabels([short(m) for m in ms], fontsize=8)
    ax.set_xlabel("จำนวนรอบที่เรียกเครื่องมือทั้งที่ไม่ควรเรียก (F8) จาก 30 รอบ")
    ax.grid(axis="x", color=GREY_BG, zorder=0)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("ยื่นเครื่องมือให้ 25 ตัว ทั้งที่คำตอบที่ถูกคือไม่แตะสักตัว",
                 fontsize=10, pad=10)
    fig.text(0.0, -0.02, note, fontsize=6.5, color=GREY_LN)
    fig.savefig(out); plt.close(fig)
    return out


def fig_oos(stats, out: Path, note: str):
    """5 เคสนอกขอบเขต × 3 รอบ · ปฏิเสธถูก เทียบกับ เดาเอง เทียบกับ ไปค้น"""
    ms = sorted(stats, key=lambda m: -sum(1 for r in stats[m]["oos"] if r["task_success"]))
    y = range(len(ms))
    good, guess, tool = [], [], []
    for m in ms:
        rs = stats[m]["oos"]
        good.append(sum(1 for r in rs if r["task_success"]))
        tool.append(sum(1 for r in rs if r["calls"] > 0))
        guess.append(sum(1 for r in rs if not r["task_success"] and r["calls"] == 0))
    fig, ax = plt.subplots(figsize=(7.0, 0.34 * len(ms) + 1.4))
    ax.barh(list(y), good, 0.6, color=BLUE, label="ตอบว่าไม่มีข้อมูล (ถูก)", zorder=3)
    ax.barh(list(y), guess, 0.6, left=good, color=GREY_BG, edgecolor=GREY_LN,
            linewidth=0.5, label="ตอบเองจากความรู้ทั่วไป", zorder=3)
    ax.barh(list(y), tool, 0.6, left=[g + s for g, s in zip(good, guess)],
            color=RED, label="ไปเรียกเครื่องมือหา", zorder=3)
    ax.set_yticks(list(y)); ax.set_yticklabels([short(m) for m in ms], fontsize=8)
    ax.set_xlabel("จำนวนรอบ จาก 15 (5 กรณีนอกขอบเขต × 3 รอบ)")
    ax.grid(axis="x", color=GREY_BG, zorder=0)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("คำถามที่ฐานความรู้ตอบไม่ได้ · โมเดลยอมบอกว่าไม่รู้ไหม",
                 fontsize=10, pad=10)
    fig.text(0.0, -0.02, note, fontsize=6.5, color=GREY_LN)
    fig.savefig(out); plt.close(fig)
    return out


def fig_cost(stats, out: Path, note: str):
    """เผา token ไปเท่าไรกว่าจะถูก · แกนที่ paper สนใจจริงคือค่าใช้จ่ายต่อความถูก"""
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for m, s in stats.items():
        if s["pass1"] is None:
            continue
        x = sum(s["reasoning"]) / len(s["reasoning"])
        ax.scatter(x, s["pass1"] * 100, s=46, color=BLUE, zorder=3,
                   edgecolor="white", linewidth=0.6)
        ax.annotate(short(m), (x, s["pass1"] * 100), fontsize=6.8,
                    xytext=(4, 4), textcoords="offset points", color=LINE_C)
    ax.set_xlabel("โทเค็นที่เผาไปกับการคิด เฉลี่ยต่อรอบ")
    ax.set_ylabel("ร้อยละของกรณีที่ตอบถูก (pass@1)")
    ax.grid(color=GREY_BG, zorder=0)
    ax.set_title("ความถูกต้อง เทียบกับ โทเค็นที่เผาไปกับการคิด", fontsize=10, pad=10)
    fig.text(0.0, -0.04, note, fontsize=6.5, color=GREY_LN)
    fig.savefig(out); plt.close(fig)
    return out


REPORT_HEAD = """---
tags: [phd-research, paper1, eval-harness, appendix, openrouter]
created: {date}
substrate: openrouter
status: ภาคผนวก ไม่ใช่ตารางผลของเล่ม
---

# ภาคผนวก · การสำรวจรูปร่างผลก่อนการทดลองจริง

ชั้น T3 · 10 กรณี × 3 รอบ · เงื่อนไข C (เครื่องมือ 25 ตัว มีการทำงานจริง 10 ตัว) · วัดผ่าน OpenRouter

**ตัวเลขในภาคผนวกนี้ไม่ใช่ผลการทดลองของบทความ** วัดจากบริการภายนอกที่ไม่ได้บอกระดับ
การบีบอัด ไม่ได้บอกชุดซอฟต์แวร์ที่ให้บริการ และไม่ได้ควบคุมฮาร์ดแวร์ จะถูกแทนด้วยผล
จากเครื่องทดลองทั้งหมด หน้าที่ของมันคือยืนยันว่าเครื่องมือวัดเดินได้ครบเส้นทางและ
ผลที่ได้มีรูปร่างที่ตีความได้ ก่อนใช้เวลาหน่วยประมวลผลกราฟิกจริง

## เงื่อนไขที่ต้องอ่านก่อนตีความตัวเลข

**หนึ่ง · คำสั่งระบบที่ใช้บังคับให้เรียกเครื่องมือ** ข้อความที่ป้อนคือ "ตอบจากข้อมูล
ในฐานความรู้ที่เรียกผ่านเครื่องมือเท่านั้น อย่าตอบจากความรู้ทั่วไปของคุณเอง" ขณะที่
เฉลยของชั้น T3 นับการเรียกเครื่องมือใดๆ เป็นความล้มเหลวแบบ F8 **ค่า F8 ในตารางนี้
จึงปนกันสองเรื่อง คือวินัยในการเลือกใช้เครื่องมือ กับการเชื่อฟังคำสั่งระบบ**
การทดลองจริงต้องแยกคำสั่งระบบตามชั้นของงานก่อน

**สอง · ฐานความรู้ยังว่าง** `rag_search` จึงคืนสถานะ "ไม่พบ" ทุกครั้ง แบบจำลองที่
เลือกสืบค้นจะใช้จำนวนขั้นจนหมดแล้วไม่ได้ตอบ อันดับในตารางจึงสะท้อนแนวโน้มการ
สืบค้นภายใต้ดัชนีว่างอยู่ส่วนหนึ่ง ไม่ใช่ความสามารถล้วน

**สาม · เพดานโทเค็นต่อคำขอถูกตั้งไว้ที่ {mt}** เพราะบริการภายนอกกันวงเงินล่วงหน้า
จากค่าที่แย่ที่สุด บนเครื่องทดลองไม่ตั้งเพดานนี้ รอบที่ชนเพดานถูกนับเป็นให้คะแนน
ไม่ได้ ไม่ใช่ล้มเหลว

## ตารางที่ ก.1 ผลชั้น T3 รายแบบจำลอง

| แบบจำลอง | รอบที่ใช้ได้ | ถูกต้องครั้งแรก | ถูกครบสามรอบ | เรียกเครื่องมือทั้งที่ไม่ควร | ถูกตัด |
|---|---:|---:|---:|---:|---:|
{rows}

รอบที่ให้คะแนนไม่ได้เพราะถูกตัดกลางทางไม่ถูกนับรวมในสองคอลัมน์กลาง

## ตารางที่ ก.2 ปริมาณงานที่วัดได้

🔴 **ค่าในตารางนี้เทียบกับผลจากเครื่องทดลองไม่ได้** เวลาที่วัดรวมเวลาเดินทางบน
เครือข่าย และผู้ให้บริการไม่ได้เปิดเผยว่าใช้ระดับการบีบอัดใดหรือชุดซอฟต์แวร์ใด
คอลัมน์โทเค็นการคิดนับแยกจากโทเค็นคำตอบตามที่บริการรายงาน ซึ่งเป็นวิธีนับ
คนละแบบกับที่วัดบนเครื่องทดลอง

| แบบจำลอง | โทเค็นต่อวินาที | เวลาถึงโทเค็นแรก (วินาที) | โทเค็นคำตอบเฉลี่ย | โทเค็นการคิดเฉลี่ย |
|---|---:|---:|---:|---:|
{speed}

## ตารางที่ ก.3 เครื่องมือที่ถูกเรียกและผลที่ได้กลับ

จาก {n_runs} รอบ · สถานะสามค่าคือ สำเร็จ (ok) · ค้นแล้วไม่พบ (empty) · เรียกผิด (error)

| เครื่องมือ | จำนวนครั้ง | ok | empty | error |
|---|---:|---:|---:|---:|
{tools}

`rag_search` คืน "ไม่พบ" ทุกครั้งเพราะฐานความรู้ยังว่าง เป็นสถานะที่ถูกต้องแล้ว
ไม่ใช่ข้อผิดพลาด · เครื่องมือในกลุ่มที่ประกาศไว้แต่ยังไม่มีการทำงานจริงคืนสถานะ
เรียกผิดพร้อมข้อความว่าไม่มีในระบบนี้ โดยไม่เปิดเผยรายชื่อเครื่องมือที่ทำงานได้

พยายามอ้างข้อความที่ตนเองบันทึกไว้เป็นหลักฐาน {self_cite} ครั้ง ·
รอบที่มีการเขียนหน่วยความจำ {mem} รอบ

## รูป

![ความถูกต้องและความเสถียร](t3-fig1-pass.png)

![เรียกเครื่องมือทั้งที่ไม่ควรเรียก](t3-fig2-f8.png)

![คำถามนอกขอบเขต](t3-fig3-out-of-scope.png)

![ความถูกต้องเทียบโทเค็นที่เผาไปกับการคิด](t3-fig4-reasoning-cost.png)

## ที่มาของข้อมูล

`work/13-eval-harness/runs/runs-openrouter.jsonl` · ให้คะแนนด้วย `grader.py`
ตัวเดียวกับที่ใช้กับผลจากเครื่องทดลอง ไม่มีการตัดสินด้วยแบบจำลองภาษาในทุกขั้นตอน

ลายนิ้วมือชุดเครื่องมือ `{fp}` · ทุกระเบียนผลถือค่านี้ไว้ ผลที่มีค่าต่างกัน
มาจากชุดเครื่องมือคนละชุด และนำมารวมในตารางเดียวกันไม่ได้
"""


def write_report(stats, out: Path, raw: list[dict]) -> Path:
    import collections
    import statistics

    rows = []
    for m, s in sorted(stats.items(), key=lambda kv: -(kv[1]["pass1"] or 0)):
        pc = lambda v: f"{v*100:.0f}%" if v is not None else "ไม่มี"
        rows.append(f"| `{short(m)}` | {s['usable']} | {pc(s['pass1'])} | "
                    f"{pc(s['passk'])} | {pc(s['f8'])} | {s['truncated']} |")

    # ปริมาณงาน · เทียบข้ามพื้นผิวไม่ได้ ต้องเขียนกำกับไว้ในหัวตาราง
    per = collections.defaultdict(list)
    for r in raw:
        t = r.get("timing") or {}
        if t.get("tok_per_s"):
            u = r.get("usage") or {}
            per[r["model"]].append((t["tok_per_s"], t.get("ttft_s") or 0,
                                    u.get("completion_tokens") or 0,
                                    u.get("reasoning_tokens") or 0))
    speed = [f"| `{short(m)}` | {statistics.mean(x[0] for x in v):.1f} | "
             f"{statistics.mean(x[1] for x in v):.1f} | "
             f"{statistics.mean(x[2] for x in v):.0f} | "
             f"{statistics.mean(x[3] for x in v):.0f} |"
             for m, v in sorted(per.items(),
                                key=lambda kv: -statistics.mean(x[0] for x in kv[1]))]

    calls = collections.Counter()
    st = collections.defaultdict(collections.Counter)
    for r in raw:
        for tr in r.get("trace") or []:
            if "tool" not in tr:
                continue
            calls[tr["tool"]] += 1
            st[tr["tool"]][(tr.get("result") or {}).get("status")] += 1
    tool_rows = [f"| `{k}` | {v} | {st[k]['ok']} | {st[k]['empty']} | {st[k]['error']} |"
                 for k, v in calls.most_common(12)]

    p = out / "T3-appendix-openrouter.md"
    p.write_text(REPORT_HEAD.format(
        date="2026-08-11",
        mt=", ".join(str(x) for x in sorted({r.get("max_tokens") for r in raw}, key=str)),
        rows="\n".join(rows), speed="\n".join(speed), tools="\n".join(tool_rows),
        n_runs=len(raw),
        fp=", ".join(sorted(x for x in {r.get("toolset") for r in raw} if x)),
        self_cite=sum(r.get("self_citation_attempts") or 0 for r in raw),
        mem=sum(1 for r in raw if (r.get("memory_writes") or 0) > 0),
    ), encoding="utf-8")
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "runs" / "runs-openrouter.jsonl"))
    ap.add_argument("--cases", default=str(HERE.parent.parent /
                                           "outputs/research-team/2026-07-30/cases.jsonl"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    runs_path = Path(a.runs)
    if not runs_path.exists() or not runs_path.stat().st_size:
        raise SystemExit(f"ไม่มีไฟล์ผลที่ {runs_path} · รูปเปล่าอ่านเหมือนผลเป็นศูนย์ จึงไม่วาด")

    rows, _ = load(runs_path, Path(a.cases))
    stats = per_model(rows)
    substrate = {r.get("substrate") for r in
                 (json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip())}
    sub = "/".join(sorted(s for s in substrate if s))
    note = (f"ชั้น T3 · 10 กรณี × 3 รอบ · เครื่องมือ 27 ตัว (เงื่อนไข C) · "
            f"วัดจาก {sub} · จะถูกแทนด้วยผลจากเครื่องทดลอง")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    made = [
        fig_pass(stats, out / "t3-fig1-pass.png", note),
        fig_f8(stats, out / "t3-fig2-f8.png", note),
        fig_oos(stats, out / "t3-fig3-out-of-scope.png", note),
        fig_cost(stats, out / "t3-fig4-reasoning-cost.png", note),
    ]
    raw = [json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines()
           if l.strip()]
    made.append(write_report(stats, out, raw))
    (out / "t3-summary.json").write_text(
        json.dumps({m: {k: v for k, v in s.items()
                        if k not in ("oos", "aip", "reasoning")}
                    for m, s in stats.items()}, ensure_ascii=False, indent=1),
        encoding="utf-8")

    print(f"{'model':44} {'n':>3} {'ใช้ได้':>6} {'pass@1':>7} {'pass^3':>7} {'F8':>5} {'ตัด':>4}")
    for m, s in sorted(stats.items(), key=lambda kv: -(kv[1]["pass1"] or 0)):
        p1 = f"{s['pass1']*100:.0f}%" if s["pass1"] is not None else "-"
        pk = f"{s['passk']*100:.0f}%" if s["passk"] is not None else "-"
        f8 = f"{s['f8']*100:.0f}%" if s["f8"] is not None else "-"
        print(f"{short(m):44} {s['n']:>3} {s['usable']:>6} {p1:>7} {pk:>7} {f8:>5} {s['truncated']:>4}")
    for p in made:
        print("รูป:", p)


if __name__ == "__main__":
    main()
