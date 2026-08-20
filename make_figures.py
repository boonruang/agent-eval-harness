# -*- coding: utf-8 -*-
"""make_figures.py — สร้างรูปสำหรับบทความจากผลจริง ไม่มีตัวเลขที่พิมพ์มือ

    PYTHONUTF8=1 python make_figures.py

ทุกตัวเลขในรูปอ่านจากไฟล์ที่ grader ปั่นออกมา · ถ้าไฟล์ไหนไม่มี รูปนั้นข้าม
พร้อมบอกว่าข้ามเพราะอะไร **ไม่มีการ hardcode ค่าใดทั้งสิ้น** รูปจึงเปลี่ยนตาม
ข้อมูลเสมอ และถ้าข้อมูลยังไม่ครบจะเห็นทันทีว่ารูปหาย ไม่ใช่เห็นเลขเก่าค้าง

รูปแบบตามแนวทาง MDPI: ฟอนต์ 8 pt · กว้าง 8.5 ซม. (คอลัมน์เดียว) หรือ 17 ซม.
(เต็มหน้า) · 600 dpi · บันทึกทั้ง .pdf (เวกเตอร์ ใช้ส่งวารสาร) และ .png (ดูเร็ว)

ฟอนต์ไทยใช้ Leelawadee UI เพราะ matplotlib ต้องการฟอนต์ที่มีสระไทยจริง
ไม่งั้นได้สี่เหลี่ยมทั้งรูป · พาเลตผ่านตัวตรวจ CVD ของ skill dataviz แล้ว
(ΔE ต่ำสุดของคู่ติดกัน 9.1 protan · 22.9 normal)
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "outputs" / "paper-figures" / "2026-08-14"

# ---- พาเลตที่ผ่านตัวตรวจแล้ว (อย่าสลับลำดับ · สีผูกกับสิ่งที่มันหมายถึง ไม่ใช่กับอันดับ)
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8983", "#e3e2dd"

CM = 1 / 2.54


def style() -> None:
    plt.rcParams.update({
        "font.family": ["Leelawadee UI", "Segoe UI", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8, "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "axes.labelcolor": INK2, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "legend.frameon": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def bare(ax, keep=("left",)) -> None:
    """เอาเส้นกรอบที่ไม่ได้ให้ข้อมูลออก · แกนต้องถอยให้ข้อมูลเด่น"""
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(side in keep)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  ✅ {name}.pdf + .png")


# ---------------------------------------------------------------- data

def graded(path: Path) -> list[dict]:
    # 🔴 2026-08-14 ชุดที่ครบ 11 โมเดลอยู่ในไฟล์ลงท้าย -final · ของเดิมเป็นชุดบางส่วน
    #    ถ้ามีตัวเต็มให้ใช้ตัวเต็มเสมอ ไม่งั้นรูปจะขาดโมเดลไปเงียบๆ
    fin = path.with_name(path.stem + "-final" + path.suffix)
    if fin.exists():
        path = fin
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def grade_now(src: Path) -> list[dict]:
    """ปั่นคะแนนไฟล์ที่ยังไม่เคยปั่น · ใช้กับรายขั้นของบันไดซึ่งชื่อโมเดลซ้ำกันหมด"""
    if not src.exists():
        return []
    tmp = HERE / "runs" / "_fig_tmp.jsonl"
    subprocess.run([sys.executable, str(HERE / "grader.py"), "--runs", str(src),
                    "--out", str(tmp)], capture_output=True)
    rows = graded(tmp)
    tmp.unlink(missing_ok=True)
    return rows


def rate(rows: list[dict], model: str | None = None) -> float | None:
    v = [r["task_success"] for r in rows
         if r["task_success"] is not None and (model is None or r["model"] == model)]
    return sum(v) / len(v) if v else None


SHORT = {
    "openai/gpt-oss-20b": "gpt-oss 20B", "google/gemma-4-26b-a4b": "Gemma 4 26B-A4B",
    "zai-org/glm-4.7-flash": "GLM-4.7-Flash", "nvidia/nemotron-3-nano": "Nemotron 3 Nano",
    "qwen3.6-35b-a3b": "Qwen3.6-35B-A3B", "qwen/qwen3.6-27b": "Qwen3.6-27B",
    "google/gemma-4-31b-qat": "Gemma 4 31B QAT", "meta/muse-glimmer": "Muse Glimmer 30B",
    "pathumma-thaillm-8b-think-3.0.0": "Pathumma 8B", "gemma-4-e4b-it": "Gemma 4 E4B",
    "minicpm5-1b": "MiniCPM5 1B",
    # ฝั่งคลาวด์ใช้ชื่อคนละแบบ ต้องแมปกลับให้ตรงคู่
    "openai/gpt-oss-20b__or": "gpt-oss 20B", "google/gemma-4-26b-a4b-it": "Gemma 4 26B-A4B",
    "z-ai/glm-4.7-flash": "GLM-4.7-Flash", "nvidia/nemotron-3-nano-30b-a3b": "Nemotron 3 Nano",
    "qwen/qwen3.6-35b-a3b": "Qwen3.6-35B-A3B", "google/gemma-4-31b-it": "Gemma 4 31B",
    "meta/muse-glimmer-30b": "Muse Glimmer 30B",
}
PAIR = {  # ในเครื่อง → คลาวด์
    "openai/gpt-oss-20b": "openai/gpt-oss-20b",
    "google/gemma-4-26b-a4b": "google/gemma-4-26b-a4b-it",
    "zai-org/glm-4.7-flash": "z-ai/glm-4.7-flash",
    "nvidia/nemotron-3-nano": "nvidia/nemotron-3-nano-30b-a3b",
    "qwen3.6-35b-a3b": "qwen/qwen3.6-35b-a3b",
    "qwen/qwen3.6-27b": "qwen/qwen3.6-27b",
    "google/gemma-4-31b-qat": "google/gemma-4-31b-it",
    "meta/muse-glimmer": "meta/muse-glimmer-30b",
}


# ---------------------------------------------------------------- figures

def fig_ladder() -> None:
    """บันไดความละเอียด · สารของรูปคือ 'เส้นแบน' จึงใช้จุดต่อเส้น ไม่ใช่แท่ง
    แท่งชวนให้อ่านความสูงทีละอัน ส่วนเส้นทำให้ 'ไม่มีความชัน' เห็นได้ในพริบตา"""
    rungs = [("BF16", "gemma31b-ladder-bf16"), ("FP8", "gemma31b-ladder-fp8"),
             ("FP4", "gemma31b-ladder-fp4")]
    series = {}
    for tier, color in (("T1", BLUE), ("T2", ORANGE), ("T3", AQUA)):
        ys = []
        for _, lab in rungs:
            ys.append(rate(grade_now(HERE / "runs" / "or-scopefix" /
                                     f"{lab}__decide__C__{tier}.jsonl")))
        loc = graded(HERE / "runs" / f"graded-{tier}-scopefix.jsonl")
        ys.append(rate(loc, "google/gemma-4-31b-qat"))
        if all(y is not None for y in ys):
            series[tier] = (ys, color)
    if not series:
        print("  ⏭️  ข้ามรูปบันได: ยังไม่มีผลของขั้นใดขั้นหนึ่ง")
        return
    x = list(range(4))
    labels = ["BF16", "FP8", "FP4", "QAT Q4_0\n(ฮาร์ดแวร์เป้าหมาย)"]
    fig, ax = plt.subplots(figsize=(8.5 * CM, 6.2 * CM))
    for tier, (ys, color) in series.items():
        ax.plot(x, ys, "-o", color=color, lw=1.6, ms=5, mec="white", mew=0.8,
                clip_on=False, zorder=3)
        ax.annotate(f"{tier}  {ys[-1]:.3f}", (x[-1], ys[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=color, fontsize=7.5)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.25, 3.9)
    ax.set_ylim(0, 0.85)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("ความสำเร็จของงาน (pass@1)")
    ax.axvspan(2.5, 3.9, color=GRID, alpha=0.45, lw=0, zorder=0)
    ax.text(3.2, 0.80, "วัดบนการ์ดจริง", ha="center", fontsize=7, color=MUTED)
    ax.text(1.0, 0.80, "ผู้ให้บริการภายนอก", ha="center", fontsize=7, color=MUTED)
    bare(ax)
    ax.grid(axis="x", visible=False)
    save(fig, "fig-ladder-precision")


def fig_local_vs_cloud() -> None:
    """คู่ในเครื่องกับคลาวด์ · เป็นข้อมูลจับคู่ จึงใช้ dumbbell ไม่ใช่แท่งคู่
    แท่งคู่บังคับให้ตาไล่ความสูงสองอัน ส่วน dumbbell แสดง 'ส่วนต่าง' เป็นความยาวเส้นตรงๆ"""
    for tier in ("T1", "T3"):
        loc = graded(HERE / "runs" / f"graded-{tier}-scopefix.jsonl")
        orr = graded(HERE / "runs" / f"graded-or-{tier}-pinned.jsonl")
        if not loc or not orr:
            print(f"  ⏭️  ข้ามรูปเทียบ {tier}: ยังไม่มีผลครบสองฝั่ง")
            continue
        rows = []
        for lm, om in PAIR.items():
            a, b = rate(loc, lm), rate(orr, om)
            if a is not None and b is not None:
                rows.append((SHORT.get(lm, lm), a, b))
        rows.sort(key=lambda r: r[2])
        fig, ax = plt.subplots(figsize=(8.5 * CM, 0.72 * len(rows) * CM + 2.1 * CM))
        for i, (name, a, b) in enumerate(rows):
            ax.plot([min(a, b), max(a, b)], [i, i], color=GRID, lw=2.4, solid_capstyle="round",
                    zorder=1)
            # 🔴 คู่ที่ค่าเท่ากันจะซ้อนกันสนิทจนดูเหมือนมีจุดเดียว ซึ่งอ่านผิดได้ว่า
            #    ข้อมูลฝั่งหนึ่งหาย · ให้ฝั่งคลาวด์เป็นวงแหวนกลวง ฝั่งเครื่องเป็นจุดทึบ
            #    ทับกันแล้วยังเห็นทั้งสองชั้น และแยกกันได้ด้วยรูปทรง ไม่ใช่ด้วยสีอย่างเดียว
            ax.plot(b, i, "o", ms=7.5, mfc="white", mec=BLUE, mew=1.6, zorder=3)
            ax.plot(a, i, "o", ms=4.6, color=ORANGE, zorder=4)
            d = a - b
            ax.annotate(f"{d:+.2f}" if abs(d) > 1e-9 else "เท่ากัน", (max(a, b), i), xytext=(9, 0),
                        textcoords="offset points", va="center", fontsize=7,
                        color=INK2 if abs(d) > 1e-9 else MUTED)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.set_xlim(0, 1.12)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xticks([0, .2, .4, .6, .8, 1.0])
        ax.set_xlabel(f"ความสำเร็จของงานชั้น {tier} (pass@1)")
        ax.plot([], [], "o", ms=7.5, mfc="white", mec=BLUE, mew=1.6,
                label="ความละเอียดเต็ม · ผู้ให้บริการภายนอก")
        ax.plot([], [], "o", ms=4.6, color=ORANGE, label="สี่บิต · ฮาร์ดแวร์เป้าหมาย")
        # คำอธิบายอยู่นอกพื้นที่ข้อมูลเสมอ · วางในกรอบแล้วมันไปทับแถวล่างสุด
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1,
                  handletextpad=0.4, borderaxespad=0.1)
        bare(ax, keep=())
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        save(fig, f"fig-local-vs-cloud-{tier}")


def fig_failures() -> None:
    """รูปแบบความล้มเหลว · หนึ่งรอบติดได้หลายรหัส จึงห้ามใช้แท่งซ้อน (รวมแล้วเกิน 100%)
    ใช้แท่งแยกตามรหัส แสดงเป็นสัดส่วนของรอบที่ติดรหัสนั้น"""
    rows = graded(HERE / "runs" / "graded-or-T2-pinned.jsonl")
    if not rows:
        print("  ⏭️  ข้ามรูป failure: ยังไม่มีผล T2")
        return
    codes = ["F5", "F6", "F7", "F8"]
    names = {"F5": "F5 สังเคราะห์ผิด", "F6": "F6 ดึงเอกสารผิด",
             "F7": "F7 ไม่จบ/วนซ้ำ", "F8": "F8 เรียกทั้งที่ไม่ควร"}
    by = defaultdict(list)
    for r in rows:
        by[r["model"]].append(r)
    order = sorted(by, key=lambda m: -sum(1 for r in by[m] if "F7" in r["failures"]) / len(by[m]))
    fig, axes = plt.subplots(1, len(codes), figsize=(17 * CM, 5.4 * CM), sharey=True)
    for ax, code, color in zip(axes, codes, (BLUE, AQUA, ORANGE, YELLOW)):
        vals = [sum(1 for r in by[m] if code in r["failures"]) / len(by[m]) for m in order]
        ax.barh(range(len(order)), vals, color=color, height=0.62, zorder=3)
        for i, v in enumerate(vals):
            if v > 0.02:
                ax.annotate(f"{v*100:.0f}", (v, i), xytext=(3, 0), textcoords="offset points",
                            va="center", fontsize=6.5, color=INK2)
        ax.set_title(names[code], color=INK, pad=6)
        ax.set_xlim(0, 1.05)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        bare(ax, keep=())
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(order)), [SHORT.get(m, m.split("/")[-1]) for m in order])
    axes[0].invert_yaxis()
    fig.supxlabel("สัดส่วนของรอบที่ติดรหัสนั้น (ชั้น T2)", fontsize=8, color=INK2, y=-0.02)
    save(fig, "fig-failure-modes-T2")


def fig_steps() -> None:
    """งบขั้นตอน · สารคือ 'ตัวหนึ่งใช้เกินงบสองเท่า' จึงใช้แท่งเทียบกับเส้นอ้างอิง"""
    rows = graded(HERE / "runs" / "graded-or-T2-pinned.jsonl")
    if not rows:
        print("  ⏭️  ข้ามรูปงบขั้นตอน: ยังไม่มีผล T2")
        return
    by = defaultdict(list)
    for r in rows:
        by[r["model"]].append(r)
    opt = [r["optimal_steps"] for r in rows if r.get("optimal_steps")]
    ref = sum(opt) / len(opt)
    data = sorted(((SHORT.get(m, m.split("/")[-1]),
                    sum(r["steps_used"] or 0 for r in rs) / len(rs)) for m, rs in by.items()),
                  key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(8.5 * CM, 5.6 * CM))
    colors = [ORANGE if v > ref * 2 else BLUE for _, v in data]
    ax.barh(range(len(data)), [v for _, v in data], color=colors, height=0.62, zorder=3)
    for i, (_, v) in enumerate(data):
        ax.annotate(f"{v:.1f}", (v, i), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK2)
    ax.axvline(ref, color=INK2, lw=0.9, ls=(0, (3, 2)), zorder=4)
    ax.annotate(f"ขั้นที่เหมาะที่สุด เฉลี่ย {ref:.1f}", (ref, len(data) - 0.4),
                xytext=(4, 0), textcoords="offset points", fontsize=7, color=INK2)
    ax.set_yticks(range(len(data)), [n for n, _ in data])
    ax.set_xlabel("จำนวนขั้นที่ใช้จริงโดยเฉลี่ย (ชั้น T2)")
    bare(ax, keep=())
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig-steps-vs-optimal-T2")


def fig_hardware() -> None:
    """หน่วยความจำเทียบปริมาณงาน พร้อมเส้นเกณฑ์สองประตู · เป็นข้อมูลสองมิติของสิ่งเดียวกัน
    จึงเป็นแผนภาพกระจาย ไม่ใช่สองแกน y บนกราฟเดียว

    🔴 ต้องรวมทุกชั้นของโมเดลเดียวกันเป็นจุดเดียว · เดิมอ่าน T1 กับ T3 เป็นคนละไฟล์
       แล้ววาดสองจุดต่อโมเดล ซึ่งอ่านผิดได้ว่าเป็นคนละโครงแบบ
    """
    import statistics
    acc = defaultdict(lambda: {"tps": [], "vram": []})
    for f in sorted((HERE / "runs" / "local").glob("*__decide__C__T[123]__scopefix.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            m = SHORT.get(r["model"], r["model"].split("/")[-1])
            tps = (r.get("timing") or {}).get("tok_per_s")
            if tps:
                acc[m]["tps"].append(tps)
            ga = r.get("gpu_after") or []
            if isinstance(ga, list) and ga:
                acc[m]["vram"].append(sum(c.get("mem_used_mb", 0) for c in ga if isinstance(c, dict)))
    rows = [(m, max(v["vram"]) / 1024, statistics.median(v["tps"]))
            for m, v in acc.items() if v["tps"] and v["vram"]]
    if not rows:
        print("  ⏭️  ข้ามรูปฮาร์ดแวร์: ไม่มีค่า VRAM ในระเบียน")
        return
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8.5 * CM, 7.0 * CM))
    # 🔴 กลุ่มล่างขวามีสี่จุดชิดกัน การสลับบน/ล่างอย่างเดียวไม่พอ
    #    จึงวัดกล่องข้อความจริงจาก renderer แล้วไล่ตำแหน่งผู้สมัครจนกว่าจะไม่ทับใคร
    #    ไม่ใช่กะระยะด้วยตา · ถ้าอนาคตเพิ่มโมเดล ป้ายจะจัดตัวเองใหม่
    # เส้นเกณฑ์กับป้ายของมันต้องวาดก่อน แล้วนับเป็นสิ่งกีดขวางด้วย
    # ไม่งั้นป้ายชื่อโมเดลจะไปนั่งทับข้อความ "ประตูที่ 2" อย่างที่เจอรอบก่อน
    ax.axhline(30, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.axvline(22, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    gates = [ax.annotate("ประตูที่ 2 · 30 tok/s", (0.4, 31.5), fontsize=6.5, color=MUTED),
             ax.annotate("ประตูที่ 1 · 22 GB", (22.4, 46), fontsize=6.5, color=MUTED,
                         rotation=90, ha="left", va="center")]
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    boxes = []
    CAND = [(0, 9), (0, -14), (11, 0), (-11, 0), (11, 10), (-11, 10), (11, -11), (-11, -11)]
    for name, gb, tps in rows:
        ok = gb <= 22 and tps >= 30
        ax.plot(gb, tps, "o", ms=7, color=BLUE if ok else ORANGE, mec="white", mew=0.9, zorder=3)
        boxes.append(ax.transData.transform((gb, tps)))
    marks = [(x, y) for x, y in boxes]
    placed = [g.get_window_extent(renderer=rend) for g in gates]
    for name, gb, tps in rows:
        chosen = None
        for dx, dy in CAND:
            ha = "center" if dx == 0 else ("left" if dx > 0 else "right")
            txt = ax.annotate(name, (gb, tps), xytext=(dx, dy), textcoords="offset points",
                              ha=ha, va="center", fontsize=6.5, color=INK2)
            bb = txt.get_window_extent(renderer=rend).expanded(1.16, 1.35)
            hit = any(bb.overlaps(o) for o in placed) or                   any(bb.contains(mx, my) for mx, my in marks)
            if not hit:
                chosen = bb
                break
            txt.remove()
        if chosen is None:   # หมดตัวเลือกจริงๆ วางไว้ด้านบนแล้วยอมรับ
            txt = ax.annotate(name, (gb, tps), xytext=(0, 9), textcoords="offset points",
                              ha="center", va="center", fontsize=6.5, color=INK2)
            chosen = txt.get_window_extent(renderer=rend)
        placed.append(chosen)
    ax.set_xlabel("หน่วยความจำกราฟิกสูงสุดระหว่างรัน (GB รวมสองการ์ด)")
    ax.set_ylabel("ปริมาณงาน มัธยฐาน (tok/s)")
    ax.set_xlim(0, 24.5)
    ax.set_ylim(0, 78)
    bare(ax, keep=("left", "bottom"))
    save(fig, "fig-vram-vs-throughput")


if __name__ == "__main__":
    style()
    print(f"เขียนรูปลง {OUT}")
    fig_ladder()
    fig_local_vs_cloud()
    fig_failures()
    fig_steps()
    fig_hardware()
