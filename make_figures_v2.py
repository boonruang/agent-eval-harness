# -*- coding: utf-8 -*-
"""make_figures_v2.py — รูปผลสามรูปของ paper 1 ฉบับเรียบง่าย

    PYTHONUTF8=1 python paper_v2_numbers.py          # ต้องรันก่อน
    PYTHONUTF8=1 python make_figures_v2.py           # ได้ทั้งไทยและอังกฤษ

อ่านเฉพาะ runs/paper-v2-numbers.json · ไม่มีตัวเลขพิมพ์มือในไฟล์นี้
เขียน PNG 600 dpi (ฝังใน .docx) + PDF/SVG เวกเตอร์ (ส่งวารสาร) ลง
outputs/paper-figures/{วันที่}/v2-{th,en}/

สีมาจากชุดหมวดหมู่ที่ผ่านตัวตรวจ (5 ช่องติดกัน และ 2 ช่องทุกคู่ ผ่านทั้งคนตาปกติและตาบอดสี)
สามสีที่คอนทราสต์ต่ำกว่า 3:1 กับพื้น จึงต้องมีตัวเลขกำกับบนแท่งเสมอ
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = json.loads((HERE / "runs" / "paper-v2-numbers.json").read_text(encoding="utf-8"))
OUT = ROOT / "outputs" / "paper-figures" / datetime.now().strftime("%Y-%m-%d")

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#9a9893", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
FLOOR_C = "#b5b3ad"
BAND = "#f0efec"
W = 5.5          # นิ้ว · คอลัมน์เนื้อหา MDPI 13.9 ซม.

TEXT = {
    "th": {
        "f1_x": "อัตราความสำเร็จ (%) พร้อมช่วงความเชื่อมั่น 95%",
        "band": "ห้าอันดับแรก: ไม่พบความต่างทางสถิติ",
        "floor": "ตัวควบคุม",
        "f2_x": "สัดส่วนของรอบที่ล้มเหลว (%)",
        "causes": ["ทำงานไม่จบ", "เรียกผิดรูปแบบ", "ดึงข้อมูลผิด", "สรุปคำตอบผิด", "เรียกโดยไม่จำเป็น"],
        "f3_x": "ความเร็ว (โทเค็นต่อวินาที)",
        "f3_y": "อัตราความสำเร็จ (%)",
        "arch": {"Dense": "Dense", "MoE": "MoE"},
        "band3": "ช่วงของห้าอันดับแรก",
    },
    "en": {
        "f1_x": "Task success (%) with 95% CI",
        "band": "Top five: no significant difference detected",
        "floor": "floor control",
        "f2_x": "Share of failed runs (%)",
        "causes": ["Did not finish", "Malformed call", "Wrong retrieval", "Wrong synthesis", "Unneeded call"],
        "f3_x": "Decode speed (tokens/s)",
        "f3_y": "Task success (%)",
        "arch": {"Dense": "Dense", "MoE": "MoE"},
        "band3": "Top-five range",
    },
}
CAUSE_KEYS = ["not_finished", "bad_call", "wrong_retrieval", "wrong_synthesis", "unneeded_call"]


def style(lang: str) -> None:
    if lang == "th":
        # ฟอนต์ติดตั้งแบบรายผู้ใช้ ไม่อยู่ใน C:\Windows\Fonts · ต้อง addfont ทั้งตัวปกติและตัวหนา
        fdir = Path(os.environ["LOCALAPPDATA"]) / "Microsoft" / "Windows" / "Fonts"
        for f in ("THSarabunNew.ttf", "THSarabunNew Bold.ttf"):
            font_manager.fontManager.addfont(str(fdir / f))
        family, size = "TH Sarabun New", 13
    else:
        family, size = "Arial", 8.5
    plt.rcParams.update({
        "font.family": family, "font.size": size,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "axes.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK, "xtick.major.width": 0.6,
        "ytick.major.size": 0, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def save(fig, d: Path, name: str) -> list[Path]:
    paths = []
    for ext in ("png", "pdf", "svg"):
        p = d / f"{name}.{ext}"
        fig.savefig(p)
        paths.append(p)
    plt.close(fig)
    return paths


def models_in_order():
    return [DATA["models"][m] for m in DATA["ranking"]] + \
           [x for x in DATA["models"].values() if x["floor"]]


def fig_success(t: dict, d: Path):
    ms = models_in_order()
    n = len(ms)
    fig, ax = plt.subplots(figsize=(W, 0.28 * n + 0.7))
    ax.axhspan(-0.5, 4.5, color=BAND, zorder=0, lw=0)
    # ฝั่งซ้ายของแถบว่าง เพราะช่วงความเชื่อมั่นของกลุ่มบนเริ่มที่ราว 44
    ax.text(1.5, 2, t["band"], ha="left", va="center", color=INK2,
            fontsize=plt.rcParams["font.size"] * 0.9)
    for i, x in enumerate(ms):
        c = FLOOR_C if x["floor"] else SERIES[0]
        lo, hi = 100 * x["ci"][0], 100 * x["ci"][1]
        ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(100 * x["success"], i, s=34, color=c, edgecolor="white", lw=1.2, zorder=3)
        ax.text(hi + 1.5, i, f"{100 * x['success']:.1f}", va="center", color=INK2,
                fontsize=plt.rcParams["font.size"] * 0.9)
    labels = [x["name"] + (f"  ({t['floor']})" if x["floor"] else "") for x in ms]
    ax.set_yticks(range(n), labels)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel(t["f1_x"])
    return save(fig, d, "fig1-success")


def fig_causes(t: dict, d: Path):
    ms = models_in_order()
    n = len(ms)
    fig, ax = plt.subplots(figsize=(W, 0.3 * n + 1.0))
    for i, x in enumerate(ms):
        left = 0.0
        for k, key in enumerate(CAUSE_KEYS):
            v = 100 * x["cause"][key]
            if v <= 0:
                continue
            ax.barh(i, v, left=left, height=0.7, color=SERIES[k], edgecolor="white", lw=1.2)
            if v >= 9:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", color=INK,
                        fontsize=plt.rcParams["font.size"] * 0.85)
            left += v
        # "อื่น ๆ" เป็นสีเทา ไม่กินช่องสีหมวดหมู่
        rest = 100 - left
        if rest > 0.5:
            ax.barh(i, rest, left=left, height=0.7, color=GRID, edgecolor="white", lw=1.2)
    ax.set_yticks(range(n), [x["name"] for x in ms])
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel(t["f2_x"])
    ax.grid(False)
    # matplotlib เติมคำอธิบายทีละคอลัมน์ · สลับลำดับให้อ่านซ้ายไปขวาตามลำดับสีบนแท่ง
    order = [0, 3, 1, 4, 2]
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[k]) for k in order]
    ax.legend(handles, [t["causes"][k] for k in order], ncol=3, loc="lower left", bbox_to_anchor=(0, 1.01),
              frameon=False, handlelength=1.0, columnspacing=1.2, borderaxespad=0)
    return save(fig, d, "fig2-failure-causes")


def fig_speed(t: dict, d: Path):
    ms = models_in_order()
    top = [DATA["models"][m] for m in DATA["top5"]]
    lo = 100 * min(x["success"] for x in top)
    hi = 100 * max(x["success"] for x in top)
    fig, ax = plt.subplots(figsize=(W, 3.4))
    ax.axhspan(lo, hi, color=BAND, lw=0, zorder=0)
    ax.text(74, lo - 1, t["band3"], ha="right", va="top", color=INK2,
            fontsize=plt.rcParams["font.size"] * 0.9)
    # ป้ายชื่อที่ชนกันถ้าวางมุมขวาบนเหมือนกันหมด · ตำแหน่งดูจากรูปที่ render จริง
    nudge = {"Qwen3.6-27B": (7, -4, "left"), "Gemma 4 31B": (-3, 10, "left"),
             "GLM-4.7-Flash": (7, -14, "left"), "Pathumma 8B": (-6, 4, "right"),
             "gpt-oss-20B": (6, -13, "left")}
    ax.grid(True, axis="both")
    seen = set()
    for x in ms:
        arch = "MoE" if "MoE" in x["arch"] else "Dense"
        c = FLOOR_C if x["floor"] else SERIES[0 if arch == "Dense" else 1]
        lab = None if x["floor"] or arch in seen else t["arch"][arch]
        seen.add(arch)
        ax.scatter(x["decode_tps"], 100 * x["success"], s=40, color=c, edgecolor="white",
                   lw=1.2, zorder=3, label=lab, marker="o" if arch == "Dense" else "s")
        dx, dy, ha = nudge.get(x["name"], (5, 3, "left"))
        ax.annotate(x["name"], (x["decode_tps"], 100 * x["success"]), xytext=(dx, dy),
                    textcoords="offset points", color=INK2, ha=ha,
                    fontsize=plt.rcParams["font.size"] * 0.8)
    ax.set_xlim(0, 75)
    ax.set_ylim(0, 70)
    ax.set_xlabel(t["f3_x"])
    ax.set_ylabel(t["f3_y"])
    ax.legend(loc="upper right", frameon=False)
    return save(fig, d, "fig3-speed-vs-success")


METHOD = {
    "th": {
        "in": "ชุดงาน 40 กรณี\n× 11 แบบจำลอง\n× 3 รอบ",
        "loop": "วงจร ReAct\nRTX 3060 × 2 (24 GB)\nบริบท 16,384 โทเค็น",
        "tools": "เครื่องมือ 23 รายการ\nจริง 10 · รบกวน 13\nข้อมูลตรึง",
        "log": "บันทึกการทำงาน\n1,320 รอบ\nให้คะแนนได้ 1,303",
        "grade": "ให้คะแนนด้วยโค้ด\nความสำเร็จ · สาเหตุ\nการยุติงาน · ความเร็ว",
        "call": "เรียก", "ret": "ผล",
    },
    "en": {
        "in": "40 tasks\n× 11 models\n× 3 runs",
        "loop": "ReAct loop\n2 × RTX 3060\n24 GB · 16K context",
        "tools": "23 tools\n10 real · 13 distractor\nfixed data",
        "log": "Run logs\n1,320 runs\n1,303 scored",
        "grade": "Code grading\nsuccess · cause\nstopping · speed",
        "call": "call", "ret": "result",
    },
}


def fig_method(t: dict, d: Path, lang: str):
    from matplotlib.patches import FancyBboxPatch
    s = METHOD[lang]
    # TH Sarabun มีระยะบรรทัดสูงกว่าตัวอักษรละติน ต้องลดขนาดและระยะบรรทัดไม่ให้ล้นกล่อง
    fs = plt.rcParams["font.size"] * (0.74 if lang == "th" else 0.85)
    ls = 1.0 if lang == "th" else 1.3
    fig, ax = plt.subplots(figsize=(W, 2.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")
    ax.grid(False)

    def box(x, y, w, h, text, edge=MUTED, fill="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    lw=1.0, ec=edge, fc=fill))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK,
                fontsize=fs, linespacing=ls)

    def arrow(x0, y0, x1, y1, label=None, dy=1.6):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0, mutation_scale=9))
        if label:
            ax.text((x0 + x1) / 2 + 1.2, (y0 + y1) / 2, label, ha="left", va="center",
                    color=INK2, fontsize=fs * 0.9)

    top_y, h = 26, 18
    box(0.5, top_y, 21, h, s["in"])
    box(26.5, top_y, 22, h, s["loop"], edge=SERIES[0], fill="#eef4fc")
    box(53.5, top_y, 19, h, s["log"])
    box(77, top_y, 22.5, h, s["grade"])
    box(26.5, 1.5, 22, 15, s["tools"])
    arrow(22, top_y + h / 2, 26, top_y + h / 2)
    arrow(49, top_y + h / 2, 53, top_y + h / 2)
    arrow(73, top_y + h / 2, 76.5, top_y + h / 2)
    arrow(33.5, top_y - 0.6, 33.5, 17.2, s["call"])
    arrow(41.5, 17.2, 41.5, top_y - 0.6, s["ret"])
    return save(fig, d, "fig0-method")


def main() -> None:
    for lang in ("th", "en"):
        style(lang)
        d = OUT / f"v2-{lang}"
        d.mkdir(parents=True, exist_ok=True)
        t = TEXT[lang]
        for p in fig_method(t, d, lang):
            if p.suffix == ".png":
                print(p)
        for f in (fig_success, fig_causes, fig_speed):
            for p in f(t, d):
                if p.suffix == ".png":
                    print(p)


if __name__ == "__main__":
    main()
