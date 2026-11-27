# -*- coding: utf-8 -*-
"""paper_v2_numbers.py — ตัวเลขทุกตัวของ paper 1 ฉบับเรียบง่าย (v2)

    PYTHONUTF8=1 python paper_v2_numbers.py      → runs/paper-v2-numbers.json

อ่านไฟล์ให้คะแนนชุดเดียวกับ paper_tables.py แต่คิดใหม่ทั้งหมดจากแถวดิบ
ไม่ลอกตัวเลขจากเล่มเดิม ข้อต่างจากฉบับเดิมที่ตั้งใจ:

- สาเหตุความล้มเหลว **หนึ่งรอบหนึ่งสาเหตุหลัก** (เรียงลำดับความสำคัญ) ผลรวมจึงเป็น 100%
  ฉบับเดิมเป็น multi-label คอลัมน์รวมเกิน 100% และอ่านยาก
- ไม่มีค่า e = 1 − TCVR×TSA และไม่มีตาราง (1−e)ⁿ เพราะนิยามนั้นใช้ไม่ได้
- รอบที่การเชื่อมต่อหลุด (transport_error) ไม่อยู่ในตัวหาร และนับแยกไว้ให้เห็น
"""
from __future__ import annotations

import collections
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
TIERS = ("T1", "T2", "T3")

NAME = {
    "google/gemma-4-26b-a4b": "Gemma 4 26B-A4B",
    "google/gemma-4-31b-qat": "Gemma 4 31B",
    "qwen/qwen3.6-27b": "Qwen3.6-27B",
    "qwen3.6-35b-a3b": "Qwen3.6-35B-A3B",
    "zai-org/glm-4.7-flash": "GLM-4.7-Flash",
    "nvidia/nemotron-3-nano": "Nemotron 3 Nano",
    "openai/gpt-oss-20b": "gpt-oss-20B",
    "meta/muse-glimmer": "Muse Glimmer 30B",
    "gemma-4-e4b-it": "Gemma 4 E4B",
    "pathumma-thaillm-8b-think-3.0.0": "Pathumma 8B",
    "minicpm5-1b": "MiniCPM5 1B",
}
# สถาปัตยกรรม · ฉบับเดิมเขียน Nemotron เป็น Dense ซึ่งผิด มันเป็น hybrid MoE
ARCH = {
    "google/gemma-4-26b-a4b": ("MoE", "Q4_K_M"),
    "google/gemma-4-31b-qat": ("Dense", "QAT Q4_0"),
    "qwen/qwen3.6-27b": ("Dense", "Q4_K_M"),
    "qwen3.6-35b-a3b": ("MoE", "IQ3 (3.55 bpw)"),
    "zai-org/glm-4.7-flash": ("MoE", "Q4_K_M"),
    "nvidia/nemotron-3-nano": ("Hybrid MoE", "Q3_K_L (5.26 bpw)"),
    "openai/gpt-oss-20b": ("MoE", "MXFP4"),
    "meta/muse-glimmer": ("Dense", "Q4_K_M"),
    "gemma-4-e4b-it": ("Dense", "Q4_K_M"),
    "pathumma-thaillm-8b-think-3.0.0": ("Dense", "Q4_K_M"),
    "minicpm5-1b": ("Dense", "Q8_0"),
}
FLOOR = "minicpm5-1b"

# ตารางความเร็วตามทฤษฎี · เฉพาะห้าอันดับแรก
# bpw วัดจากหัวไฟล์ (QUANT-PARITY-2026-08-19.md) · พารามิเตอร์ที่ทำงานต่อโทเค็นมาจากชื่อรุ่น/การ์ดของผู้พัฒนา
# แบนด์วิดท์ RTX 3060 = 360 GB/s (15 Gbps × 192 บิต) · layer split อ่านทีละการ์ดตามลำดับชั้น จึงใช้ค่าการ์ดเดียว
BW_GBS = 360.0
ACTIVE_B = {
    "qwen/qwen3.6-27b": 27.0, "google/gemma-4-31b-qat": 31.0,
    "google/gemma-4-26b-a4b": 4.0, "qwen3.6-35b-a3b": 3.0, "zai-org/glm-4.7-flash": 3.0,
}
BPW = {
    "qwen/qwen3.6-27b": 4.92, "google/gemma-4-31b-qat": 4.60,
    "google/gemma-4-26b-a4b": 5.33, "qwen3.6-35b-a3b": 3.55, "zai-org/glm-4.7-flash": 4.84,
}

# สาเหตุหลักของรอบที่ตก · ตัวแรกที่เจอชนะ
CAUSES = [
    ("not_finished", {"F7", "F7a", "F7b", "F9"}),
    ("bad_call", {"F1", "F2", "F3", "F4"}),
    ("wrong_retrieval", {"F6"}),
    ("wrong_synthesis", {"F5"}),
    ("unneeded_call", {"F8"}),
]


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def binom_two_sided(b: int, c: int) -> float:
    """McNemar แบบทวินามตรง"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main() -> None:
    rows = []
    for t in TIERS:
        with open(RUNS / f"graded-{t}-scopefix-final.jsonl", encoding="utf-8") as f:
            rows += [json.loads(x) for x in f if x.strip()]
    assert len(rows) == 1320, len(rows)

    meta = collections.defaultdict(list)
    per_gpu = collections.defaultdict(lambda: ([], []))
    with open(RUNS / "local" / "load-meta.jsonl", encoding="utf-8") as f:
        for x in f:
            if x.strip():
                m = json.loads(x)
                if m.get("loaded") and m.get("vram_total_mb"):
                    meta[m["model"]].append(m["vram_total_mb"])
                    g = m.get("gpu_after_load") or []
                    if len(g) == 2:
                        per_gpu[m["model"]][0].append(g[0]["used_mb"])
                        per_gpu[m["model"]][1].append(g[1]["used_mb"])

    # การยุติงานของชั้น T2 · ไฟล์ให้คะแนนซ้ำที่มี self_terminated / oversearch_steps / F7a-F7b
    # ค่า task_success ตรงกับไฟล์ final ทุกแถว (ตรวจแล้ว 648/648) · Qwen3.8 ไม่อยู่ในชุดนี้ของ paper
    term = collections.defaultdict(list)
    with open(RUNS / "graded-T2-rq4.jsonl", encoding="utf-8") as f:
        for x in f:
            if x.strip():
                r = json.loads(x)
                if r["model"] in NAME:
                    term[r["model"]].append(r)

    out = {"n_runs": len(rows), "models": {}}
    out["transport_errors"] = sum(r["stop_reason"] == "transport_error" for r in rows)
    out["scored_runs"] = sum(r["task_success"] is not None for r in rows)

    for m in NAME:
        rs = [r for r in rows if r["model"] == m]
        sc = [r for r in rs if r["task_success"] is not None]
        k = sum(r["task_success"] for r in sc)
        lo, hi = wilson(k, len(sc))
        tier = {}
        for t in TIERS:
            st = [r for r in sc if r["tier"] == t]
            tier[t] = sum(r["task_success"] for r in st) / len(st)
        fails = [r for r in sc if r["task_success"] is False]
        cause = collections.Counter()
        for r in fails:
            fs = set(r.get("failures") or [])
            for name, codes in CAUSES:
                if fs & codes:
                    cause[name] += 1
                    break
            else:
                cause["other"] += 1
        tps = [r["tok_per_s"] for r in rs if r.get("tok_per_s")]
        calls = [r for r in sc if r["calls"]]
        # pass^3 · กรณีที่สำเร็จครบทั้งสามรอบ นับเฉพาะกรณีที่ให้คะแนนได้ครบสามรอบ
        bycase = collections.defaultdict(list)
        for r in sc:
            bycase[r["case_id"]].append(r["task_success"])
        full = [v for v in bycase.values() if len(v) == 3]
        pass3 = sum(all(v) for v in full) / len(full)
        tr = term[m]
        st = [r["self_terminated"] for r in tr if r.get("self_terminated") is not None]
        ov = [r["oversearch_steps"] for r in tr if r.get("oversearch_steps") is not None]
        rt = [r["reasoning_tokens"] for r in sc if r.get("reasoning_tokens") is not None]
        g0, g1 = per_gpu[m]
        bytier = {}
        for t in TIERS:
            ft = [r for r in fails if r["tier"] == t]
            ct = collections.Counter()
            for r in ft:
                fs = set(r.get("failures") or [])
                for name, codes in CAUSES:
                    if fs & codes:
                        ct[name] += 1
                        break
                else:
                    ct["other"] += 1
            bytier[t] = {"failed": len(ft), **ct}
        out["models"][m] = {
            "name": NAME[m],
            "arch": ARCH[m][0],
            "quant": ARCH[m][1],
            "floor": m == FLOOR,
            "scored": len(sc),
            "success": k / len(sc),
            "ci": [lo, hi],
            "tier": tier,
            "tcvr": statistics.mean(r["tcvr"] for r in calls if r["tcvr"] is not None),
            "decode_tps": statistics.median(tps) if tps else None,
            "vram_gb": statistics.median(meta[m]) / 1024 if meta.get(m) else None,
            "hit_step_limit": sum(r["stop_reason"] == "max_steps" for r in sc) / len(sc),
            "failed": len(fails),
            "cause": {c: cause[c] / len(fails) for c in [x for x, _ in CAUSES] + ["other"]},
            "transport_errors": sum(r["stop_reason"] == "transport_error" for r in rs),
            "pass3": pass3,
            "pass3_cases": len(full),
            "parse_ok": sum("F2" not in (r.get("failures") or []) for r in sc) / len(sc),
            "reasoning_tokens": statistics.mean(rt) if rt else None,
            "gpu0_gb": statistics.median(g0) / 1024 if g0 else None,
            "gpu1_gb": statistics.median(g1) / 1024 if g1 else None,
            "t2_self_term": sum(st) / len(st) if st else None,
            "t2_self_term_n": len(st),
            "t2_oversearch": statistics.mean(ov) if ov else None,
            "t2_f7a": sum("F7a" in (r.get("failures") or []) for r in tr),
            "t2_f7b": sum("F7b" in (r.get("failures") or []) for r in tr),
            "cause_by_tier": bytier,
        }

    ranked = sorted((m for m in NAME if m != FLOOR),
                    key=lambda m: -out["models"][m]["success"])
    top = ranked[:5]
    out["ranking"] = ranked
    out["top5"] = top

    # McNemar ทุกคู่ในห้าอันดับต้น จับคู่ด้วย (case, rep) · Holm
    idx = {(r["model"], r["case_id"], r["rep"]): r["task_success"] for r in rows}
    keys = sorted({(r["case_id"], r["rep"]) for r in rows})
    pairs = []
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            a, b = top[i], top[j]
            w = l = n = 0
            for c, rep in keys:
                x, y = idx.get((a, c, rep)), idx.get((b, c, rep))
                if x is None or y is None:
                    continue
                n += 1
                w += x and not y
                l += y and not x
            pairs.append({"a": a, "b": b, "a_only": w, "b_only": l, "n": n,
                          "p": binom_two_sided(w, l)})
    pairs.sort(key=lambda p: p["p"])
    mx = 0.0
    for i, p in enumerate(pairs):
        mx = max(mx, min(1.0, p["p"] * (len(pairs) - i)))
        p["p_holm"] = mx
    out["top5_pairs"] = pairs
    out["top5_min_p_holm"] = min(p["p_holm"] for p in pairs)

    tm = [out["models"][m] for m in top]
    out["top5_success_range"] = [min(x["success"] for x in tm), max(x["success"] for x in tm)]
    out["top5_tps_range"] = [min(x["decode_tps"] for x in tm), max(x["decode_tps"] for x in tm)]

    dst = RUNS / "paper-v2-numbers.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_tables(out)
    for m in ranked + [FLOOR]:
        x = out["models"][m]
        c = x["cause"]
        print(f"{x['name']:18} TS {x['success']:.3f} [{x['ci'][0]:.2f},{x['ci'][1]:.2f}] "
              f"T1 {x['tier']['T1']:.2f} T2 {x['tier']['T2']:.2f} T3 {x['tier']['T3']:.2f} "
              f"tcvr {x['tcvr']:.2f} tps {x['decode_tps']:.1f} vram {x['vram_gb'] or 0:.1f} "
              f"step-lim {x['hit_step_limit']:.2f} | fail {x['failed']} "
              + " ".join(f"{k[:6]} {v:.2f}" for k, v in c.items()))
    print("top5", [NAME[m] for m in top], "min p_holm", round(out["top5_min_p_holm"], 3))
    print("top5 success", out["top5_success_range"], "tps", out["top5_tps_range"])
    print("transport", out["transport_errors"], "scored", out["scored_runs"])
    for p in pairs:
        print(f"  {NAME[p['a']]} vs {NAME[p['b']]} {p['a_only']}/{p['b_only']} n={p['n']} "
              f"p={p['p']:.3f} holm={p['p_holm']:.3f}")


def write_tables(out: dict) -> None:
    """ตารางผลของฉบับ v2 เป็น markdown พร้อมวางลงเล่ม · ทุกช่องมาจาก out"""
    order = out["ranking"] + [FLOOR]
    M = out["models"]
    pct = lambda x: f"{100 * x:.1f}"
    fl = lambda x: " ᶠ" if x["floor"] else ""
    L = []
    L.append("**ตาราง: แบบจำลองที่ทดสอบ หน่วยความจำ ความเร็ว และโทเค็นการให้เหตุผล**\n")
    L.append("| แบบจำลอง | สถาปัตยกรรม | ระดับการบีบอัด | หน่วยความจำ (GB) | ความเร็ว (โทเค็น/วินาที) | โทเค็นการให้เหตุผลเฉลี่ยต่อรอบ |")
    L.append("|---|---|---|---:|---:|---:|")
    for m in order:
        x = M[m]
        # Pathumma: LM Studio ไม่แยกโทเค็นการให้เหตุผลของมันออกมา ค่า 0 จึงไม่ใช่ "ไม่ได้คิด"
        rt = "–ᵇ" if m.startswith("pathumma") else f"{x['reasoning_tokens']:,.0f}"
        L.append(f"| {x['name']}{fl(x)} | {x['arch']} | {x['quant']} | "
                 f"{x['vram_gb']:.1f} | {x['decode_tps']:.1f} | {rt} |")
    L.append("")
    L.append("**ตาราง: ความเร็วสูงสุดตามทฤษฎีเทียบกับที่วัดได้ (ห้าอันดับแรก)**\n")
    L.append("| แบบจำลอง | พารามิเตอร์ที่ใช้ต่อโทเค็น (พันล้าน) | บิตต่อน้ำหนัก | ข้อมูลที่อ่านต่อโทเค็น (GB) | เพดานตามทฤษฎี (โทเค็น/วินาที) | วัดได้ | ร้อยละของเพดาน |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for m in out["top5"]:
        gb = ACTIVE_B[m] * BPW[m] / 8
        ceil = BW_GBS / gb
        x = M[m]
        L.append(f"| {x['name']} | {ACTIVE_B[m]:.0f} | {BPW[m]:.2f} | {gb:.2f} | {ceil:.0f} | "
                 f"{x['decode_tps']:.1f} | {100 * x['decode_tps'] / ceil:.0f} |")
    L.append("")
    L.append("**ตาราง: อัตราความสำเร็จ (%) แยกตามชั้นงาน เรียงจากมากไปน้อย**\n")
    L.append("| แบบจำลอง | รวม (95% CI) | T1 | T2 | T3 | pass³ | การเรียกถูกรูปแบบ |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    for m in order:
        x = M[m]
        L.append(f"| {x['name']}{fl(x)} | {pct(x['success'])} "
                 f"({100 * x['ci'][0]:.0f}–{100 * x['ci'][1]:.0f}) | {pct(x['tier']['T1'])} | "
                 f"{pct(x['tier']['T2'])} | {pct(x['tier']['T3'])} | {pct(x['pass3'])} | {x['tcvr']:.2f} |")
    L.append("")
    L.append("**ตาราง: การเปรียบเทียบรายคู่ของห้าอันดับแรก (McNemar แบบทวินามตรง ปรับด้วย Holm)**\n")
    L.append("| คู่เปรียบเทียบ | สำเร็จเฉพาะตัวแรก | สำเร็จเฉพาะตัวหลัง | คู่ที่ใช้ได้ | p | p ที่ปรับแล้ว |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for p in out["top5_pairs"]:
        L.append(f"| {M[p['a']]['name']} เทียบ {M[p['b']]['name']} | {p['a_only']} | {p['b_only']} | "
                 f"{p['n']} | {p['p']:.3f} | {p['p_holm']:.3f} |")
    L.append("")
    L.append("**ตาราง: การยุติงานในชั้น T2**\n")
    L.append("| แบบจำลอง | ยุติงานเอง (%) | ขั้นที่ค้นต่อหลังได้ข้อมูลเฉลยแล้ว (เฉลี่ย) | หมดขั้นทั้งที่ได้เฉลยแล้ว (รอบ) | หมดขั้นโดยยังไม่ได้เฉลย (รอบ) |")
    L.append("|---|---:|---:|---:|---:|")
    for m in sorted(order, key=lambda m: -M[m]["t2_self_term"]):
        x = M[m]
        ov = "–" if x["t2_oversearch"] is None else f"{x['t2_oversearch']:.2f}"
        L.append(f"| {x['name']}{fl(x)} | {pct(x['t2_self_term'])} | {ov} | {x['t2_f7a']} | {x['t2_f7b']} |")
    L.append("")
    L.append("**ตาราง (ภาคผนวก): หน่วยความจำแยกตามการ์ด (GB)**\n")
    L.append("| แบบจำลอง | การ์ดที่ 1 | การ์ดที่ 2 | รวม |")
    L.append("|---|---:|---:|---:|")
    for m in order:
        x = M[m]
        L.append(f"| {x['name']}{fl(x)} | {x['gpu0_gb']:.1f} | {x['gpu1_gb']:.1f} | {x['vram_gb']:.1f} |")
    L.append("")
    L.append("**ตาราง (ภาคผนวก): สาเหตุหลักของความล้มเหลวของห้าอันดับแรก แยกตามชั้นงาน (จำนวนรอบ)**\n")
    keys = ["not_finished", "bad_call", "wrong_retrieval", "wrong_synthesis", "unneeded_call"]
    L.append("| ชั้น | ทำงานไม่จบ | เรียกผิดรูปแบบ | ดึงข้อมูลผิด | สรุปคำตอบผิด | เรียกโดยไม่จำเป็น | รวม |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for t in TIERS:
        agg = collections.Counter()
        for m in out["top5"]:
            agg.update(M[m]["cause_by_tier"][t])
        L.append(f"| {t} | " + " | ".join(str(agg[k]) for k in keys) + f" | {agg['failed']} |")
    L.append("")
    L.append("**ตารางที่ 5: สาเหตุหลักของรอบที่ล้มเหลว (% ของรอบที่ล้มเหลวของแต่ละแบบจำลอง)**\n")
    L.append("| แบบจำลอง | ทำงานไม่จบ | เรียกผิดรูปแบบ | ดึงข้อมูลผิด | สรุปคำตอบผิด | เรียกโดยไม่จำเป็น | อื่น ๆ | รอบที่ล้มเหลว |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in order:
        x, c = M[m], M[m]["cause"]
        L.append(f"| {x['name']}{' ᶠ' if x['floor'] else ''} | "
                 + " | ".join(f"{100 * c[k]:.0f}" for k in
                              ("not_finished", "bad_call", "wrong_retrieval",
                               "wrong_synthesis", "unneeded_call", "other"))
                 + f" | {x['failed']} |")
    (RUNS / "paper-v2-tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
