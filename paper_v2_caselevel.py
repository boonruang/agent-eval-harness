# -*- coding: utf-8 -*-
"""paper_v2_caselevel.py — การเปรียบเทียบห้าอันดับแรกที่ระดับกรณี (เพิ่ม 2026-11-27)

    PYTHONUTF8=1 python paper_v2_caselevel.py   → runs/paper-v2-caselevel.json

เหตุผล: ตารางที่ 8 เดิมจับคู่ทีละรอบ (case, run) ได้ราว 118 คู่ แต่รันที่ temperature 0
และ seed คงที่ สามรอบของกรณีเดียวกันจึงแทบเป็นสำเนากัน การนับเป็นคู่อิสระทำให้ n ใหญ่เกินจริง
(pseudo-replication) ไฟล์นี้วิเคราะห์ที่ระดับกรณี n = 40 สองแบบ:

1. McNemar แบบทวินามตรงบนผลระดับกรณี = สำเร็จเกินครึ่งของรอบที่ให้คะแนนได้
2. ผลต่างอัตราความสำเร็จแบบจับคู่ + ช่วงความเชื่อมั่น 95% ด้วย cluster bootstrap
   สุ่มกรณีแบบใส่คืน 10,000 รอบ (seed 20261127) · ขอบบนของช่วงบอกว่าความต่างขนาดไหน
   ที่ข้อมูลชุดนี้ยังตัดทิ้งไม่ได้

อ่านแถวดิบชุดเดียวกับ paper_v2_numbers.py ไม่มี GPU ไม่รันโมเดลใหม่
"""
from __future__ import annotations

import collections
import json
import random
from pathlib import Path

from paper_v2_numbers import NAME, RUNS, TIERS, binom_two_sided

TOP5 = ["google/gemma-4-26b-a4b", "qwen/qwen3.6-27b", "google/gemma-4-31b-qat",
        "qwen3.6-35b-a3b", "zai-org/glm-4.7-flash"]
B = 10_000
SEED = 20261127


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def main() -> None:
    rows = []
    for t in TIERS:
        with open(RUNS / f"graded-{t}-scopefix-final.jsonl", encoding="utf-8") as f:
            rows += [json.loads(x) for x in f if x.strip()]
    assert len(rows) == 1320, len(rows)

    # case -> mean success over scored runs, per model
    rate: dict[str, dict[str, float]] = {}
    for m in TOP5:
        by = collections.defaultdict(list)
        for r in rows:
            if r["model"] == m and r["task_success"] is not None:
                by[r["case_id"]].append(1.0 if r["task_success"] else 0.0)
        rate[m] = {c: sum(v) / len(v) for c, v in by.items()}

    rng = random.Random(SEED)
    pairs = []
    for i, a in enumerate(TOP5):
        for b in TOP5[i + 1:]:
            cases = sorted(set(rate[a]) & set(rate[b]))
            n = len(cases)
            ma = {c: rate[a][c] > 0.5 for c in cases}
            mb = {c: rate[b][c] > 0.5 for c in cases}
            only_a = sum(ma[c] and not mb[c] for c in cases)
            only_b = sum(mb[c] and not ma[c] for c in cases)
            d = [rate[a][c] - rate[b][c] for c in cases]
            diff = sum(d) / n
            boots = []
            for _ in range(B):
                s = [d[rng.randrange(n)] for _ in range(n)]
                boots.append(sum(s) / n)
            boots.sort()
            lo, hi = boots[int(0.025 * B)], boots[int(0.975 * B) - 1]
            pairs.append({
                "a": NAME[a], "b": NAME[b], "cases": n,
                "only_a": only_a, "only_b": only_b,
                "p": binom_two_sided(only_a, only_b),
                "diff_pts": round(100 * diff, 1),
                "ci_pts": [round(100 * lo, 1), round(100 * hi, 1)],
            })
    for p, adj in zip(pairs, holm([p["p"] for p in pairs])):
        p["p_holm"] = adj
    pairs.sort(key=lambda p: p["p"])
    out = {"bootstrap": B, "seed": SEED, "pairs": pairs,
           "max_abs_ci_bound_pts": max(max(abs(x) for x in p["ci_pts"]) for p in pairs),
           "min_p_holm": min(p["p_holm"] for p in pairs)}
    (RUNS / "paper-v2-caselevel.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for p in pairs:
        print(f"{p['a']:>16} vs {p['b']:<16} n={p['cases']} {p['only_a']:>2}/{p['only_b']:<2} "
              f"p={p['p']:.3f} holm={p['p_holm']:.3f} diff={p['diff_pts']:+5.1f} "
              f"CI[{p['ci_pts'][0]:+5.1f},{p['ci_pts'][1]:+5.1f}]")
    print("max |CI bound| =", out["max_abs_ci_bound_pts"], " min holm =", out["min_p_holm"])


if __name__ == "__main__":
    main()
