# -*- coding: utf-8 -*-
"""or_sweep.py — ไล่ roster เดียวกันบน OpenRouter ด้วย harness ตัวเดียวกับในเครื่อง

    PYTHONUTF8=1 python or_sweep.py --tier T3 --k 3

ทำไมต้องมีตัวขับแยกแทนที่จะเรียก runner ตรงๆ
  1. **quant ล็อกต่อโมเดล สลับได้แค่ผู้ให้บริการ** · การปล่อยให้ OpenRouter เลือกเอง
     แปลว่า precision เปลี่ยนกลางชุดโดยไม่มีอะไรเตือน แล้วผลจะเทียบกันไม่ได้ในชุดของตัวเอง
     ชุดเก่า 420 run ที่รันไว้ก่อนหน้าเจอปัญหานี้ตรงๆ · `served_by` กระจายหกเจ้า
  2. 429 upstream เป็นเรื่องปกติ (shared pool) · pin เจ้าเดียวแล้วชุดไม่จบ
     ตัวนี้จึงไล่รายชื่อสำรองที่ **quant เท่าเดิม** ไม่ใช่ปล่อย fallback อิสระ
  3. --resume ของ runner ทำงานต่อได้ ระเบียนที่ได้แล้วไม่ยิงซ้ำ = ไม่เสียเครดิตซ้ำ

🔴 ผลชุดนี้ไม่ใช่ผลหลักของบทความ ผลหลักมาจากการ์ดจริง · ชุดนี้เป็นตัวหารสำหรับ
   Capability Retention (ส่วน 4.7) และเป็นตัวตอบว่าคะแนนที่หายไปมาจากการบีบอัด
   หรือมาจากตัวโมเดลเอง
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTDIR = HERE / "runs" / "or-scopefix"
ROSTER = HERE / "or_roster.json"


def slug(m: str) -> str:
    return m.replace("/", "__").replace(".", "_")


def usable(path: Path) -> int:
    """นับเฉพาะระเบียนที่ต่อติดจริง · transport_error ไม่นับว่าได้ผล"""
    if not path.exists():
        return 0
    n = 0
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        try:
            if json.loads(line).get("stop_reason") != "transport_error":
                n += 1
        except json.JSONDecodeError:
            pass
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="T3")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--condition", default="C")
    ap.add_argument("--prompt", default="decide")
    ap.add_argument("--cases", default=str(HERE / "cases.jsonl"))
    # ไฟล์ roster แยกได้ · บันไดการ quantize ต้องยิงโมเดลเดียวกันหลายรอบที่คนละ precision
    # จึงใช้ "ป้าย" เป็นคีย์แทนชื่อโมเดล แล้วใส่ชื่อจริงในฟิลด์ model
    ap.add_argument("--roster", default=str(ROSTER))
    ap.add_argument("--timeout", type=int, default=5400)
    # เพดานโทเคนคำตอบฝั่ง OpenRouter · ฝั่งเครื่องตัวเองไม่ตั้งเลย (กฎข้อ 4)
    # T1/T3 ใช้ 4096 แล้วโดนตัด 3% · T2 เป็นโซ่ 3-5 ขั้น ยาวกว่าราว 4 เท่า
    # ถ้าคงค่าเดิมจะโดนตัดหนักและ **ลำเอียงเข้าข้างตัวที่เผา reasoning น้อย**
    # เพราะรอบที่ถูกตัดกลายเป็นให้คะแนนไม่ได้ = หลุดจากตัวหาร
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="ส่งต่อให้ runner · T2 ควรใช้ 8192")
    a = ap.parse_args()

    roster = {k: v for k, v in json.loads(Path(a.roster).read_text(encoding="utf-8")).items()
              if not k.startswith("_")}
    OUTDIR.mkdir(parents=True, exist_ok=True)
    n_cases = sum(1 for l in Path(a.cases).read_text(encoding="utf-8").splitlines()
                  if l.strip() and json.loads(l)["tier"] == a.tier)
    expect = n_cases * a.k
    print(f"เป้าหมายต่อโมเดล {n_cases} case × k={a.k} = {expect} run · {a.tier}", flush=True)

    t_all = time.time()
    for i, (label, cfg) in enumerate(roster.items(), 1):
        model = cfg.get("model", label)   # ป้ายกับชื่อโมเดลแยกกันได้ (บันได quantize)
        out = OUTDIR / f"{slug(label)}__{a.prompt}__{a.condition}__{a.tier}.jsonl"
        have = usable(out)
        if have >= expect:
            print(f"\n=== [{i}/{len(roster)}] {model} · ครบ {have}/{expect} ข้าม", flush=True)
            continue
        print(f"\n=== [{i}/{len(roster)}] {model} · quant {cfg['quant']} · มีอยู่ {have}/{expect}",
              flush=True)

        for provider in cfg["providers"]:
            # 🔴 บั๊กที่เจอ 2026-08-12: `--resume` ของ runner ข้าม (case, rep) ที่มีในไฟล์
            #    **โดยไม่สนว่าระเบียนนั้นต่อติดหรือไม่** พอเจ้าแรกตอบ 404 ครบ 30 รอบ
            #    เจ้าสำรองจะเห็นว่า "ครบแล้ว" แล้วข้ามทั้งหมด ระบบสำรองไม่เคยทำงานเลย
            #    ต้องล้างระเบียนที่ต่อไม่ติดออกก่อนทุกครั้ง เจ้าถัดไปถึงจะได้ลองจริง
            if out.exists():
                keep = [l for l in out.read_text(encoding="utf-8").splitlines()
                        if l.strip() and json.loads(l).get("stop_reason") != "transport_error"]
                out.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
            before = usable(out)
            t0 = time.time()
            rc, log = 0, ""
            p = subprocess.run(
                [sys.executable, str(HERE / "runner.py"),
                 "--model", model, "--substrate", "openrouter",
                 "--or-pin", "--or-provider", provider, "--or-quant", cfg["quant"],
                 "--tier", a.tier, "--k", str(a.k), "--condition", a.condition,
                 "--prompt", a.prompt, "--cases", a.cases,
                 "--out", str(out), "--resume"]
                + (["--max-tokens", str(a.max_tokens)] if a.max_tokens else []),
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=a.timeout)
            rc, log = p.returncode, (p.stdout or "") + (p.stderr or "")
            after = usable(out)
            print(f"  {provider:14} +{after - before:>3} run · รวม {after}/{expect} "
                  f"· {round(time.time() - t0)}s · rc={rc}", flush=True)
            if after >= expect:
                break
            if after == before:
                # เจ้านี้ไม่ให้อะไรเลย (429 หรือ 404) ไปเจ้าถัดไปที่ quant เดียวกัน
                print(f"    ไม่ได้ระเบียนเพิ่ม · {log.strip()[-160:]}", flush=True)
        else:
            if usable(out) < expect:
                print(f"  🔴 {model} ไม่ครบ ({usable(out)}/{expect}) ผู้ให้บริการที่ "
                      f"quant {cfg['quant']} หมดรายชื่อแล้ว", flush=True)

    # ตั้งชื่อไฟล์รวมตาม roster ที่ใช้ ไม่งั้นบันไดจะไปทับไฟล์รวมของชุดหลัก
    stem = Path(a.roster).stem.replace("or_", "")
    tail = "" if stem == "roster" else f"-{stem}"
    merged = HERE / "runs" / f"runs-openrouter-{a.prompt}-{a.condition}-{a.tier}-pinned{tail}.jsonl"
    total = 0
    with merged.open("w", encoding="utf-8") as fh:
        for label in roster:
            f = OUTDIR / f"{slug(label)}__{a.prompt}__{a.condition}__{a.tier}.jsonl"
            if f.exists():
                for line in f.open(encoding="utf-8"):
                    if line.strip():
                        fh.write(line)
                        total += 1
    print(f"\nรวม {total} run → {merged} · {round((time.time() - t_all) / 60)} นาที", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
