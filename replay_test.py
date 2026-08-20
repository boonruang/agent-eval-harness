# -*- coding: utf-8 -*-
"""replay_test.py — ยิง (tool, args) ที่เคยเรียกจริงซ้ำด้วยโค้ดปัจจุบัน แล้วเทียบผล

    PYTHONUTF8=1 python replay_test.py --baseline      # เก็บฐาน ก่อนแตะโค้ด
    PYTHONUTF8=1 python replay_test.py                 # ตรวจว่ายังตรงฐาน

🔴 **ต้องรันก่อนแก้ tools_v2.py ทุกครั้ง** เหตุผลอยู่ใน T4_SPEC.md ภาคผนวก ก.6
   `code_revision()` แฮชทั้งไฟล์ พอเพิ่ม A4 กับ world overlay ค่ามันเปลี่ยนแน่นอน
   หลบไม่ได้ ผล T1-T3 ทั้งกองบันทึกไว้ว่า code_rev = 0ba8f5d0cba4
   สิ่งเดียวที่พิสูจน์ได้ว่าโค้ดใหม่ไม่กระทบเงื่อนไข C คือเล่นซ้ำแล้วผลตรงทุกครั้ง

ตรรกะ
  1. อ่าน run ทั้งหมดที่ condition == C จาก runs/local + runs/or*
  2. เรียงตาม (ไฟล์, ลำดับในไฟล์) แล้วเล่นทีละ run · `ctx.new_run()` ก่อนทุก run
     เพราะ `served_chunk_ids` เป็นสถานะข้ามขั้นภายใน run เดียว
     ถ้าไม่ล้าง การตรวจอ้างอิงตัวเอง (self_citation) จะให้ผลคนละอย่าง
  3. ยิง `call_tool(ctx, tool, args, declared=declared_names("C"))` แล้วเทียบ
     กับ `result` ที่บันทึกไว้ **เทียบทั้งก้อนแบบ normalize แล้ว**
  4. ข้ามขั้นที่ `injected` เพราะผลนั้นไม่ได้ออกจากโค้ดเครื่องมือ

ข้อควรรู้: ผลของ `rag_search` มี text ยาว เทียบทั้งก้อนจึงจับได้แม้แต่การขยับ
ขอบ chunk ทีละตัวอักษร ซึ่งเป็นสิ่งที่เราต้องการจับพอดี
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from corpus import load_corpus
from tools_v2 import ToolContext, call_tool, declared_names, code_revision

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "runs" / "replay-baseline.json"

# ขั้นที่ผลขึ้นกับสถานะภายนอกโค้ดเครื่องมือ เล่นซ้ำแล้วไม่มีความหมาย
SKIP_TOOLS = {"web_search"}   # ตอบจาก FX.WEB คงที่ก็จริง แต่กันไว้ ดู --strict


def norm(obj):
    """ทำให้เทียบได้แบบไม่ขึ้นกับลำดับคีย์"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def digest(obj) -> str:
    return hashlib.sha256(norm(obj).encode("utf-8")).hexdigest()[:16]


def iter_runs(paths: list[Path], condition: str, code_rev: str | None):
    for p in sorted(paths):
        for i, line in enumerate(p.open(encoding="utf-8")):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("condition") != condition:
                continue
            if code_rev and d.get("code_rev") != code_rev:
                continue
            if not d.get("trace"):
                continue
            yield f"{p.name}#{i}", d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true",
                    help="เขียนฐานใหม่ · ใช้ได้เฉพาะตอนโค้ดยังไม่ถูกแก้")
    ap.add_argument("--condition", default="C")
    ap.add_argument("--strict", action="store_true",
                    help="เล่นซ้ำ web_search ด้วย")
    ap.add_argument("--limit", type=int, default=0, help="จำกัดจำนวน run (ไว้ debug)")
    # 🔴 ต้องตรงกับ --snippet-chars ของ runner ตอนที่รันผลชุดนั้น (ดีฟอลต์ 500)
    #    ตั้งผิดค่าเดียว rag_search จะไม่ตรงทั้ง 8,485 ครั้งโดยที่โค้ดไม่ได้ผิดอะไรเลย
    ap.add_argument("--snippet-chars", type=int, default=500)
    # 🔴 เล่นซ้ำได้เฉพาะ run ที่ถูกวัดด้วย "โค้ดรุ่นเดียวกับที่กำลังจะแก้" เท่านั้น
    #    ของเก่าก่อนแก้ scope (`rag_search` เคยคืน empty ให้คำค้นนอกคลัง) อยู่ในกองด้วย
    #    ถ้าไม่กรอง ฐานจะได้ 85% แล้วเราจะไล่หาบั๊กที่ไม่มีอยู่จริง
    # 🔴🔴 `code_rev` แยกก่อน/หลัง scopefix ไม่ได้ · ค้นพบ 2026-08-13 ตอนทำเทสต์นี้
    #    `code_revision()` แฮชเฉพาะ tools_v2.py + fixtures.py แต่การแก้ scope
    #    อยู่ใน corpus.py ซึ่งไม่ถูกแฮช · run ก่อนแก้กับหลังแก้จึงมี code_rev
    #    เท่ากันเป๊ะทั้งที่ผลต่างกันคนละเรื่อง (scope=policy เคยคืน empty)
    #    กรองด้วยป้ายชื่อไฟล์แทน จนกว่าจะเอา corpus.py เข้าแฮช
    ap.add_argument("--tag", default="scopefix",
                    help="เอาเฉพาะไฟล์ที่ชื่อมีป้ายนี้ · 'any' = ไม่กรอง")
    ap.add_argument("--code-rev", default=None,
                    help="ค่าเริ่มต้นคือ code_revision() ปัจจุบัน · ใส่ 'any' เพื่อไม่กรอง")
    a = ap.parse_args()

    skip = set() if a.strict else SKIP_TOOLS

    corpus = load_corpus("file")
    if corpus.is_empty():
        print("🔴 คลังเอกสารว่าง เล่นซ้ำไม่ได้")
        return 2
    # สร้าง ctx แบบเดียวกับ runner.build_context เป๊ะ ไม่งั้นเทียบคนละของ
    from runner import build_context
    ctx = build_context(corpus, a.snippet_chars)
    declared = declared_names(a.condition)

    roots = [HERE / "runs" / "local", HERE / "runs" / "or-scopefix",
             HERE / "runs" / "or-final"]
    files = [p for r in roots if r.is_dir() for p in r.glob("*.jsonl")]
    if a.tag != "any":
        files = [p for p in files if a.tag in p.name or "scopefix" in p.parent.name]
    print(f"ไฟล์ผลที่เข้าเกณฑ์ {len(files)}")

    n_runs = n_calls = n_match = n_skip = 0
    mismatches: list[dict] = []
    per_tool: dict[str, dict] = {}

    want_rev = None if a.code_rev == "any" else (a.code_rev or code_revision())
    print(f"กรองเฉพาะ code_rev = {want_rev or 'ไม่กรอง'}")
    for rid, d in iter_runs(files, a.condition, want_rev):
        if a.limit and n_runs >= a.limit:
            break
        n_runs += 1
        ctx.new_run()
        # 🔴 ขั้นที่โดน errors.py ฉีด เล่นซ้ำไม่ได้ · ผลที่บันทึกคือของปลอมที่ฉีดเข้าไป
        #    ไม่ใช่ผลของ call_tool · trace ไม่ได้ติดธง injected ไว้ ต้องอ่านจาก
        #    d["injection"]["fired_at_step"] ระดับ run · ฉีดครั้งเดียวต่อ run
        #    (ดู errors.make_injector) จึงข้ามแค่การเรียกแรกของ step นั้น
        inj_step = (d.get("injection") or {}).get("fired_at_step")
        inj_done = False
        for t in d["trace"]:
            name = t.get("tool")
            if not name or "result" not in t or "args" not in t:
                continue
            if t.get("injected"):
                continue
            if name in skip:
                n_skip += 1
                continue
            # อาร์กิวเมนต์ที่แปลง JSON ไม่ผ่าน ตายที่ตัวขับก่อนถึง call_tool
            # trace เก็บ args เป็น {} ไปแล้ว ของเดิมกู้กลับไม่ได้ เล่นซ้ำไม่ได้ตามนิยาม
            if isinstance(t["result"], dict) and t["result"].get("malformed_json"):
                n_skip += 1
                continue
            if not inj_done and inj_step is not None and t.get("step") == inj_step:
                inj_done = True
                n_skip += 1
                continue
            n_calls += 1
            slot = per_tool.setdefault(name, {"n": 0, "ok": 0})
            slot["n"] += 1
            got = call_tool(ctx, name, dict(t["args"]), declared=declared)
            if norm(got) == norm(t["result"]):
                n_match += 1
                slot["ok"] += 1
            elif len(mismatches) < 25:
                mismatches.append({
                    "run": rid, "step": t.get("step"), "tool": name,
                    "args": t["args"],
                    "want": norm(t["result"])[:300],
                    "got": norm(got)[:300]})

    rate = n_match / n_calls if n_calls else 0.0
    print(f"run ที่เล่นซ้ำ {n_runs} · การเรียก {n_calls} · ตรง {n_match} "
          f"({rate:.4%}) · ข้าม {n_skip}")
    print(f"code_rev ปัจจุบัน {code_revision()}")
    for name in sorted(per_tool):
        s = per_tool[name]
        flag = "" if s["ok"] == s["n"] else "  ← ไม่ตรง"
        print(f"  {name:22s} {s['ok']}/{s['n']}{flag}")

    if mismatches:
        print(f"\n🔴 ไม่ตรง {len(mismatches)} ตัวอย่างแรก")
        for m in mismatches[:5]:
            print(f"  {m['run']} step {m['step']} {m['tool']} args={norm(m['args'])[:120]}")
            print(f"    ต้องได้ {m['want'][:200]}")
            print(f"    ได้จริง {m['got'][:200]}")

    if a.baseline:
        BASELINE.write_text(json.dumps({
            "condition": a.condition, "code_rev": code_revision(),
            "filtered_code_rev": want_rev,
            "n_runs": n_runs, "n_calls": n_calls, "n_match": n_match,
            "per_tool": per_tool, "strict": a.strict,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\nเขียนฐานแล้ว → {BASELINE.name}")
        if n_match != n_calls:
            print("🔴 ฐานไม่ได้ 100% ตั้งแต่แรก · แปลว่าโค้ดขยับไปแล้วก่อนหน้านี้ "
                  "หรือมี tool ที่ผลไม่คงที่ ต้องไล่ให้จบก่อนใช้ฐานนี้")
            return 1
        return 0

    if not BASELINE.exists():
        print("🔴 ยังไม่มีฐาน · รัน --baseline ด้วยโค้ดที่ยังไม่แก้ก่อน")
        return 2
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    if n_calls != base["n_calls"]:
        print(f"🔴 จำนวนการเรียกไม่เท่าฐาน {n_calls} เทียบ {base['n_calls']} "
              f"· มีไฟล์ผลเพิ่มหรือหายไป เทียบกันตรงๆ ไม่ได้")
        return 3
    if n_match != base["n_calls"]:
        print(f"\n🔴 ตก · เงื่อนไข {a.condition} เปลี่ยนพฤติกรรม "
              f"{n_calls - n_match} การเรียกจาก {n_calls}")
        print("   ผล T1-T3 ที่รันไปแล้วเทียบกับโค้ดใหม่ไม่ได้ ต้องย้อนการแก้")
        return 4
    print(f"\n✅ ผ่าน · {n_match}/{n_calls} ตรงฐาน "
          f"(ฐานเก็บตอน code_rev {base['code_rev']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
