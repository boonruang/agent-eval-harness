# -*- coding: utf-8 -*-
"""freeze_corpus.py — ตรึงคลังเอกสาร แล้วบันทึกค่าแฮชกับดัชนีชิ้นส่วน

    PYTHONUTF8=1 python freeze_corpus.py --write

🔴 **ลำดับนี้กลับกันไม่ได้** `chunk_id` คำนวณจากตำแหน่งภายในไฟล์
   ถ้าแก้เนื้อเอกสารหลังจากกำหนดเฉลยไปแล้ว เฉลยจะชี้ผิดที่โดยไม่มีสัญญาณเตือน
   สคริปต์นี้จึงบันทึกแฮชของทุกไฟล์ไว้ และ `verify` จะร้องทันทีที่ไฟล์เปลี่ยน

ทำสามอย่าง
  1. คำนวณแฮช SHA-256 ของเอกสารทุกไฟล์ + แฮชรวมของทั้งคลัง
  2. ดัมป์ chunk_id ทุกชิ้นพร้อมข้อความ 120 ตัวแรก ไว้ใช้เลือก gold_chunk_ids
  3. ตรวจว่าตัวเลขในเอกสารไม่ชนกับค่าใน fixtures.py และไม่ชนกันเอง
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import fixtures as FX
from corpus import DOC_DIR, FileCorpus

HERE = Path(__file__).resolve().parent
FREEZE = HERE / "corpus" / "FROZEN.json"
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def norm(tok: str) -> str:
    return tok.replace(",", "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="เขียน FROZEN.json (ตรึงจริง)")
    ap.add_argument("--verify", action="store_true", help="ตรวจว่าไฟล์ยังตรงกับที่ตรึงไว้")
    a = ap.parse_args()

    files = sorted(DOC_DIR.glob("*.md"))
    per, h_all = {}, hashlib.sha256()
    for f in files:
        b = f.read_bytes()
        per[f.name] = hashlib.sha256(b).hexdigest()[:16]
        h_all.update(b)
    corpus_hash = h_all.hexdigest()[:16]

    c = FileCorpus()
    print(f"เอกสาร {len(files)} ไฟล์ · {len(c.chunks)} ชิ้นส่วน · แฮชคลัง {corpus_hash}")

    if a.verify:
        if not FREEZE.exists():
            print("🔴 ยังไม่เคยตรึง"); return 1
        old = json.loads(FREEZE.read_text(encoding="utf-8"))
        bad = [k for k, v in old["files"].items() if per.get(k) != v]
        gone = [k for k in old["files"] if k not in per]
        new = [k for k in per if k not in old["files"]]
        if bad or gone or new:
            print(f"🔴 คลังเปลี่ยนไปแล้ว · แก้ {bad} · หาย {gone} · เพิ่ม {new}")
            print("   เฉลยที่อ้าง chunk_id เดิมอาจชี้ผิดที่ ต้องคำนวณใหม่")
            return 1
        print("✓ ตรงกับที่ตรึงไว้")
        return 0

    # ---- ตรวจเลขชนกัน
    fx = FX.fixture_numbers()
    doc_nums: dict[str, list[str]] = {}
    for ch in c.chunks:
        for t in NUM.findall(ch.text):
            doc_nums.setdefault(norm(t), []).append(ch.chunk_id)
    clash_fx = sorted(set(doc_nums) & fx)
    print(f"\nเลขในเอกสารที่ชนกับ fixtures: {len(clash_fx)} ค่า {clash_fx[:12]}")
    if clash_fx:
        print("  ⚠ ตัวตรวจการปนเปื้อนจะรายงานผลบวกลวงบนค่าเหล่านี้ ต้องเลี่ยงหรือประกาศไว้")

    dup = {n: sorted({x.split('#')[0] for x in ids})
           for n, ids in doc_nums.items() if len({x.split('#')[0] for x in ids}) > 1}
    big = {n: d for n, d in dup.items() if len(n) >= 4}
    print(f"เลขยาว 4 หลักขึ้นไปที่โผล่หลายเอกสาร: {len(big)}")
    for n, d in list(big.items())[:8]:
        print(f"  {n} -> {d}")

    if a.write:
        FREEZE.write_text(json.dumps({
            "frozen_at": "2026-08-11",
            "corpus_hash": corpus_hash,
            "files": per,
            "n_chunks": len(c.chunks),
            "chunks": [{"chunk_id": ch.chunk_id, "doc": ch.doc_id,
                        "head": ch.text[:120].replace("\n", " ")} for ch in c.chunks],
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n✓ ตรึงแล้ว -> {FREEZE}")
        print("  🔴 ห้ามแก้เนื้อเอกสารหลังจากนี้ ถ้าแก้ต้องคำนวณ gold_chunk_ids ใหม่ทั้งหมด")
    else:
        print("\n(ยังไม่ได้เขียน · ใส่ --write เพื่อตรึงจริง)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
