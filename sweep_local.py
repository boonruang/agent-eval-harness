# -*- coding: utf-8 -*-
"""sweep_local.py — ไล่ทุกโมเดลในเครื่องผ่าน lms CLI แล้วรัน T3 ทีละตัว

    PYTHONUTF8=1 python sweep_local.py --tier T3 --k 3

ทำอะไรต่อโมเดลหนึ่งตัว
  1. `lms unload --all`  ต้องว่างก่อนโหลดตัวถัดไป ไม่งั้นสองตัวแย่ง VRAM กัน
     แล้วตัวที่สองจะล้นลง RAM เงียบๆ (sysmem fallback) รายงานตัวเองว่ารันได้ที่ 3 tok/s
  2. `lms load KEY -c 16384 -y`  **ตรึง context ที่ค่าที่ protocol ประกาศ**
     ไม่ใช่ค่าที่ค้างอยู่จากที่คนเปิดไว้ · ctx เปลี่ยน = VRAM กับ KV เปลี่ยน
     = ตัวเลข tok/s เทียบข้ามโมเดลไม่ได้
  3. บันทึก `lms ps` + `nvidia-smi` ก่อนเริ่ม ลงไฟล์ meta ของโมเดลนั้น
  4. รัน runner.py กับโมเดลนั้น
  5. วนต่อ

🔴 ระหว่างรันจะกิน GPU ทั้งสองใบ เครื่องจะใช้ทำอย่างอื่นไม่ได้
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTDIR = HERE / "runs" / "local"

# คีย์ตามที่ `lms ls` รายงาน ไม่ใช่ชื่อที่เดาเอง
# เรียงจากเร็วไปช้า · ถ้าถูกหยุดกลางทางจะได้ของที่มีค่าที่สุดไว้ก่อน
MODELS = [
    "openai/gpt-oss-20b",
    "google/gemma-4-26b-a4b",
    "zai-org/glm-4.7-flash",
    "nvidia/nemotron-3-nano",
    "qwen3.6-35b-a3b",
    "qwen/qwen3.6-27b",
    # เพิ่ม 2026-08-15 · **ไม่ใช่ผู้สมัครลำดับที่ 12** เป็นแกนเวอร์ชันของ qwen3.6-27b
    # ตระกูลเดียว ขนาดเดียว arch เดียว (qwen35) quant เดียว (file_type 15 = Q4_K_M
    # จริงจากหัวไฟล์ · 4.92 bpw เท่ากับ 3.6 เป๊ะ) ต่างกันแค่รุ่น
    # จึงอ่านได้ว่า "อัปเวอร์ชันแล้ว tool-calling ดีขึ้นไหมที่ VRAM เท่าเดิม"
    # 🔴 ห้ามนับปนกลุ่มหลักในตารางเรียงอันดับ จะเป็นการนับสถาปัตยกรรมเดิมสองครั้ง
    # ⚠️ มี mmproj แยก 0.93 GB เหมือน muse-glimmer · ดู VRAM ตอนโหลดว่ามันแบก ViT
    #    ที่ไม่ได้ใช้มาด้วยไหม เทียบกับ 3.6 ที่เป็นภาษาล้วน
    "qwen/qwen3.8-27b",
    "google/gemma-4-31b-qat",
    # เพิ่ม 2026-08-12 · Meta ปล่อย 10 ส.ค. · 28B dense · K-Quant 4.81 bpw = Q4_K_M
    # มาตรฐาน นั่งกลางชุดพอดี **ผ่านกฎ quant parity ที่เคยตัด minicpm ออก**
    # ⚠️ ตัวเดียวในชุดที่มี mmproj แยก (1.40 GB) ยังไม่ยืนยันว่า LM Studio โหลดเข้า
    #    VRAM ตอนใช้ข้อความล้วนไหม · ถ้าโหลด แปลว่ามันแบก ViT ที่ไม่ได้ใช้อยู่
    #    ดูค่า VRAM ที่ sweep บันทึกตอนโหลด แล้วเทียบกับ 16.76 GB ของตัวภาษาล้วน
    "meta/muse-glimmer",
    # เพิ่ม 2026-08-12 · ThaiLLM แห่งชาติ · Apache 2.0 · ฐานเป็น qwen3 (ยืนยันจาก
    # general.architecture ในไฟล์ ไม่ใช่จากคำโฆษณา) จึง **ไม่เป็นอิสระจาก qwen3.6-27b**
    # 4.91 bpw เทียบ 4.92 ของ qwen3.6-27b = ระดับการบีบอัดคุมกันเองพอดี
    # ⚠️ ประกาศว่าใช้ `--tool-call-parser hermes` ถ้า LM Studio ไม่แปลงให้
    #    runner จะเห็น 0 call แล้ว grader แปะ F1 ทั้งที่มันเรียกอยู่ · ดู trace ตัวแรกให้ไว
    "pathumma-thaillm-8b-think-3.0.0",
    # เพิ่ม 2026-08-12 · ตัวควบคุมด้านขนาดในตระกูล Gemma · ได้เส้นสเกลสามจุด
    # E4B → 26B-A4B → 31B โดยคุมตระกูลให้เท่ากัน เหลือขนาดเป็นตัวแปรเดียว
    # ⚠️ **E4B ไม่ใช่ 4B** พารามิเตอร์ดิบ 7.5B · E = effective ตอนใช้งาน
    #    จึงเป็นผู้สมัครขนาดเล็กที่แข่งได้จริง ไม่ใช่ตัวควบคุมพื้น (ตัวนั้นต้องเป็น 1B)
    # Q4_K_M ตรงกับกลุ่มหลัก เข้าตารางเรียงอันดับได้ ไม่ต้องกันออกแบบ minicpm
    "gemma-4-e4b-it",
    # ใส่กลับ 2026-08-12 · **ตัวควบคุมพื้น (floor control) ไม่ใช่ผู้สมัคร**
    # ทำนายไว้ล่วงหน้าว่าจะได้คะแนนต่ำกว่ากลุ่มหลักอย่างชัดเจน · ถ้ามันไม่ต่ำ
    # สิ่งที่พังคือชุดงาน ไม่ใช่โมเดล เพราะแปลว่างานตอบได้โดยไม่ต้องใช้
    # ความสามารถเชิงตัวแทนที่เราอ้างว่ากำลังวัด · **ไม่เข้าตารางเรียงอันดับ**
    # Q8_0 ไม่ใช่ปัญหาในบทบาทนี้ กลับเป็นข้อดี: 1B ในสภาพดีที่สุดที่เป็นไปได้
    # ตรวจจากผลเก่า 90 run แล้วว่าตีความได้: ยิง JSON ถูกรูปแบบ 88/88 ครั้ง
    # และแมปโจทย์ไทยไปหาเครื่องมือถูกหมวด → ตัดข้อแก้ตัวเรื่อง template และภาษาออกได้
    # ที่มันล้มคือตัดสินใจไม่ได้ว่าเมื่อไรควรใช้เครื่องมือ ซึ่งคือสิ่งที่เรากำลังวัดพอดี
    "minicpm5-1b",
]
# ประวัติของ minicpm5-1b · ถอดออก 2026-08-11 ด้วยเหตุผลสองข้อ **ซึ่งวันที่ 12 พบว่า
# ผิดทั้งคู่** ข้อแรก "โหลดไว้ทำ embedding" ไม่จริง ไฟล์คือ openbmb/MiniCPM5-1B-Q8_0
# เป็น LLM สร้างข้อความ lms จัดหมวด LLM ตัว embedding จริงของเครื่องคือ nomic-embed-text
# และมันมีไฟล์ผล ReACT ครบสามคำสั่งระบบซึ่งตัว embed ไม่มีทางมี · ข้อสอง quant parity
# ก็ยืนไม่อยู่ audit วัดจากไฟล์แล้วชุดจริงกระจาย 3.55-5.33 bpw ไม่เคย "Q4 เท่ากัน"
# **ใส่กลับแล้วในบทบาทตัวควบคุมพื้น ดูรายการข้างบน** · ผลเก่า 90 run อยู่ที่ runs/_excluded/
# รันด้วย harness ก่อนแก้ scope เอามาใช้ตรงๆ ไม่ได้ ต้องรันใหม่เหมือนตัวอื่น


def sh(cmd: list[str], timeout: int = 900) -> tuple[int, str]:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def slug(m: str) -> str:
    return m.replace("/", "__").replace(".", "_")


def gpu() -> list[dict]:
    rc, out = sh(["nvidia-smi",
                  "--query-gpu=index,memory.used,memory.total,temperature.gpu",
                  "--format=csv,noheader,nounits"], timeout=30)
    cards = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 4 and p[0].isdigit():
            cards.append({"index": int(p[0]), "used_mb": int(p[1]),
                          "total_mb": int(p[2]), "temp_c": int(p[3])})
    return cards


def gpu_is_free(threshold_mb: int = 2000) -> tuple[bool, int]:
    """GPU ต้องว่างจริงก่อนโหลด · ไม่ใช่แค่สั่ง unload แล้วเชื่อว่าว่าง

    🔴 บทเรียนจริง 2026-08-11: ตัวรันสองตัวทำงานพร้อมกันเพราะลูปรอที่เขียนไว้
       ใช้ `pgrep` ซึ่งไม่มีในเชลล์นี้ ลูปจึงผ่านทันที **โหลดสองโมเดลรวม 31 GB
       บนการ์ด 24 GB แล้วล้นลงหน่วยความจำระบบ** ผลที่ได้ตอนนั้นใช้ไม่ได้ทั้งชุด
       ตรวจก่อนโหลดทุกครั้ง ถูกกว่าเสียเวลาการ์ดไปทั้งรอบ
    """
    used = sum(c["used_mb"] for c in gpu())
    return used < threshold_mb, used


def loaded_context(model: str) -> int | None:
    """อ่าน context ที่โหลดจริงจาก `lms ps` · ไม่ใช่ค่าที่เราสั่ง

    🔴 เมื่อหน่วยความจำตึง LM Studio ลด context ลงเองโดยไม่แจ้ง วัดได้จริงว่า
       สั่ง 16384 แล้วได้ 14336 · ถ้าปล่อยผ่าน งบบริบทจะไม่เท่ากันข้ามแบบจำลอง
       แล้วการเปรียบเทียบจะกลายเป็นการเปรียบเทียบงบบริบท ไม่ใช่เปรียบเทียบแบบจำลอง
    """
    _, out = sh(["lms", "ps"], timeout=60)
    for line in out.splitlines():
        if model in line:
            for tok in line.split():
                if tok.isdigit() and int(tok) >= 1024:
                    return int(tok)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="T3")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--prompt", default="kb_only")
    ap.add_argument("--condition", default="C", choices=["S", "C"])
    ap.add_argument("--cases", default=None, help="ชุดเคส · ค่าเริ่มต้นคือของ runner")
    # 🔴 เดิมตรึงไว้ 7200 วินาที · qwen3.6-27b บน T2 ชนเพดานสองชั่วโมงพอดีแล้วโยน
    #    TimeoutExpired ออกมา ทำให้ทั้งสคริปต์ตาย โมเดลตัวที่ 7 ไม่ได้รันเลย
    #    โมเดล dense ที่วิ่ง 13-15 tok/s บนโซ่ 3-5 ขั้น กินเกินสองชั่วโมงเป็นเรื่องปกติ
    ap.add_argument("--timeout", type=int, default=18000,
                    help="เพดานเวลาต่อหนึ่งโมเดล (วินาที)")
    # 🔴 เดิมสคริปต์ลบไฟล์ผลของโมเดลนั้นทิ้งทุกครั้งที่เริ่ม (`out.unlink()`)
    #    2026-08-12 ไฟดับกลางชุด T2 ตัวที่ 6 ถ้าสั่งซ้ำแบบเดิม **ห้าโมเดลที่รันจบแล้ว
    #    หายทันที** และตัวที่ 6 ที่เหลืออีก 3 run ต้องรันใหม่ทั้ง 54
    #    --resume: ไม่ลบ · ข้าม (case, rep) ที่มีแล้ว · โมเดลที่ครบไม่ต้องโหลดเลย
    # ป้ายต่อท้ายชื่อไฟล์ผล · ชุดที่รันคนละรุ่นโค้ดต้องอยู่คนละไฟล์ ไม่งั้นทับกันเงียบๆ
    # แล้วไฟล์เดียวจะมีระเบียนสองรุ่นปนกัน ซึ่ง code_rev จับได้ตอนวิเคราะห์ แต่สายไปแล้ว
    ap.add_argument("--tag", default="", help="ต่อท้ายชื่อไฟล์ผล เช่น scopefix")
    ap.add_argument("--resume", action="store_true",
                    help="รันต่อจากของเดิม ไม่ลบไฟล์ผล · ใช้เมื่อชุดถูกตัดกลางคัน")
    a = ap.parse_args()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    meta_path = OUTDIR / "load-meta.jsonl"
    t_all = time.time()

    # จำนวน run ที่ควรได้ต่อโมเดล · ต้องอ่านไฟล์ case ตัวเดียวกับที่ตัวขับจะอ่าน
    # ไม่งั้น "ครบแล้ว" ของสองฝั่งไม่ตรงกัน
    cases_path = Path(a.cases) if a.cases else (
        # 🔴 ต้องเป็นไฟล์เดียวกับดีฟอลต์ของ runner.py เป๊ะ ไม่งั้น "ครบแล้ว" คนละความหมาย
        HERE / "cases.jsonl")
    n_cases = sum(1 for l in cases_path.read_text(encoding="utf-8").splitlines()
                  if l.strip() and json.loads(l)["tier"] == a.tier)
    expect = n_cases * a.k
    print(f"เป้าหมายต่อโมเดล: {n_cases} case × k={a.k} = {expect} run "
          f"· case จาก {cases_path.name}", flush=True)

    for i, model in enumerate(a.models, 1):
        s = slug(model)
        # แยกไฟล์ตามคำสั่งระบบด้วย · สอง prompt คือสองการทดลอง ปนไฟล์กันไม่ได้
        out = OUTDIR / f"{s}__{a.prompt}__{a.condition}__{a.tier}{'__' + a.tag if a.tag else ''}.jsonl"
        have = 0
        if out.exists():
            if not a.resume:
                out.unlink()
            else:
                have = sum(1 for l in out.open(encoding="utf-8") if l.strip())
                if have >= expect:
                    print(f"\n=== [{i}/{len(a.models)}] {model} · ครบ {have}/{expect} แล้ว ข้าม",
                          flush=True)
                    continue

        print(f"\n=== [{i}/{len(a.models)}] {model}"
              f"{f' · มีอยู่ {have}/{expect} รันเติมที่ขาด' if have else ''}", flush=True)
        sh(["lms", "unload", "--all"], timeout=180)
        time.sleep(3)

        t0 = time.time()
        rc, log = sh(["lms", "load", model, "-c", str(a.ctx), "-y"], timeout=900)
        load_s = round(time.time() - t0, 1)
        if rc != 0:
            print(f"  โหลดไม่ผ่าน rc={rc}\n  {log.strip()[:300]}", flush=True)
            meta_path.open("a", encoding="utf-8").write(json.dumps(
                {"model": model, "loaded": False, "rc": rc, "log": log[:600]},
                ensure_ascii=False) + "\n")
            continue

        ctx_real = loaded_context(model)
        if ctx_real is not None and ctx_real != a.ctx:
            print(f"  🔴 หยุด · สั่ง context {a.ctx} แต่โหลดจริงได้ {ctx_real}", flush=True)
            print(f"     หน่วยความจำไม่พอ LM Studio ลดให้เอง ผลจะเทียบข้ามแบบจำลองไม่ได้", flush=True)
            sh(["lms", "unload", "--all"], timeout=180)
            return 3
        _, ps = sh(["lms", "ps"], timeout=60)
        cards = gpu()
        vram = sum(c["used_mb"] for c in cards)
        print(f"  โหลด {load_s}s · VRAM รวม {vram} MB · "
              f"{' / '.join(str(c['used_mb']) for c in cards)}", flush=True)
        meta_path.open("a", encoding="utf-8").write(json.dumps(
            {"model": model, "loaded": True, "ctx": a.ctx, "load_s": load_s,
             "gpu_after_load": cards, "vram_total_mb": vram, "lms_ps": ps.strip(),
             "prompt": a.prompt},
            ensure_ascii=False) + "\n")

        t1 = time.time()
        rc, log = sh([sys.executable, str(HERE / "runner.py"),
                      "--model", model, "--tier", a.tier, "--k", str(a.k),
                      "--prompt", a.prompt, "--condition", a.condition, "--out", str(out)]
                     + (["--cases", a.cases] if a.cases else [])
                     + (["--resume"] if a.resume else []), timeout=a.timeout)
        n = sum(1 for _ in out.open(encoding="utf-8")) if out.exists() else 0
        print(f"  รัน {n} run · {round(time.time()-t1)}s · rc={rc}", flush=True)
        if rc != 0:
            print(f"  {log.strip()[-300:]}", flush=True)
            # 🔴 บทเรียน 2026-08-12 17:00: runner.py มี SyntaxError แล้ว sweep เดินหน้าต่อ
            #    ทีละโมเดลจนครบเจ็ดตัว ไม่มีผลออกมาสักบรรทัด และเผาเวลาโหลดโมเดลทิ้ง
            #    ถ้ารันแล้วไม่ได้อะไรเพิ่มเลย = พังทั้งชุด ไม่ใช่พังเฉพาะโมเดลนี้ ต้องหยุด
            if n <= have:
                print("  🔴 หยุดทั้งชุด · rc ไม่ใช่ 0 และไม่ได้ระเบียนเพิ่มเลย "
                      "= ปัญหาอยู่ที่ตัวขับ ไม่ใช่ที่โมเดล", flush=True)
                sh(["lms", "unload", "--all"], timeout=180)
                return 4

    # 🔴 รวมจาก MODELS ทั้งชุด ไม่ใช่เฉพาะที่เพิ่งรัน · ไม่งั้นสั่งรันเติมโมเดลเดียว
    #    แล้วไฟล์รวมเหลือโมเดลเดียว ทับของเดิมที่ครบเจ็ดตัวไปเงียบๆ
    merged = HERE / "runs" / (f"runs-lmstudio-{a.prompt}-{a.condition}-{a.tier}"
                              f"{'-' + a.tag if a.tag else ''}.jsonl")
    total = 0
    all_models = list(MODELS) + [m for m in a.models if m not in MODELS]
    with merged.open("w", encoding="utf-8") as fh:
        for model in all_models:
            f = OUTDIR / (f"{slug(model)}__{a.prompt}__{a.condition}__{a.tier}"
                          f"{'__' + a.tag if a.tag else ''}.jsonl")
            if f.exists():
                for line in f.open(encoding="utf-8"):
                    if line.strip():
                        fh.write(line); total += 1
    print(f"\nรวม {total} run → {merged} · ใช้เวลา {round((time.time()-t_all)/60)} นาที",
          flush=True)
    sh(["lms", "unload", "--all"], timeout=180)
    return 0


if __name__ == "__main__":
    sys.exit(main())
