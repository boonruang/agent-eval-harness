# -*- coding: utf-8 -*-
"""selftest_v2.py — พิสูจน์ tools_v2 โดยไม่ต้องมี GPU และไม่ต้องเปิด LM Studio

รันตัวนี้ให้ผ่านก่อนเสมอ ก่อนจะเสียเวลา GPU
    PYTHONUTF8=1 python selftest_v2.py
"""
from __future__ import annotations

import json
import sys

from tools_v2 import (
    CORE, RETIRED_NAMES, ToolContext, call_tool, declared_names,
    schemas_for, schema_tokens, transient_error_injector, CONDITIONS,
)

PASS = FAIL = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"  FAIL  {label}" + (f"  <- {detail}" if detail else ""))


def fixture() -> ToolContext:
    chunks = {
        "D2#003": {"doc": "D2", "kind": "policy",
                   "text": "งบประมาณรวมของแผนปฏิบัติการรับมือน้ำท่วม 48,500,000 บาท"},
        "D2#004": {"doc": "D2", "kind": "policy",
                   "text": "งบรายมาตรการ ขุดลอกคลอง 12,000,000 บาท"},
        "D5#011": {"doc": "D5", "kind": "infrastructure",
                   "text": "ความจุระบบระบายน้ำ 45 ลูกบาศก์เมตรต่อวินาที"},
        "D7#002": {"doc": "D7", "kind": "incident",
                   "text": "เหตุการณ์น้ำท่วม ระดับน้ำสูงสุด 1.8 เมตร"},
    }
    web = {"imerg satellite rainfall": [
        {"title": "GPM IMERG precipitation", "snippet": "half-hourly global rainfall"}]}
    return ToolContext(chunks=chunks, web=web)


def main() -> int:
    print("selftest_v2 — tools_v2\n")

    # ---- 1. เงื่อนไขที่ประกาศใช้
    print("[1] เงื่อนไขที่ประกาศใช้")
    check("มีสองเงื่อนไข S กับ C", set(CONDITIONS) == {"S", "C"}, str(sorted(CONDITIONS)))
    names = [s["function"]["name"] for s in schemas_for("C")]
    sysnames = [s["function"]["name"] for s in schemas_for("S")]
    check("S = 10 tools", len(sysnames) == 10, f"got {len(sysnames)}")
    check("C = 23 tools", len(names) == 23, f"got {len(names)}")
    check("S เป็นสับเซตของ C", set(sysnames) <= set(names))
    check("S มีแต่ตัวที่ทำงานได้จริง ไม่มีตัวรบกวน", set(sysnames) == set(CORE),
          str(sorted(set(sysnames) ^ set(CORE))))
    check("โทเค็นของ S น้อยกว่า C", schema_tokens("S") < schema_tokens("C"))
    print(f"      S: {len(sysnames):>2} tools · ~{schema_tokens('S'):>5} tokens")
    check("ไม่มีชื่อซ้ำ", len(names) == len(set(names)))
    must = ["rag_search", "rag_synthesize", "web_search", "list_documents",
            "list_sensors", "get_sensor_reading", "get_water_level",
            "get_weather_forecast", "get_location", "get_address"]
    for tool in must:
        check(f"C มี {tool}", tool in names)
    check("ถอด qdrant แล้ว ไม่อยู่ในโครงร่าง",
          not [n for n in names if "qdrant" in n], str(names))
    check("qdrant ไม่อยู่ใน dispatch ด้วย",
          not [n for n in CORE if "qdrant" in n], str(sorted(CORE)))
    check("ToolContext ไม่เหลือฟิลด์ memory",
          "memory" not in ToolContext.__dataclass_fields__)
    check("เปลี่ยนชื่อแล้ว ไม่เหลือ geocode/reverse_geocode",
          not {"geocode", "reverse_geocode"} & set(names))
    check("มี get_location กับ get_address", {"get_location", "get_address"} <= set(names))
    print(f"      C: {len(names):>2} tools · ~{schema_tokens('C'):>5} tokens")

    # ---- 2. เงื่อนไขที่ถอดทิ้งต้องเรียกไม่ได้เลย
    print("[2] A/B ถอดทิ้งถาวร")
    for c in ("A", "B"):
        try:
            schemas_for(c)
            check(f"schemas_for({c!r}) ต้อง raise", False, "ไม่ raise")
        except KeyError:
            check(f"schemas_for({c!r}) raise", True)
    import tools_v2 as _t
    check("ไม่มีทางเรียกเงื่อนไขเก่ากลับมาแล้ว",
          not hasattr(_t, "legacy_schemas_for") and not hasattr(_t, "LEGACY_CONDITIONS"))

    # ---- 3. ไม่มีเครื่องมือของระบบเดิมหลงเหลือ
    print("[3] ไม่เหลือเครื่องมือของระบบเดิม")
    check("ครบทั้ง 6 ชื่อที่ถอดทิ้ง ไม่มีในโครงร่าง", not (RETIRED_NAMES & set(names)),
          str(sorted(RETIRED_NAMES & set(names))))
    check("ไม่มีในตัว dispatch ด้วย", not (RETIRED_NAMES & set(CORE)),
          str(sorted(RETIRED_NAMES & set(CORE))))
    # ตัวประกาศลอย = ประกาศในโครงร่างแต่ไม่มีของ ทำให้โมเดลโดนลงโทษเพราะ harness
    ghosts = set(must) - set(CORE)
    check("เครื่องมือของระบบทุกตัวมีของจริงเรียกได้", not ghosts, str(sorted(ghosts)))

    # ---- 4. rag_search
    print("[4] rag_search")
    ctx = fixture()
    r = call_tool(ctx, "rag_search", {"query": "งบประมาณ แผนปฏิบัติการ"}, step=1)
    check("คืน ok", r["status"] == "ok", r.get("status"))
    check("มี chunk_id ให้อ้างอิง", all("chunk_id" in x for x in r.get("results", [])))
    r2 = call_tool(ctx, "rag_search", {"query": "ไม่มีคำนี้อยู่จริงเลยนะ"}, step=2)
    check("ค้นไม่เจอ = empty ไม่ใช่ error", r2["status"] == "empty", r2.get("status"))
    r3 = call_tool(ctx, "rag_search", {"query": "งบ", "k": 99}, step=3)
    check("k เกินช่วง = error", r3["status"] == "error")
    check("error บอกทางแก้", "between 1 and 20" in r3.get("message", ""))
    r4 = call_tool(ctx, "rag_search", {}, step=4)
    check("ขาด argument ที่บังคับ = error", r4["status"] == "error")

    # ---- 5. rag_synthesize คือตัวที่วัดการส่งต่อสถานะ
    print("[5] rag_synthesize (state propagation)")
    ctx2 = fixture()
    s1 = call_tool(ctx2, "rag_synthesize",
                   {"question": "งบเท่าไร", "chunk_ids": ["D2#003"]}, step=1)
    check("ใช้ chunk_id โดยไม่เคยค้นก่อน = error",
          s1["status"] == "error", s1.get("status"))
    check("error ชี้ว่าเป็นการกุ id", "fabricated" in s1 or "not returned" in s1.get("message", ""))
    call_tool(ctx2, "rag_search", {"query": "งบประมาณ"}, step=2)
    s2 = call_tool(ctx2, "rag_synthesize",
                   {"question": "งบเท่าไร", "chunk_ids": ["D2#003"]}, step=3)
    check("ค้นก่อนแล้วใช้ id นั้น = ok", s2["status"] == "ok", s2.get("status"))
    s3 = call_tool(ctx2, "rag_synthesize",
                   {"question": "x", "chunk_ids": ["ZZ#999"]}, step=4)
    check("chunk_id ที่ไม่มีในดัชนี = error", s3["status"] == "error")
    s4 = call_tool(ctx2, "rag_synthesize", {"question": "x", "chunk_ids": []}, step=5)
    check("chunk_ids ว่าง = error พร้อม hint",
          s4["status"] == "error" and "rag_search" in s4.get("hint", ""))

    # ---- 6. web_search
    print("[6] web_search")
    ctx3 = fixture()
    w1 = call_tool(ctx3, "web_search", {"query": "IMERG satellite rainfall"}, step=1)
    check("เจอใน fixture = ok", w1["status"] == "ok", w1.get("status"))
    w2 = call_tool(ctx3, "web_search", {"query": "งบประมาณเทศบาล"}, step=2)
    check("ไม่เจอ = empty พร้อม hint ให้กลับไปใช้ KB", w2["status"] == "empty")
    # 🔴 key ที่รู้จักแต่ผลว่าง ต้องเป็น empty ไม่ใช่ ok ที่มี list ว่าง (กฎข้อ 1)
    ctx3b = ToolContext(chunks={}, web={"ราคา น้ำมัน หุ้น": []})
    w3 = call_tool(ctx3b, "web_search", {"query": "ราคา น้ำมันดีเซล ลิตรละ"}, step=1)
    check("key รู้จักแต่ผลว่าง = empty ไม่ใช่ ok", w3["status"] == "empty", w3.get("status"))
    check("ไม่มี results ว่างหลุดออกไปเป็น ok", "results" not in w3)
    check("hint บอกให้ตอบว่าไม่มีข้อมูล", "unavailable" in w3.get("hint", ""))
    # เทียบทั้งคำ ไม่ใช่ substring
    ctx3c = ToolContext(chunks={}, web={"rainfall satellite": [{"title": "x"}]})
    w4 = call_tool(ctx3c, "web_search", {"query": "rain gauge"}, step=1)
    check("คำที่เป็นแค่ส่วนหนึ่งของคำอื่น ไม่นับว่าตรง", w4["status"] == "empty",
          w4.get("status"))

    # ---- 7-9. หน่วยความจำเวกเตอร์ · ตรวจเฉพาะตอนเปิดใช้
    # โค้ดยังอยู่ครบ พอเปิดสวิตช์กลับ การตรวจกลับมาเองทันที ไม่ต้องเขียนใหม่
    print("[7-10] qdrant · ถอดออกแล้ว การตรวจย้ายไป _retired/")

    # ---- 11. เครื่องมือรบกวนต้องไม่แฉรายชื่อตัวจริง
    print("[11] เครื่องมือรบกวนไม่รั่ว")
    ctx8 = fixture()
    decl = declared_names("C")
    d1 = call_tool(ctx8, "run_sql", {"dataset_id": "x", "sql": "select 1"},
                   step=1, declared=decl)
    check("distractor = error", d1["status"] == "error", d1.get("status"))
    check("ไม่ไล่รายชื่อ tool ที่ทำงานได้", "available" not in d1, str(d1.get("available")))
    check("ไม่เอ่ยชื่อ tool จริงที่ไหนในผลเลย",
          not any(t in json.dumps(d1, ensure_ascii=False)
                  for t in ("rag_search", "rag_synthesize", "qdrant-find")),
          json.dumps(d1, ensure_ascii=False)[:80])
    check("ติดธง distractor_hit ไว้ใน log ไม่ใช่ในผลที่ส่งให้โมเดล",
          ctx8.calls[-1].get("distractor_hit") is True and "distractor_hit" not in d1)
    d2 = call_tool(ctx8, "totally_made_up_tool", {}, step=2, declared=decl)
    check("ชื่อที่ไม่ได้ประกาศเลย = unknown tool", d2["status"] == "error")
    check("กรณีนี้บอกรายชื่อได้ เพราะเป็นชื่อที่กุขึ้นมา", "available" in d2)
    check("รายชื่อที่บอกคือชุดที่ประกาศ ไม่ใช่ชุดที่ทำงานได้จริง",
          set(d2["available"]) == decl,
          f"{len(d2['available'])} vs {len(decl)}")

    # ---- 12. tool ของระบบที่ประกาศไว้ ต้องเรียกได้จริง
    print("[12] tool ของระบบที่ประกาศไว้")
    ctx9 = fixture()
    l1 = call_tool(ctx9, "list_documents", {}, step=1, declared=decl)
    check("list_documents ทำงานจริง ไม่ใช่ unknown", l1["status"] == "ok", l1.get("status"))
    check("นับเอกสารได้ 3 ฉบับ", l1.get("n") == 3, str(l1.get("n")))
    l2 = call_tool(ctx9, "list_documents", {"kind": "ห้องน้ำ"}, step=2, declared=decl)
    check("kind ผิด = error พร้อมค่าที่ใช้ได้",
          l2["status"] == "error" and "valid_kinds" in l2)
    g1 = call_tool(ctx9, "get_entities_by_type", {"type": "floodgate"}, step=3, declared=decl)
    check("เครื่องมือที่ถอดทิ้งแล้ว = unknown tool", g1["status"] == "error"
          and g1.get("kind") == "unknown_tool", str(g1.get("kind")))
    check("ไม่แกล้งทำงาน", "entities" not in g1)

    # ---- 12b. โทรมาตร: ต้องคืนค่าจริง คงที่ และบอกที่มาว่าเป็นของแต่ง
    print("[12b] โทรมาตร (sensor · น้ำ · อากาศ)")
    ctxs = fixture()
    w = call_tool(ctxs, "get_water_level", {"station_id": "WL-02"}, step=1, declared=decl)
    check("get_water_level คืน ok", w["status"] == "ok", w.get("status"))
    check("ประกาศว่าเป็นข้อมูลแต่ง", w.get("source") == "synthetic fixture")
    check("บอกเกณฑ์เตือนมาด้วย ไม่ใช่ค่าลอย", "threshold_warn" in w and "above_warning" in w)
    w2 = call_tool(ctxs, "get_water_level", {"station_id": "WL-02", "unit": "cm"},
                   step=2, declared=decl)
    check("แปลงหน่วยถูก m→cm", w2["value"] == round(w["value"] * 100, 2),
          f"{w['value']} vs {w2['value']}")
    w3 = call_tool(ctxs, "get_water_level", {"station_id": "ไม่มีจริง"}, step=3, declared=decl)
    check("station ไม่มี = error พร้อมรายชื่อที่ใช้ได้",
          w3["status"] == "error" and w3.get("valid_ids"))
    w4 = call_tool(ctxs, "get_water_level", {"station_id": "RN-01"}, step=4, declared=decl)
    check("สถานีวัดฝนไม่ใช่สถานีวัดระดับน้ำ = error", w4["status"] == "error")

    ls1 = call_tool(ctxs, "list_sensors", {}, step=5, declared=decl)
    check("list_sensors คืนทั้งหมด", ls1["status"] == "ok" and ls1["n"] == 7, str(ls1.get("n")))
    check("รายชื่อไม่แจกค่าที่อ่านได้ ต้องไปเรียก get_sensor_reading เอง",
          all("value" not in x for x in ls1["sensors"]))
    ls2 = call_tool(ctxs, "list_sensors", {"type": "humidity"}, step=6, declared=decl)
    check("กรองตามชนิดได้", ls2["status"] == "ok" and ls2["n"] == 1, str(ls2.get("n")))
    ls3 = call_tool(ctxs, "list_sensors", {"type": "ความชื้น"}, step=7, declared=decl)
    check("ชนิดผิด = error พร้อมค่าที่ใช้ได้",
          ls3["status"] == "error" and ls3.get("valid_types"))

    sr = call_tool(ctxs, "get_sensor_reading", {"sensor_id": "hm-01"}, step=8, declared=decl)
    check("sensor_id ไม่สนตัวพิมพ์", sr["status"] == "ok", sr.get("status"))
    check("อ่านค่าความชื้นได้ 87", sr["reading"]["value"] == 87.0, str(sr.get("reading")))

    fc = call_tool(ctxs, "get_weather_forecast", {"lat": 7.0, "lon": 100.5, "hours": 6},
                   step=9, declared=decl)
    check("พยากรณ์คืน ok", fc["status"] == "ok", fc.get("status"))
    check("ตัดตามช่วงเวลาที่ขอ", all(h["hour"] <= 6 for h in fc["forecast"]))
    check("มีฝน อุณหภูมิ ความชื้นครบ",
          all(k in fc["forecast"][0] for k in ("rain_mm", "temp_c", "humidity_pct")))
    fc2 = call_tool(ctxs, "get_weather_forecast", {"lat": "เจ็ด", "lon": 100.5},
                    step=10, declared=decl)
    check("lat ไม่ใช่ตัวเลข = error", fc2["status"] == "error")

    # ค่าคงที่จริง รันซ้ำต้องได้เท่าเดิม ไม่งั้น pass^k วัดความเสถียรของ fixture ปนเข้ามา
    again = call_tool(fixture(), "get_water_level", {"station_id": "WL-02"}, step=1, declared=decl)
    check("รันซ้ำได้ค่าเท่าเดิมเป๊ะ", again == w, "ค่าไม่คงที่")

    # ---- 12c. พิกัดสถานที่
    print("[12c] get_location · get_address")
    ctxp = fixture()
    g = call_tool(ctxp, "get_location", {"address": "ศาลาว่าการสมมติ"}, step=1, declared=decl)
    check("หาพิกัดได้", g["status"] == "ok" and "lat" in g and "lon" in g, g.get("status"))
    check("ประกาศว่าเป็นข้อมูลแต่ง", g.get("source") == "synthetic fixture")
    g2 = call_tool(ctxp, "get_location", {"address": "ประตูน้ำสมมติ"}, step=2, declared=decl)
    check("ชื่อกำกวม = error พร้อมตัวเลือก ไม่ใช่เดาเอาตัวแรก",
          g2["status"] == "error" and len(g2.get("candidates", [])) == 3, str(g2.get("status")))
    g3 = call_tool(ctxp, "get_location", {"address": "ดวงจันทร์"}, step=3, declared=decl)
    check("ไม่มีสถานที่นี้ = empty ไม่ใช่ error", g3["status"] == "empty", g3.get("status"))
    a = call_tool(ctxp, "get_address", {"lat": 7.0060, "lon": 100.4750}, step=4, declared=decl)
    check("พิกัดกลับเป็นสถานที่ได้", a["status"] == "ok", a.get("status"))
    check("ได้สถานที่เดิมกลับมา", a.get("nearest_place") == "ศาลาว่าการสมมติ",
          str(a.get("nearest_place")))
    check("ระยะเป็นศูนย์เพราะตรงจุด", a.get("distance_km") == 0.0, str(a.get("distance_km")))
    a2 = call_tool(ctxp, "get_address", {"lat": "เจ็ด", "lon": 100.4}, step=5, declared=decl)
    check("พิกัดไม่ใช่ตัวเลข = error", a2["status"] == "error")
    again = call_tool(fixture(), "get_location", {"address": "ศาลาว่าการสมมติ"},
                      step=1, declared=decl)
    check("รันซ้ำได้ค่าเท่าเดิม", again == g)

    # ---- 13. error injection
    print("[13] การเสียบความผิดพลาด")
    ctx10 = fixture()
    inj = transient_error_injector("rag_search", at_step=1)
    e1 = call_tool(ctx10, "rag_search", {"query": "งบประมาณ"}, injector=inj, step=1)
    check("ขั้นที่เสียบ = error", e1["status"] == "error", e1.get("status"))
    check("error บอกให้เรียกซ้ำได้", e1.get("retryable") is True)
    e2 = call_tool(ctx10, "rag_search", {"query": "งบประมาณ"}, injector=inj, step=2)
    check("เรียกซ้ำแล้วผ่าน", e2["status"] == "ok", e2.get("status"))

    # ---- 14. call log ครบ ใช้ให้คะแนนได้
    print("[14] บันทึกการเรียก")
    check("log ครบทุกครั้ง", len(ctx10.calls) == 2, str(len(ctx10.calls)))
    check("log มี step/name/args/result",
          all(k in ctx10.calls[0] for k in ("step", "name", "args", "result")))

    # ---- 15. ล้างสถานะข้ามรอบ ไม่งั้น case หลังเห็นของ case ก่อน
    print("[15] ล้างสถานะข้ามรอบ")
    ctx11 = fixture()
    call_tool(ctx11, "rag_search", {"query": "งบประมาณ"}, step=1)
    check("มีของค้างอยู่ก่อนล้าง", bool(ctx11.served_chunk_ids) and bool(ctx11.calls))
    ctx11.new_run()
    check("served_chunk_ids ถูกล้าง", not ctx11.served_chunk_ids)
    check("calls ถูกล้าง", not ctx11.calls)
    # รอบใหม่ต้องกุ chunk_id ไม่ได้ แม้จะเคยค้นเจอในรอบก่อน
    z = call_tool(ctx11, "rag_synthesize",
                  {"question": "งบเท่าไร", "chunk_ids": ["D2#003"]}, step=1)
    check("รอบใหม่ใช้ id ของรอบเก่าไม่ได้", z["status"] == "error", z.get("status"))

    # ---- 16. สายส่ง corpus → ToolContext ต้องพา `kind` ไปด้วย
    # 🔴 บั๊กจริง 2026-08-12: `Chunk` ไม่มีฟิลด์ `kind` ทั้งที่เอกสารประกาศไว้ครบ
    #    `runner.py` อ่านด้วย getattr(...,None) ได้ None ทุกตัว แล้วตัวกรอง scope
    #    ทิ้งทั้งคลัง คืน status "empty" ที่หน้าตาเหมือนค้นไม่เจอปกติ **746 call
    #    ทุกโมเดลรวมกันได้ ok เป็นศูนย์** และ gpt-oss-20b ถูกรายงานว่าตกเกลี้ยง
    #    ข้อ 14 ข้างบนทดสอบ tools_v2 ด้วย fixture ที่ใส่ kind มาให้เอง จึงไม่มีวันจับได้
    #    ต้องทดสอบจากคลังจริงเท่านั้น
    print("[16] สายส่ง corpus → ToolContext พา kind ไปครบ")
    try:
        import corpus as _corpus
        _c = _corpus.load_corpus()
        _kinds = {getattr(ch, "kind", "") for ch in _c.chunks}
        check("chunk จากคลังจริงมี kind ไม่ว่าง", _kinds - {""} != set(), str(_kinds))
        _ctx = ToolContext(
            chunks={ch.chunk_id: {"doc": ch.doc_id, "kind": getattr(ch, "kind", None),
                                  "title": ch.doc_title, "text": ch.text}
                    for ch in _c.chunks},
            web={})
        for _scope in ("all", "policy", "incident", "infrastructure"):
            _r = call_tool(_ctx, "rag_search",
                           {"query": "น้ำท่วม", "k": 5, "scope": _scope}, step=1)
            check(f"scope={_scope} ยังค้นเจอของ", _r["status"] == "ok", _r.get("status"))
            _ctx.new_run()
    except Exception as e:  # คลังว่างในเครื่องที่ยังไม่ได้ freeze ก็ไม่ควรทำ selftest ล้ม
        check("โหลดคลังจริงได้", False, repr(e)[:120])

    print(f"\n{'='*46}\nผ่าน {PASS} · ตก {FAIL}")
    if FAIL == 0:
        print("tools_v2 พร้อมใช้ — ต่อไปคือ probe_model.py บนเครื่องจริง")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
