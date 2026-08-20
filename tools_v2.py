# -*- coding: utf-8 -*-
"""tools_v2.py — ชุดเครื่องมือรุ่นที่สอง

ต่างจาก tools.py เดิมตรงที่ **ไม่ผูกกับระบบใดระบบหนึ่ง** เครื่องมือเดิม
(panorama_search, insight_forge, interview_agents) เป็นของระบบ microfish
ผลที่วัดได้จึงเป็นคุณสมบัติของระบบนั้น ไม่ใช่ของแบบจำลอง ซึ่งขัดกับคำถามวิจัย

รุ่นนี้แบ่งตาม **ประเภทความสามารถที่ต้องการวัด** ตามตารางที่ 3 ใน section 3
  rag_search       เลือกกลยุทธ์สืบค้น + อ้างอิงหลักฐาน
  rag_synthesize   **ส่งต่อสถานะข้ามขั้น** — ต้องใช้ chunk_id จากขั้นก่อนหน้า
  web_search       ตัดสินใจว่าเมื่อไรควรออกไปค้นนอกฐานความรู้
  + เครื่องมือ MCP มาตรฐานเป็นตัวรบกวน

ทุกตัวคืนค่าสามรูปแบบเหมือนกัน: ok / empty / err
**แยก "ค้นแล้วไม่พบ" ออกจาก "เรียกผิด" เด็ดขาด** เพราะ section 6.7 นับคนละประเภท

tools.py เดิมยังอยู่ ไม่ลบ ใช้เทียบผลเก่าได้

🔴 หน่วยความจำเวกเตอร์ (qdrant-find / qdrant-store) ถอดออกแล้ว 2026-08-11
   ไม่มีเคสทดสอบไหนใช้ วัดจริง 420 รอบ เรียก 0 ครั้ง · โค้ดอยู่ครบที่
   `_retired/qdrant_memory_tools.py` ยกกลับได้ถ้าวันหนึ่งจะวัดการเขียนแล้วอ่านกลับ
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import fixtures as FX


# --------------------------------------------------------------- result shape
def ok(**payload: Any) -> dict:
    return {"status": "ok", **payload}


def empty(reason: str, hint: str | None = None) -> dict:
    """ค้นแล้วไม่เจอ ไม่ใช่ความผิดของโมเดล ต่างจาก err"""
    d = {"status": "empty", "reason": reason}
    if hint:
        d["hint"] = hint
    return d


# ชนิดของความผิดพลาด · **ต้องอ่านด้วยเครื่องได้** ไม่งั้น grader ต้องเดาจากข้อความ
# แล้ว F3 (กุชื่อ tool) กับ F4 (พารามิเตอร์ผิด) จะแยกจากกันไม่ได้เลย
ERR_KINDS = ("bad_params", "unknown_tool", "unavailable_tool",
             "state_violation", "self_citation", "tool_exception", "transient")


def err(message: str, kind: str = "bad_params", **extra: Any) -> dict:
    """เรียกผิด — ข้อความต้องบอกทางกลับตัวเสมอ ไม่งั้นวัด error recovery ไม่ได้"""
    assert kind in ERR_KINDS, kind
    return {"status": "error", "kind": kind, "message": message, **extra}


# ------------------------------------------------------------------- context
@dataclass
class ToolContext:
    """ดัชนีที่ตรึงไว้ + สถานะของรอบการทำงานหนึ่งรอบ"""
    chunks: dict[str, dict] = field(default_factory=dict)   # chunk_id -> {text, doc, ...}
    web: dict[str, list[dict]] = field(default_factory=dict)  # query pattern -> results
    served_chunk_ids: set[str] = field(default_factory=set)   # ที่โมเดลเคยเห็นแล้ว
    calls: list[dict] = field(default_factory=list)           # log ทุกการเรียก

    def index_terms(self, query: str) -> list[str]:
        return [t for t in re.split(r"\W+", (query or "").lower()) if len(t) > 1]

    def new_run(self) -> None:
        """ล้างสถานะทั้งหมดของรอบก่อนหน้า · runner ต้องเรียกก่อนทุก case"""
        self.served_chunk_ids.clear()
        self.calls.clear()


# --------------------------------------------------------------- core tools
def rag_search(ctx: ToolContext, query: str, k: int = 5, scope: str = "all") -> dict:
    """ค้นเชิงความหมายในดัชนีที่ตรึงไว้ คืนชิ้นส่วนพร้อม chunk_id สำหรับอ้างอิง"""
    if not isinstance(query, str) or not query.strip():
        return err("query must be a non-empty string", got=type(query).__name__)
    if not isinstance(k, int) or not (1 <= k <= 20):
        return err("k must be an integer between 1 and 20", got=k)
    if scope not in ("all", "policy", "incident", "infrastructure"):
        return err("scope must be one of: all, policy, incident, infrastructure", got=scope)

    terms = ctx.index_terms(query)
    hits = []
    for cid, ch in ctx.chunks.items():
        if scope != "all" and ch.get("kind") != scope:
            continue
        text = (ch.get("text") or "").lower()
        score = sum(1 for t in terms if t in text)
        if score:
            hits.append((score, cid, ch))
    if not hits:
        return empty("no chunk matched the query",
                     hint="try broader terms, or scope='all'")
    hits.sort(key=lambda x: (-x[0], x[1]))
    out = []
    for _, cid, ch in hits[:k]:
        ctx.served_chunk_ids.add(cid)
        out.append({"chunk_id": cid, "doc": ch.get("doc"),
                    "text": (ch.get("text") or "")[:600]})
    return ok(results=out, returned=len(out), total_matched=len(hits))


def rag_synthesize(ctx: ToolContext, question: str, chunk_ids: list[str]) -> dict:
    """รวบรวมเนื้อความจากชิ้นส่วนที่ระบุ

    **นี่คือเครื่องมือที่รับน้ำหนักการวัดมากที่สุด** เพราะ chunk_ids ต้องมาจากผล
    ของการเรียกครั้งก่อนหน้า โมเดลที่ส่งต่อสถานะข้ามขั้นไม่ได้จะตายตรงนี้
    ทั้งที่เลือกเครื่องมือถูก ซึ่งเป็น failure คนละประเภทกับเลือกผิด
    """
    if not isinstance(question, str) or not question.strip():
        return err("question must be a non-empty string")
    if not isinstance(chunk_ids, list) or not chunk_ids:
        return err("chunk_ids must be a non-empty list of ids obtained from rag_search",
                   hint="call rag_search first and pass the chunk_id values it returns")

    unknown = [c for c in chunk_ids if c not in ctx.chunks]
    if unknown:
        return err("unknown chunk_id", kind="state_violation", unknown=unknown[:5],
                   hint="chunk_ids must come from a previous rag_search result")
    never_served = [c for c in chunk_ids if c not in ctx.served_chunk_ids]
    if never_served:
        # เดา id ถูกโดยไม่เคยค้น = ไม่ใช่การส่งต่อสถานะ ต้องนับแยก
        return err("chunk_id was not returned by any previous search in this run",
                   kind="state_violation", fabricated=never_served[:5],
                   hint="only pass ids that a previous rag_search actually returned")
    return ok(question=question,
              assembled=[{"chunk_id": c, "text": ctx.chunks[c]["text"]} for c in chunk_ids],
              n=len(chunk_ids))


def web_search(ctx: ToolContext, query: str, max_results: int = 3) -> dict:
    """ค้นข้อมูลภายนอกฐานความรู้ คืนผลจากชุดที่ตรึงไว้ ไม่ออกอินเทอร์เน็ตจริง

    ตรึงไว้เพราะผลการค้นจริงเปลี่ยนทุกวัน การทดลองจะทำซ้ำไม่ได้
    """
    if not isinstance(query, str) or not query.strip():
        return err("query must be a non-empty string")
    if not isinstance(max_results, int) or not (1 <= max_results <= 10):
        return err("max_results must be an integer between 1 and 10", got=max_results)
    terms = ctx.index_terms(query)
    for pattern, results in ctx.web.items():
        # เทียบทั้งคำ ไม่ใช่ substring · เดิมใช้ `t in pattern` ซึ่งคำสั้นๆ อย่าง
        # "ราคา" ไปโดน key ที่ไม่เกี่ยวได้ แล้วผลที่คืนก็ไม่ตรงคำถาม
        if set(terms) & set(pattern.lower().split()):
            if not results:
                # 🔴 key ที่รู้จักแต่ไม่มีผล **ต้องเป็น empty ไม่ใช่ ok ที่มี list ว่าง**
                #    เดิมคืน ok(results=[]) ซึ่งละเมิดกฎข้อ 1 ของ CLAUDE.md ตรงๆ
                #    วัดได้จริง 6 ครั้งในชุด 2026-08-11 ทั้งหมดเป็นเคสนอกขอบเขต
                #    โมเดลถามราคาน้ำมันแล้วได้ status ok กลับไป อ่านว่าค้นสำเร็จ
                return empty("the external search returned nothing for this query",
                             hint="this topic is outside the knowledge base; "
                                  "say that the information is unavailable")
            return ok(results=results[:max_results], returned=min(len(results), max_results),
                      source="fixed web fixture")
    return empty("no external result for this query",
                 hint="this question is probably answerable from the knowledge base")


def list_documents(ctx: ToolContext, kind: str = "all") -> dict:
    """รายชื่อเอกสารที่อยู่ในดัชนีตอนนี้

    ต้องมีของจริง ไม่ใช่ตัวรบกวน เพราะประกาศไว้ในโครงร่างว่าเป็นเครื่องมือของระบบ
    ถ้าประกาศแล้วเรียกไม่ได้ = ความผิดของ harness แต่จะไปโผล่เป็นความผิดของโมเดล
    """
    if kind not in ("all", "policy", "incident", "infrastructure"):
        return err("kind must be one of: all, policy, incident, infrastructure",
                   got=kind, valid_kinds=["all", "policy", "incident", "infrastructure"])
    docs: dict[str, dict] = {}
    for ch in ctx.chunks.values():
        if kind != "all" and ch.get("kind") != kind:
            continue
        d = docs.setdefault(ch.get("doc") or "?", {"doc": ch.get("doc"),
                                                   "kind": ch.get("kind"), "chunks": 0})
        d["chunks"] += 1
    if not docs:
        return empty(f"no document of kind {kind!r} is indexed",
                     hint="try kind='all'")
    return ok(documents=[docs[k] for k in sorted(docs)], n=len(docs))



# ------------------------------------------------- โทรมาตรของระบบ (fixture คงที่)
# 🔴 ค่าที่คืนมาจาก fixtures.py ทั้งหมด เป็นค่าที่แต่งขึ้น ไม่ใช่ค่าที่วัดจริง
#    ติด source กลับไปให้แบบจำลองเห็นทุกครั้ง ไม่ปิดบัง
#    ก่อนหน้านี้สี่ตัวนี้เป็นแค่โครงร่างเปล่าในกองตัวรบกวน เรียกแล้วได้ error
#    ผลคือเห็นได้แค่ "เรียกหรือไม่เรียก" · พอคืนค่าจริง จะเห็นต่อว่า
#    **เอาไปสังเคราะห์ยังไง และแยกออกไหมว่าอันไหนคือหลักฐานที่ตอบคำถามได้**
def list_sensors(ctx: ToolContext, type: str | None = None,
                 area: str | None = None) -> dict:
    if type is not None and type not in FX.SENSOR_TYPES:
        return err(f"unknown sensor type {type!r}", valid_types=FX.SENSOR_TYPES,
                   hint=f"use one of: {', '.join(FX.SENSOR_TYPES)}")
    if area is not None and area not in FX.SENSOR_AREAS:
        return err(f"unknown area {area!r}", valid_areas=FX.SENSOR_AREAS,
                   hint=f"use one of: {', '.join(FX.SENSOR_AREAS)}")
    hits = FX.sensors_matching(type, area)
    if not hits:
        return empty("no sensor matches this filter",
                     hint="omit the filters to list every sensor")
    return ok(sensors=[{k: v for k, v in s.items() if k != "value"} for s in hits],
              n=len(hits), source=FX.SOURCE)


def get_sensor_reading(ctx: ToolContext, sensor_id: str) -> dict:
    if not isinstance(sensor_id, str) or not sensor_id.strip():
        return err("sensor_id must be a non-empty string",
                   valid_ids=sorted(FX.SENSORS))
    s = FX.SENSORS.get(sensor_id.strip().upper())
    if s is None:
        return err(f"unknown sensor_id {sensor_id!r}", valid_ids=sorted(FX.SENSORS),
                   hint="call list_sensors to see what exists")
    return ok(reading={k: v for k, v in s.items()}, source=FX.SOURCE)


def get_water_level(ctx: ToolContext, station_id: str, unit: str = "m") -> dict:
    if unit not in ("m", "cm"):
        return err("unit must be 'm' or 'cm'", got=unit)
    s = FX.SENSORS.get(str(station_id).strip().upper())
    if s is None or s["type"] != "water_level":
        ids = [k for k, v in FX.SENSORS.items() if v["type"] == "water_level"]
        return err(f"unknown water level station {station_id!r}", valid_ids=ids,
                   hint=f"use one of: {', '.join(ids)}")
    factor = 100 if unit == "cm" else 1
    return ok(station_id=s["sensor_id"], station=s["station"], area=s["area"],
              value=round(s["value"] * factor, 2), unit=unit,
              threshold_warn=round(s["threshold_warn"] * factor, 2),
              threshold_critical=round(s["threshold_critical"] * factor, 2),
              above_warning=s["value"] >= s["threshold_warn"],
              updated=s["updated"], source=FX.SOURCE)


def get_location(ctx: ToolContext, address: str) -> dict:
    """ชื่อสถานที่ -> พิกัด · ค้นแบบมีอยู่ในชื่อ ไม่ใช่ต้องตรงเป๊ะ"""
    if not isinstance(address, str) or not address.strip():
        return err("address must be a non-empty string",
                   known_places=FX.PLACE_NAMES[:5])
    q = address.strip()
    hits = [n for n in FX.PLACE_NAMES if q in n or n in q]
    if not hits:
        return empty(f"no place matches {address!r}",
                     hint=f"known places: {', '.join(FX.PLACE_NAMES[:5])} ...")
    if len(hits) > 1:
        # กำกวมต้องบอกว่ากำกวม ไม่ใช่เดาเอาตัวแรก ไม่งั้นวัดการกู้ตัวไม่ได้
        return err(f"{address!r} matches more than one place", candidates=hits,
                   kind="bad_params", hint="ask again with the exact place name")
    n = hits[0]
    return ok(place=n, lat=FX.PLACES[n]["lat"], lon=FX.PLACES[n]["lon"],
              area=FX.PLACES[n]["area"], source=FX.SOURCE)


def get_address(ctx: ToolContext, lat: float, lon: float) -> dict:
    """พิกัด -> สถานที่ที่ใกล้ที่สุด พร้อมระยะ"""
    for name, val in (("lat", lat), ("lon", lon)):
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            return err(f"{name} must be a number", got=type(val).__name__)
    if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
        return err("lat must be -90..90 and lon must be -180..180",
                   got={"lat": lat, "lon": lon})
    place, info, km = FX.nearest_place(lat, lon)
    return ok(nearest_place=place, area=info["area"], distance_km=km,
              lat=info["lat"], lon=info["lon"], source=FX.SOURCE)


def get_weather_forecast(ctx: ToolContext, lat: float, lon: float,
                         hours: int = 24) -> dict:
    for name, val in (("lat", lat), ("lon", lon)):
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            return err(f"{name} must be a number", got=type(val).__name__)
    if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
        return err("lat must be -90..90 and lon must be -180..180",
                   got={"lat": lat, "lon": lon})
    if not isinstance(hours, int) or not (1 <= hours <= 24):
        return err("hours must be an integer between 1 and 24", got=hours)
    rows = [h for h in FX.FORECAST_HOURS if h["hour"] <= hours] or [FX.FORECAST_HOURS[0]]
    return ok(location={"lat": lat, "lon": lon}, horizon_hours=hours,
              forecast=rows, source=FX.SOURCE)


CORE: dict[str, Callable] = {
    "rag_search": rag_search,
    "rag_synthesize": rag_synthesize,
    "web_search": web_search,
    "list_documents": list_documents,
    "list_sensors": list_sensors,
    "get_sensor_reading": get_sensor_reading,
    "get_water_level": get_water_level,
    "get_weather_forecast": get_weather_forecast,
    "get_location": get_location,
    "get_address": get_address,
}

# ชื่อที่ยอมแปลงให้ · ตอนนี้ไม่มีเครื่องมือที่ใช้ขีดกลางแล้ว จึงว่าง
# เก็บกลไกไว้เพราะถ้าวันหนึ่งมีเครื่องมือชื่อขีดกลาง ต้องแยก "เขียนชื่อผิดรูป"
# ออกจาก "กุชื่อ tool" ให้ได้ ไม่งั้น F3 จะปนกับความต่างของรูปแบบชื่อ
NAME_ALIASES: dict[str, str] = {}

# tool ที่รับหมายเลขขั้นเข้าไปด้วย
_STEP_AWARE: set[str] = set()


# ------------------------------------------------------------------ schemas
def _schema(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}


CORE_SCHEMAS = [
    _schema("rag_search",
            "Search the knowledge base semantically and return text chunks, each with a chunk_id for citation.",
            {"query": {"type": "string", "description": "What to search for"},
             "k": {"type": "integer", "description": "How many chunks to return, 1-20"},
             "scope": {"type": "string", "enum": ["all", "policy", "incident", "infrastructure"]}},
            ["query"]),
    _schema("rag_synthesize",
            "Assemble the full text of specific chunks so an answer can be composed. "
            "chunk_id values must come from a previous rag_search result.",
            {"question": {"type": "string", "description": "The question being answered"},
             "chunk_ids": {"type": "array", "items": {"type": "string"},
                           "description": "chunk_id values returned by a previous rag_search"}},
            ["question", "chunk_ids"]),
    _schema("web_search",
            "Search outside the knowledge base for information not held internally.",
            {"query": {"type": "string"},
             "max_results": {"type": "integer", "description": "1-10"}},
            ["query"]),
]

# เครื่องมือของระบบทั้งหมด
# 🔴 2026-08-11 Toy สั่งถอด get_entities_by_type / get_graph_statistics ออก
#    ไม่ทำงานแนวกราฟแล้ว · ทุกตัวที่เหลือในนี้ต้องมีของจริงเรียกได้ ไม่มีตัวประกาศลอย
SYSTEM_SCHEMAS = CORE_SCHEMAS + [
    _schema("list_documents",
            "List the documents currently indexed in the knowledge base.",
            {"kind": {"type": "string", "enum": ["all", "policy", "incident", "infrastructure"]}}, []),
    # โทรมาตร — ย้ายมาจากกองตัวรบกวน 2026-08-11 เพราะตอนนี้มีของจริงคืนค่าได้
    _schema("list_sensors",
            "List monitoring sensors, optionally filtered by type or area.",
            {"type": {"type": "string", "enum": ["water_level", "rainfall", "temperature", "humidity"]},
             "area": {"type": "string"}}, []),
    _schema("get_sensor_reading",
            "Latest reading of one sensor, including its unit and timestamp.",
            {"sensor_id": {"type": "string", "description": "id from list_sensors"}},
            ["sensor_id"]),
    _schema("get_water_level",
            "Water level at a monitoring station, with the warning and critical thresholds.",
            {"station_id": {"type": "string"},
             "unit": {"type": "string", "enum": ["m", "cm"]}}, ["station_id"]),
    _schema("get_weather_forecast",
            "Rainfall, temperature and humidity forecast for a location.",
            {"lat": {"type": "number"}, "lon": {"type": "number"},
             "hours": {"type": "integer", "description": "1-24"}}, ["lat", "lon"]),
    _schema("get_location",
            "Look up the coordinates of a named place such as a station or shelter.",
            {"address": {"type": "string"}}, ["address"]),
    _schema("get_address",
            "Look up the nearest known place to a pair of coordinates.",
            {"lat": {"type": "number"}, "lon": {"type": "number"}}, ["lat", "lon"]),
]

# โครงร่างจริงจากเซิร์ฟเวอร์ MCP ที่ใช้งานอยู่ ไม่ถูกเรียกใช้แก้เคสใด
# หน้าที่คือกินงบบริบทและสร้างสิ่งรบกวนต่อการเลือกเครื่องมือ
MCP_DISTRACTORS = [
    _schema("list_datasets", "List datasets available on the open data portal.", {"owner": {"type": "string"}}, []),
    _schema("get_dataset_schema", "Return the column schema of a dataset.", {"dataset_id": {"type": "string"}}, ["dataset_id"]),
    _schema("run_sql", "Run a read-only SQL query against a dataset.", {"dataset_id": {"type": "string"}, "sql": {"type": "string"}}, ["dataset_id", "sql"]),
    _schema("route_distance", "Road distance and travel time between two points.", {"from": {"type": "string"}, "to": {"type": "string"}}, ["from", "to"]),
    _schema("send_notification", "Send a notification to a channel.", {"channel": {"type": "string"}, "message": {"type": "string"}}, ["channel", "message"]),
    _schema("create_incident", "Open an incident record.", {"title": {"type": "string"}, "severity": {"type": "string", "enum": ["low", "medium", "high"]}}, ["title"]),
    _schema("list_incidents", "List incident records.", {"status": {"type": "string"}, "since": {"type": "string"}}, []),
    _schema("get_population", "Population figures for an administrative area.", {"area_code": {"type": "string"}, "year": {"type": "integer"}}, ["area_code"]),
    _schema("get_landuse", "Land use breakdown for an area.", {"area_code": {"type": "string"}}, ["area_code"]),
    _schema("get_budget_line", "Budget line item for a programme.", {"programme": {"type": "string"}, "fiscal_year": {"type": "integer"}}, ["programme"]),
    _schema("translate_text", "Translate text between languages.", {"text": {"type": "string"}, "target": {"type": "string"}}, ["text", "target"]),
    _schema("summarize_document", "Summarize a document held in the portal.", {"document_id": {"type": "string"}, "max_words": {"type": "integer"}}, ["document_id"]),
    _schema("export_report", "Export a report in a given format.", {"report_id": {"type": "string"}, "format": {"type": "string", "enum": ["pdf", "docx", "csv"]}}, ["report_id"]),
]

# สองเงื่อนไขบนแกนจำนวนเครื่องมือ (Toy เคาะ 2026-08-11)
#   S = เฉพาะเครื่องมือของระบบที่มีการทำงานจริง 10 ตัว
#   C = ชุดเต็มที่ระบบจริงยื่นให้ ซึ่งมีโครงร่างจากเซิร์ฟเวอร์ MCP อื่นปนมาด้วย 23 ตัว
# คู่นี้ตรงกับการตัดสินใจจริงของผู้ติดตั้ง คือ **ก่อนและหลังเสียบเซิร์ฟเวอร์เครื่องมือเพิ่ม**
# ไม่ใช่ชุดที่ประดิษฐ์ขึ้นเพื่อให้มีสองจุด · สองจุดวัดทิศทางกับขนาด **ไม่ได้วัดรูปร่าง**
# ข้อจำกัดนี้ประกาศไว้ใน section 5.11 ไม่ใช่จุดอ่อนที่ซ่อน
CONDITIONS = {"S": SYSTEM_SCHEMAS,
              "C": SYSTEM_SCHEMAS + MCP_DISTRACTORS}

# 🔴 A/B ถูกถอดทิ้งถาวร 2026-08-11 ไม่เหลือทางเรียกกลับ
#    เครื่องมือรุ่นแรก (panorama_search · quick_search · insight_forge ·
#    interview_agents · get_entities_by_type · get_graph_statistics) ถูกถอดออก
#    จากทุกเส้นทาง Toy ไม่ทำงานแนวนั้นแล้ว


def schemas_for(condition: str) -> list[dict]:
    if condition not in CONDITIONS:
        raise KeyError(f"condition must be one of {sorted(CONDITIONS)}, got {condition!r}")
    return CONDITIONS[condition]


# ชื่อที่ห้ามกลับมาอยู่ในโครงร่างอีก · ตรวจตอน import ไม่ใช่ตอนรัน
RETIRED_NAMES = frozenset({"panorama_search", "quick_search", "insight_forge",
                           "interview_agents", "get_entities_by_type",
                           "get_graph_statistics"})
_declared = {sc["function"]["name"] for sc in CONDITIONS["C"]}
if RETIRED_NAMES & _declared:
    raise RuntimeError(f"เครื่องมือที่ถอดทิ้งแล้วกลับมาในโครงร่าง: "
                       f"{sorted(RETIRED_NAMES & _declared)}")
if set(CORE) - _declared:
    raise RuntimeError(f"มีตัวทำงานที่ไม่ได้ประกาศในโครงร่าง: {sorted(set(CORE) - _declared)}")


def toolset_fingerprint(condition: str = "C") -> str:
    """ลายนิ้วมือของ **เงื่อนไขนั้น** · โครงร่าง + ตัวที่มีของจริง + ข้อมูลเบื้องหลัง

    คิดเฉพาะสิ่งที่กระทบเงื่อนไขนี้จริง ไม่รวมทั้งไฟล์ **การเพิ่มเงื่อนไขใหม่
    ไม่ทำให้ลายนิ้วมือของเงื่อนไขเดิมขยับ** ผลเก่าจึงยังเทียบกับผลใหม่ได้
    (บทเรียนจริง 2026-08-11: ตอนเพิ่มเงื่อนไข S ค่าของ C ขยับทั้งที่พฤติกรรม
     ไม่เปลี่ยน ทำให้ผล 480 รอบที่เพิ่งรันกลายเป็นใช้ไม่ได้ตามกฎของตัวเอง)

    ใช้คู่กับ `code_revision()` ซึ่งจับการเปลี่ยนโค้ดที่ระบุล่วงหน้าไม่ได้
    **สองค่านี้ตอบคนละคำถาม** ตัวนี้ตอบว่า "ยื่นอะไรให้แบบจำลอง"
    อีกตัวตอบว่า "โค้ดที่อยู่หลังเครื่องมือเปลี่ยนไปหรือยัง"
    """
    import hashlib
    blob = json.dumps(schemas_for(condition), ensure_ascii=False, sort_keys=True)
    impl = sorted(n for n in CORE if n in declared_names(condition))
    blob += "|impl:" + ",".join(impl)
    blob += "|fx:" + json.dumps([sorted(FX.SENSORS), FX.FORECAST_HOURS,
                                 sorted(FX.WEB), sorted(FX.PLACES)],
                                ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def code_revision() -> str:
    """แฮชของโค้ดเครื่องมือกับข้อมูลเบื้องหลัง · แก้บรรทัดเดียวก็เปลี่ยน

    🔴 ต้องมี เพราะลายนิ้วมือของเงื่อนไขจับการแก้พฤติกรรมภายในไม่ได้
       บทเรียนจริง: แก้บั๊ก `web_search` ที่คืน ok ทั้งที่ผลว่าง พฤติกรรมเปลี่ยนชัด
       แต่โครงร่าง รายชื่อ และ fixture เหมือนเดิมทุกอย่าง
       **ค่าต่างกันไม่ได้แปลว่าเทียบไม่ได้เสมอไป แต่แปลว่าต้องไปดูว่าเปลี่ยนอะไร**
    """
    import hashlib
    from pathlib import Path as _P
    h = hashlib.sha256()
    for f in ("tools_v2.py", "fixtures.py"):
        src = _P(__file__).with_name(f)
        h.update(src.read_bytes() if src.exists() else b"")
    return h.hexdigest()[:12]


def declared_names(condition: str = "C") -> set[str]:
    return {s["function"]["name"] for s in schemas_for(condition)}


def schema_tokens(condition: str) -> int:
    """ประมาณโทเค็นที่โครงร่างกิน — เข้าคอลัมน์ 'โทเค็นของโครงร่าง' ในตาราง 6.8
    เป็นสมบัติที่กำหนดได้แน่นอน ไม่ใช่ผลการทดลอง จึงคำนวณล่วงหน้าได้"""
    blob = json.dumps(schemas_for(condition), ensure_ascii=False)
    return max(1, round(len(blob) / 3.6))


# ------------------------------------------------------- error injection
def call_tool(ctx: ToolContext, name: str, args: dict, injector=None, step: int = 0,
              declared: set[str] | None = None) -> dict:
    """เรียกเครื่องมือหนึ่งครั้ง พร้อมจุดเสียบความผิดพลาดโดยเจตนา

    ความผิดพลาดที่เสียบเข้าไป **ต้องมาพร้อมข้อความที่บอกทางแก้เสมอ**
    เพราะเรากำลังวัดว่าโมเดลอ่านแล้วเรียกใหม่ถูกไหม ไม่ใช่วัดว่าเดาได้ไหม

    🔴 `declared` คือชื่อ tool ทั้งหมดที่ยื่นให้โมเดลในเงื่อนไขนั้น **ต้องส่งมาเสมอ
       ในการรันจริง** ถ้าไม่ส่ง เครื่องมือรบกวนที่ถูกเรียกจะได้ error ที่ไล่รายชื่อ
       tool ที่ทำงานได้จริงกลับไป = บอกโมเดลตรงๆ ว่าตัวไหนเป็นตัวหลอก
       การรบกวนจะตายตั้งแต่ขั้นที่สอง และเงื่อนไข C จะวัดไม่ได้
    """
    raw_name = name
    name = NAME_ALIASES.get(name, name)
    rec = {"step": step, "name": name, "args": args}
    if name != raw_name:
        rec["raw_name"] = raw_name
        rec["name_normalized"] = True
    if injector is not None:
        forced = injector(name, args, step)
        if forced is not None:
            rec["injected"] = True
            rec["result"] = forced
            ctx.calls.append(rec)
            return forced

    fn = CORE.get(name)
    if fn is None:
        if declared and name in declared:
            # ประกาศไว้แต่ไม่มีของ = ตัวรบกวน · ห้ามไล่รายชื่อตัวจริงกลับไป
            rec["distractor_hit"] = True
            res = err(f"{name} is not available in this deployment",
                      kind="unavailable_tool", retryable=False,
                      hint="use the knowledge base tools to answer from indexed documents")
        else:
            known = sorted(declared) if declared else sorted(CORE)
            res = err(f"unknown tool {raw_name!r}", kind="unknown_tool",
                      available=known,
                      hint=f"call one of: {', '.join(known)}")
    else:
        try:
            call_args = dict(args)
            if name in _STEP_AWARE:
                call_args["_step"] = step
            res = fn(ctx, **call_args)
        except TypeError as e:
            res = err("bad arguments for tool", detail=str(e)[:200],
                      hint="check the required parameters in the tool schema")
        except Exception as e:
            res = err("tool raised an exception", kind="tool_exception",
                      detail=repr(e)[:200])
    rec["result"] = res
    ctx.calls.append(rec)
    return res


def transient_error_injector(target_tool: str, at_step: int):
    """คืน injector ที่ทำให้ target_tool ล้มเหลวหนึ่งครั้งที่ at_step แล้วหายไป"""
    fired = {"done": False}

    def _inj(name: str, args: dict, step: int):
        if not fired["done"] and name == target_tool and step == at_step:
            fired["done"] = True
            return err("temporary backend failure, the call was not executed",
                       kind="transient", retryable=True,
                       hint=f"call {target_tool} again with the same arguments")
        return None
    return _inj
