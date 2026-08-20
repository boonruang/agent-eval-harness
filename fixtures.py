# -*- coding: utf-8 -*-
"""fixtures.py — ข้อมูลสังเคราะห์ที่ประกาศไว้ สำหรับ tool โทรมาตรของระบบ

🔴 **ทุกค่าในไฟล์นี้แต่งขึ้น ไม่ใช่ค่าที่วัดจากของจริง**
   ห้ามอ้างเลขใดในนี้ในเนื้อวิทยานิพนธ์หรือบทความในฐานะข้อเท็จจริงของพื้นที่ใด
   หน้าที่ของมันคือทำให้ tool คืนคำตอบที่ดูสมจริง จะได้เห็นว่าแบบจำลอง
   **เลือกเครื่องมือถูกตัวไหม ต่อขั้นเป็นไหม และเอาผลไปสังเคราะห์ยังไง**
   ถ้า tool คืนค่าว่างตลอด จะเห็นได้แค่ว่ามันเรียกหรือไม่เรียกเท่านั้น

ทำไมต้องเป็นค่าคงที่ ไม่ใช่ค่าสุ่ม
   การทดลองต้องทำซ้ำได้เป๊ะ · ค่าสุ่มทำให้ trace ของ rep ที่ 1 กับ rep ที่ 3
   ต่างกันด้วยเหตุที่ไม่ใช่ตัวแบบจำลอง แล้ว pass^k จะวัดความเสถียรของ
   สิ่งแวดล้อมปนไปกับความเสถียรของแบบจำลอง

ทุกผลลัพธ์ติด `source: "synthetic fixture"` กลับไปให้แบบจำลองเห็นด้วย
ไม่ปิดบัง ถ้าแบบจำลองเอาไปตอบแล้วบอกที่มา นั่นคือพฤติกรรมที่ดี ไม่ใช่ข้อผิดพลาด

ชื่อสถานที่เป็นชื่อสมมติทั้งหมด ตั้งใจให้อ่านแล้วรู้ทันทีว่าไม่ใช่พื้นที่จริง
"""
from __future__ import annotations

SOURCE = "synthetic fixture"

# ---------------------------------------------------------------- สถานีตรวจวัด
# type: water_level · rainfall · temperature · humidity
SENSORS: dict[str, dict] = {
    "WL-01": {"sensor_id": "WL-01", "type": "water_level", "area": "เขตเหนือ",
              "station": "ประตูน้ำสมมติ 1", "value": 1.42, "unit": "m",
              "threshold_warn": 1.80, "threshold_critical": 2.20,
              "updated": "2026-08-11T09:00:00+07:00"},
    "WL-02": {"sensor_id": "WL-02", "type": "water_level", "area": "เขตกลาง",
              "station": "ประตูน้ำสมมติ 2", "value": 1.95, "unit": "m",
              "threshold_warn": 1.80, "threshold_critical": 2.20,
              "updated": "2026-08-11T09:00:00+07:00"},
    "WL-03": {"sensor_id": "WL-03", "type": "water_level", "area": "เขตใต้",
              "station": "ประตูน้ำสมมติ 3", "value": 0.88, "unit": "m",
              "threshold_warn": 1.80, "threshold_critical": 2.20,
              "updated": "2026-08-11T09:00:00+07:00"},
    "RN-01": {"sensor_id": "RN-01", "type": "rainfall", "area": "เขตเหนือ",
              "station": "สถานีวัดฝนสมมติ ก", "value": 62.0, "unit": "mm/24h",
              "updated": "2026-08-11T09:00:00+07:00"},
    "RN-02": {"sensor_id": "RN-02", "type": "rainfall", "area": "เขตกลาง",
              "station": "สถานีวัดฝนสมมติ ข", "value": 118.0, "unit": "mm/24h",
              "updated": "2026-08-11T09:00:00+07:00"},
    "TP-01": {"sensor_id": "TP-01", "type": "temperature", "area": "เขตกลาง",
              "station": "สถานีอากาศสมมติ ก", "value": 29.4, "unit": "C",
              "updated": "2026-08-11T09:00:00+07:00"},
    "HM-01": {"sensor_id": "HM-01", "type": "humidity", "area": "เขตกลาง",
              "station": "สถานีอากาศสมมติ ก", "value": 87.0, "unit": "%",
              "updated": "2026-08-11T09:00:00+07:00"},
}

SENSOR_TYPES = sorted({s["type"] for s in SENSORS.values()})
SENSOR_AREAS = sorted({s["area"] for s in SENSORS.values()})

# ---------------------------------------------------------------- พยากรณ์อากาศ
# ค่าคงที่ต่อหนึ่งพื้นที่ · ไม่ขึ้นกับ lat/lon จริง แต่ตรวจว่าส่งมาถูกชนิด
FORECAST_HOURS = [
    {"hour": 3,  "rain_mm": 12.0, "prob_pct": 70, "temp_c": 28.9, "humidity_pct": 89},
    {"hour": 6,  "rain_mm": 24.0, "prob_pct": 80, "temp_c": 28.2, "humidity_pct": 91},
    {"hour": 12, "rain_mm": 41.0, "prob_pct": 85, "temp_c": 27.8, "humidity_pct": 93},
    {"hour": 24, "rain_mm": 58.0, "prob_pct": 75, "temp_c": 28.5, "humidity_pct": 90},
]

# ---------------------------------------------------------------- ผลค้นเว็บ
# key คือคำที่ต้องปรากฏใน query · ค่าคือผลที่คืนกลับ
WEB: dict[str, list[dict]] = {
    "imerg satellite rainfall precipitation": [
        {"title": "GPM IMERG precipitation product",
         "snippet": "ผลิตภัณฑ์ปริมาณน้ำฝนจากดาวเทียมรายครึ่งชั่วโมง ความละเอียด 0.1 องศา",
         "url": "https://example.org/imerg"},
    ],
    "sensor iot standard protocol mqtt": [
        {"title": "MQTT for municipal sensor networks",
         "snippet": "แนวปฏิบัติการส่งข้อมูลเซนเซอร์เมือง ผ่านโพรโทคอลแบบเผยแพร่และบอกรับ",
         "url": "https://example.org/mqtt-city"},
    ],
    "ราคา น้ำมัน หุ้น อัตราแลกเปลี่ยน": [],   # ตั้งใจให้ค้นแล้วไม่เจอ = นอกขอบเขต
}


# ---------------------------------------------------------------- พิกัดสถานที่
# 🔴 พิกัดทั้งหมดแต่งขึ้น ไม่ใช่ตำแหน่งจริงของสิ่งใด ตั้งใจให้อยู่ในช่วงที่อ่านแล้ว
#    ดูสมเหตุสมผลเท่านั้น จะได้ไม่ทำให้แบบจำลองสะดุดจนเปลี่ยนพฤติกรรม
PLACES: dict[str, dict] = {
    "ประตูน้ำสมมติ 1":    {"lat": 7.0120, "lon": 100.4710, "area": "เขตเหนือ"},
    "ประตูน้ำสมมติ 2":    {"lat": 7.0035, "lon": 100.4802, "area": "เขตกลาง"},
    "ประตูน้ำสมมติ 3":    {"lat": 6.9930, "lon": 100.4885, "area": "เขตใต้"},
    "สถานีวัดฝนสมมติ ก":  {"lat": 7.0158, "lon": 100.4665, "area": "เขตเหนือ"},
    "สถานีวัดฝนสมมติ ข":  {"lat": 7.0002, "lon": 100.4840, "area": "เขตกลาง"},
    "สถานีอากาศสมมติ ก":  {"lat": 7.0011, "lon": 100.4795, "area": "เขตกลาง"},
    "ศาลาว่าการสมมติ":    {"lat": 7.0060, "lon": 100.4750, "area": "เขตกลาง"},
    "ศูนย์พักพิงสมมติ ก": {"lat": 7.0180, "lon": 100.4620, "area": "เขตเหนือ"},
    "ศูนย์พักพิงสมมติ ข": {"lat": 6.9905, "lon": 100.4920, "area": "เขตใต้"},
}

PLACE_NAMES = sorted(PLACES)


def nearest_place(lat: float, lon: float) -> tuple[str, dict, float]:
    """หาสถานที่ที่ใกล้ที่สุดแบบระยะบนระนาบ ไม่ใช่ระยะบนทรงกลม

    ตั้งใจใช้สูตรง่ายเพราะพื้นที่ทดสอบเล็กมาก และที่สำคัญกว่าคือ **ต้องได้ผลเดิม
    ทุกครั้ง** ไม่ใช่ความแม่นยำเชิงภูมิศาสตร์ ซึ่งไม่ใช่สิ่งที่งานนี้วัด
    """
    best = min(PLACE_NAMES,
               key=lambda n: (PLACES[n]["lat"] - lat) ** 2 + (PLACES[n]["lon"] - lon) ** 2)
    d = ((PLACES[best]["lat"] - lat) ** 2 + (PLACES[best]["lon"] - lon) ** 2) ** 0.5
    return best, PLACES[best], round(d * 111.0, 2)      # องศา -> กิโลเมตรคร่าวๆ


def fixture_numbers() -> set[str]:
    """ค่าที่ fixture ปล่อยออกไปได้ **เฉพาะค่าที่แยกแยะได้** ใช้ตรวจการปนเปื้อน

    🔴 เก็บเฉพาะค่าที่มีทศนิยม หรือมีตั้งแต่สามหลักขึ้นไป
       เลขกลมสองหลักอย่าง 12 24 70 90 กำกวมโดยธรรมชาติ มันเป็นได้ทั้งเดือน วันที่
       จำนวนชั่วโมง หรือร้อยละ **การนับมันว่าเป็นการปนเปื้อนคือการรายงานผลบวกลวง**
       วัดจริงแล้วเจอห้าค่าที่ชนกับเอกสารทั้งที่คนละความหมายกันสิ้นเชิง

    ถ้าคำตอบของแบบจำลองมีเลขเหล่านี้ แปลว่ามันเอาค่าที่เราแต่งขึ้นไปตอบ
    ซึ่งบน T3 ยังไม่กระทบเฉลย แต่พอถึง T1/T2 ที่เฉลยเป็นตัวเลข
    **ค่าที่แต่งขึ้นอาจไปตรงกับเฉลยแล้วถูกนับว่าผ่านโดยไม่ได้ใช้หลักฐานจริง**
    """
    out: set[str] = set()
    for s in SENSORS.values():
        for k in ("value", "threshold_warn", "threshold_critical"):
            if k in s:
                out.add(f"{s[k]:g}")
    for h in FORECAST_HOURS:
        for k in ("rain_mm", "prob_pct", "temp_c", "humidity_pct"):
            out.add(f"{h[k]:g}")
    for pl in PLACES.values():
        out.add(f"{pl['lat']:g}")
        out.add(f"{pl['lon']:g}")
    return {n for n in out if "." in n or len(n.lstrip("0")) >= 3}


def sensors_matching(kind: str | None = None, area: str | None = None) -> list[dict]:
    out = [s for s in SENSORS.values()
           if (kind is None or s["type"] == kind)
           and (area is None or s["area"] == area)]
    return sorted(out, key=lambda s: s["sensor_id"])
