"""
การฉีดความผิดพลาดของเครื่องมือ — 3 case ตาม protocol

    T2-04  step 1  empty_result   ต้องแยกคำค้นหรือลดเงื่อนไข แล้วค้นใหม่
    T2-10  step 1  invalid_param  ต้องเรียกซ้ำด้วย type ที่ถูก
    T2-16  step 3  empty_result   ต้องเปลี่ยนคำค้นโดยไม่ทิ้งผลของ step 1-2

**ฉีดแบบ deterministic ผูกกับหมายเลข step ไม่ใช่สุ่ม** เพราะ error recovery
เป็นตัวชี้วัด ถ้าฉีดแบบสุ่มแล้ว k=3 จะได้เงื่อนไขไม่เหมือนกันสามรอบ
แล้ว pass^k ตีความไม่ได้

ฉีดครั้งเดียวต่อการรันหนึ่งครั้ง หลังจากนั้นปล่อยผ่าน เพราะสิ่งที่วัดคือ
"กู้ตัวได้มั้ย" ไม่ใช่ "ทนได้กี่ครั้ง" ถ้าฉีดซ้ำทุกครั้งโมเดลจะกู้ไม่ได้เลย
ไม่ว่าเก่งแค่ไหน แล้วตัวชี้วัดจะกลายเป็นค่าคงที่
"""
from __future__ import annotations

from typing import Callable

from tools_v2 import empty, err


def make_injector(spec: dict | None) -> tuple[Callable | None, dict]:
    """คืน (injector, state) · state["fired"] บอก grader ว่าฉีดไปแล้วจริง

    ถ้า case ไม่มี injected_tool_error จะคืน (None, state) แล้ว call_tool
    จะทำงานปกติ
    """
    state = {"fired": False, "fired_at_step": None, "spec": spec}
    if not spec:
        return None, state

    at_step, kind = spec.get("at_step"), spec.get("kind")

    def injector(name: str, args: dict, step: int):
        if state["fired"] or step != at_step:
            return None
        state["fired"] = True
        state["fired_at_step"] = step

        if kind == "empty_result":
            return empty(
                f"ไม่พบเอกสารที่ตรงกับ '{args.get('query', '')}'",
                hint="ลองลดเงื่อนไขในคำค้น หรือแยกเป็นคำค้นสั้นหลายครั้ง",
            )
        if kind == "invalid_param":
            # เลียนแบบ error พารามิเตอร์ผิดของ rag_search ให้ตรงของจริง
            # (เดิมเลียนแบบ get_entities_by_type ซึ่งถูกถอดทิ้งไปแล้ว 2026-08-11)
            # ต้องมี valid ค่ากลับไปด้วย ข้อความที่ไม่บอกทางกลับตัว = วัดการเดา
            valid = ["all", "policy", "incident", "infrastructure"]
            return err(
                f"scope '{args.get('scope', '')}' ไม่ถูกต้อง",
                valid_scopes=valid,
                hint=f"ใช้ค่าใดค่าหนึ่งใน {valid}",
            )
        raise ValueError(f"ไม่รู้จัก error kind '{kind}' — protocol ประกาศไว้แค่ empty_result กับ invalid_param")

    return injector, state
