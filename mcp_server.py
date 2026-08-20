#!/usr/bin/env python3
"""MCP server ห่อเครื่องมือของ tools_v2 (เงื่อนไข C) · stdio · JSON-RPC 2.0 · stdlib ล้วน

🔴 ตัวนี้อยู่ "นอกเส้นทางการวัด" ห้ามเอาตัวเลขจากที่นี่ไปใส่ paper
   `runner.py` ต้องเรียก `call_tool()` ตรงเหมือนเดิม เหตุผลอยู่ใน CLAUDE.md
   หัวข้อ "ทำไมไม่ใช้ openai sdk" · MCP client เป็น scaffold ชั้นที่ใหญ่กว่า sdk
   มี retry timeout transport เป็นของตัวเอง ถ้าปนเข้ามาในการทดลอง จะแยกไม่ออก
   ว่าคะแนนมาจากโมเดลหรือจากท่อ

   ตัวนี้มีไว้เพื่อ: ลองเครื่องมือด้วยมือผ่านหน้าจอแชท LM Studio หรือ Claude
   ตรวจว่า schema อ่านรู้เรื่องมั้ยก่อนเอาไปรันจริง และเป็นโครงให้ smart-city-mcp

ลงทะเบียนใน LM Studio (~/.lmstudio/mcp.json):
    "smartcity-eval-tools": {
      "command": "python",
      "args": ["/absolute/path/to/agent-eval-harness/mcp_server.py"]
    }

ทดสอบด้วยมือ (ไม่ต้องมี client):
    echo '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' | python mcp_server.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from corpus import FileCorpus                      # noqa: E402
from tools_v2 import ToolContext, call_tool, declared_names, schemas_for   # noqa: E402

PROTOCOL_DEFAULT = "2025-06-18"
KNOWN_PROTOCOLS = {"2024-11-05", "2025-03-26", "2025-06-18"}
SERVER_INFO = {"name": "smartcity-eval-tools", "version": "1.0.0"}

# 🔴 stdout เป็นของ JSON-RPC เท่านั้น · log ทุกอย่างลง stderr
# ถ้าเผลอ print() ลง stdout สักบรรทัด client จะ parse พังทันทีและ error
# ที่ได้จะไม่บอกว่าเกิดจากอะไร นี่คือกับดักอันดับหนึ่งของ MCP stdio
def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


_c = FileCorpus()
CTX = ToolContext(chunks={c.chunk_id: {"doc": c.doc_id, "kind": getattr(c, "kind", None),
                                       "text": c.text}
                          for c in _c.chunks})


def mcp_tools() -> list[dict]:
    """แปลง schema แบบ OpenAI ที่มีอยู่แล้วเป็นรูปแบบ MCP

    ใช้ schemas_for("C") เป็นแหล่งเดียว ไม่เขียน schema ซ้ำ ถ้าเขียนซ้ำแล้ววันหนึ่ง
    แก้ที่เดียว อีกที่จะเพี้ยนเงียบๆ แล้วสิ่งที่ทดสอบผ่าน MCP จะไม่ใช่สิ่งเดียว
    กับที่รันในการทดลอง
    """
    out = []
    for schema in schemas_for("C"):
        fn = schema["function"]
        out.append({
            "name": fn["name"],
            "description": fn["description"],
            "inputSchema": fn["parameters"],
        })
    return out


def handle(req: dict) -> dict | None:
    """คืน response · คืน None ถ้าเป็น notification (ไม่มี id) ซึ่งห้ามตอบ"""
    method, rid = req.get("method"), req.get("id")
    is_notification = "id" not in req

    def result(payload): return None if is_notification else {"jsonrpc": "2.0", "id": rid, "result": payload}
    def error(code, message):
        return None if is_notification else {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}

    if method == "initialize":
        asked = (req.get("params") or {}).get("protocolVersion")
        # ตอบเวอร์ชันที่ client ขอถ้ารู้จัก ไม่งั้นตอบของเรา แล้วให้ client ตัดสิน
        version = asked if asked in KNOWN_PROTOCOLS else PROTOCOL_DEFAULT
        log(f"initialize · client ขอ {asked} · ตอบ {version}")
        return result({
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": SERVER_INFO,
        })

    if method in ("notifications/initialized", "initialized"):
        return None

    if method == "ping":
        return result({})

    if method == "tools/list":
        return result({"tools": mcp_tools()})

    if method == "tools/call":
        params = req.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            return error(-32602, "arguments ต้องเป็น object")

        # injector=None เสมอ · การฉีด error เป็นของการทดลองเท่านั้น
        # ถ้าเปิดที่นี่ คนที่ลองด้วยมือจะเจอ error ปลอมแล้วไล่หาบั๊กที่ไม่มีอยู่
        envelope = call_tool(CTX, name, args, declared=declared_names("C"), injector=None, step=0)

        # ส่ง envelope ok/empty/error ดิบกลับไปทั้งก้อน ไม่แปลง ไม่ยุบ
        # เหตุผลเดียวกับกฎข้อ 1 ใน CLAUDE.md: "ค้นแล้วไม่เจอ" กับ "เรียกผิด"
        # ต้องแยกกันได้ ถ้ายุบเป็น isError เหมือนกันหมด ข้อมูลนั้นหายไป
        #
        # isError=False แม้ envelope จะเป็น error เพราะในดีไซน์นี้ error message
        # คือสิ่งที่โมเดลต้องอ่านเพื่อกู้ตัว ไม่ใช่สัญญาณว่าการเรียกล้มเหลว
        return result({
            "content": [{"type": "text", "text": json.dumps(envelope, ensure_ascii=False, indent=2)}],
            "isError": False,
        })

    return error(-32601, f"ไม่รู้จัก method '{method}'")


def main() -> None:
    docs = len(list((HERE / "corpus" / "documents").glob("*.md")))
    log(f"{SERVER_INFO['name']} พร้อม · {len(schemas_for('C'))} tool · เอกสารในฐานความรู้ {docs} ไฟล์")
    if docs == 0:
        log("⚠️  corpus/documents/ ยังว่าง · tool ที่ต้องค้นจะคืน empty ทุกครั้ง ซึ่งถูกต้องแล้ว")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            print(json.dumps({"jsonrpc": "2.0", "id": None,
                              "error": {"code": -32700, "message": f"JSON พัง: {e}"}}), flush=True)
            continue
        try:
            resp = handle(req)
        except Exception as e:  # ห้ามตายทั้ง server เพราะ request เดียวพัง
            log(f"handler ระเบิด: {type(e).__name__}: {e}")
            resp = ({"jsonrpc": "2.0", "id": req.get("id"),
                     "error": {"code": -32603, "message": f"{type(e).__name__}: {e}"}}
                    if "id" in req else None)
        if resp is not None:
            print(json.dumps(resp, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
