#!/usr/bin/env python3
"""HTTP shim สำหรับ "ส่อง" การทดลอง paper 1 ผ่าน Postman · stdlib ล้วน · พอร์ต 8013

🔴 ตัวนี้อยู่ "นอกเส้นทางการวัด" เหมือน mcp_server.py
   ห้ามเอาตัวเลขที่ยิงผ่านตัวนี้ไปใส่ paper · มันมีไว้ให้คนอ่านการทดลองด้วยตา
   เส้นทางที่นับผลคือ runner.py -> call_tool() ตรงๆ เท่านั้น

รัน:  PYTHONUTF8=1 python explore_api.py            (พอร์ต 8013)

endpoint:
  GET  /health
  GET  /cases                      ?tier=T1
  GET  /cases/<case_id>
  GET  /prompts
  GET  /tools/schemas              ?condition=C   (ชุดที่ยัดเข้า LM Studio จริง)
  POST /tools/call                 {"name":..., "arguments":{...}}
  GET  /corpus/chunks              ?q=...&k=5
  GET  /runs                       รายชื่อไฟล์ graded ทั้งหมด
  GET  /graded/<file>              ?case=T1-01&model=...
  GET  /summary/<file>             ?by=model   สรุปตัวชี้วัดต่อโมเดล
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from corpus import load_corpus                           # noqa: E402
from runner import SYSTEM_PROMPTS, build_context         # noqa: E402
from tools_v2 import (call_tool, declared_names, schema_tokens,   # noqa: E402
                      schemas_for, toolset_fingerprint)

RUNS = HERE / "runs"
CASES = HERE / "cases.jsonl"

_CORPUS = load_corpus()
_CTX = build_context(_CORPUS, snippet_chars=500)
_DECLARED = declared_names("C")


def _load_cases() -> list[dict]:
    if not CASES.exists():
        return []
    return [json.loads(l) for l in CASES.read_text(encoding="utf-8").splitlines() if l.strip()]


def _read_jsonl(p: Path) -> list[dict]:
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return round(sum(xs) / len(xs), 4) if xs else None


def _rate(xs):
    xs = [x for x in xs if isinstance(x, bool)]
    return round(sum(xs) / len(xs), 4) if xs else None


def summarize(rows: list[dict], by: str) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[str(r.get(by))].append(r)
    out = []
    for key, g in sorted(groups.items()):
        fails: dict[str, int] = defaultdict(int)
        for r in g:
            for f in (r.get("failures") or []):
                fails[f if isinstance(f, str) else json.dumps(f, ensure_ascii=False)] += 1
        out.append({
            by: key,
            "n": len(g),
            "task_success": _rate([r.get("task_success") for r in g]),
            "tcvr": _mean([r.get("tcvr") for r in g]),
            "tsa": _mean([r.get("tsa") for r in g]),
            "step_efficiency": _mean([r.get("step_efficiency") for r in g]),
            "retrieval_hit": _rate([r.get("retrieval_hit") for r in g]),
            "citation_valid": _rate([r.get("citation_valid") for r in g]),
            "looped": _rate([r.get("looped") for r in g]),
            "truncated": _rate([r.get("truncated") for r in g]),
            "self_terminated": _rate([r.get("self_terminated") for r in g]),
            "tok_per_s": _mean([r.get("tok_per_s") for r in g]),
            "failures": dict(sorted(fails.items(), key=lambda kv: -kv[1])),
        })
    return sorted(out, key=lambda d: (d["task_success"] is None, -(d["task_success"] or 0)))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        sys.stderr.write("%s %s\n" % (self.command, self.path))

    def _send(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _fail(self, msg, code=400, **extra):
        self._send({"error": msg, **extra}, code)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        path = u.path.rstrip("/") or "/"
        try:
            self._route_get(path, q)
        except Exception as e:
            self._fail("%s: %s" % (type(e).__name__, e), 500)

    def _route_get(self, path, q):
        if path in ("/", "/health"):
            return self._send({
                "ok": True,
                "note": "นอกเส้นทางการวัด ห้ามเอาตัวเลขจากที่นี่ไปใส่ paper",
                "condition": "C",
                "tools_declared": len(_DECLARED),
                "schema_tokens": schema_tokens("C"),
                "toolset_fingerprint": toolset_fingerprint("C"),
                "corpus_chunks": len(_CTX.chunks),
                "cases": len(_load_cases()),
                "graded_files": len(sorted(RUNS.glob("graded*.jsonl"))),
                "system_prompts": list(SYSTEM_PROMPTS),
            })

        if path == "/cases":
            cs = _load_cases()
            if q.get("tier"):
                cs = [c for c in cs if c.get("tier") == q["tier"]]
            return self._send({"count": len(cs),
                               "cases": [{"case_id": c["case_id"], "tier": c["tier"],
                                          "query": c["query"],
                                          "optimal_steps": c.get("optimal_steps"),
                                          "should_retrieve": c.get("should_retrieve")}
                                         for c in cs]})

        m = re.fullmatch(r"/cases/([A-Za-z0-9_.-]+)", path)
        if m:
            for c in _load_cases():
                if c["case_id"] == m.group(1):
                    return self._send(c)
            return self._fail("ไม่มี case นี้", 404, case_id=m.group(1))

        if path == "/tools/schemas":
            cond = q.get("condition", "C")
            schemas = schemas_for(cond)
            return self._send({"condition": cond, "count": len(schemas),
                               "schema_tokens": schema_tokens(cond),
                               "working_tools": sorted(_DECLARED),
                               "tools": schemas})

        if path == "/prompts":
            return self._send(SYSTEM_PROMPTS)

        if path == "/corpus/chunks":
            if q.get("q"):
                res = call_tool(_CTX, "rag_search",
                                {"query": q["q"], "k": int(q.get("k", 5))},
                                declared=_DECLARED)
                return self._send(res)
            return self._send({"count": len(_CTX.chunks),
                               "chunk_ids": sorted(_CTX.chunks)[:200]})

        if path == "/runs":
            files = sorted(RUNS.glob("graded*.jsonl"))
            return self._send({"count": len(files), "files": [
                {"file": f.name,
                 "rows": sum(1 for _ in f.open(encoding="utf-8")),
                 "size_kb": round(f.stat().st_size / 1024)} for f in files]})

        m = re.fullmatch(r"/(graded|summary)/([A-Za-z0-9_.-]+)", path)
        if m:
            kind, name = m.groups()
            p = RUNS / name
            if not p.exists() or p.suffix != ".jsonl":
                return self._fail("ไม่มีไฟล์นี้ใน runs/", 404, file=name)
            rows = _read_jsonl(p)
            for key in ("case", "model", "tier", "condition"):
                if q.get(key):
                    field = "case_id" if key == "case" else key
                    rows = [r for r in rows if str(r.get(field)) == q[key]]
            if kind == "summary":
                by = q.get("by", "model")
                return self._send({"file": name, "n": len(rows), "by": by,
                                   "groups": summarize(rows, by)})
            limit = int(q.get("limit", 50))
            return self._send({"file": name, "matched": len(rows),
                               "returned": min(limit, len(rows)), "rows": rows[:limit]})

        return self._fail("ไม่มี route นี้", 404, path=path,
                          routes=["/health", "/cases", "/cases/<id>", "/tools/schemas",
                                  "/prompts", "/corpus/chunks", "/runs",
                                  "/graded/<file>", "/summary/<file>"])

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n).decode("utf-8") if n else "{}"
        try:
            body = json.loads(raw or "{}")
        except json.JSONDecodeError as e:
            return self._fail("body ไม่ใช่ JSON: %s" % e, 400)

        if u.path.rstrip("/") == "/tools/call":
            name = body.get("name")
            args = body.get("arguments", {})
            if not name:
                return self._fail("ต้องมี field 'name'", 400)
            if body.get("fresh"):
                _CTX.new_run()
            try:
                res = call_tool(_CTX, name, args, declared=_DECLARED,
                                step=int(body.get("step", 0)))
            except Exception as e:
                return self._fail("%s: %s" % (type(e).__name__, e), 500)
            return self._send({"tool": name, "arguments": args,
                               "served_chunk_ids": sorted(_CTX.served_chunk_ids),
                               "result": res})
        return self._fail("ไม่มี route นี้", 404, path=u.path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8013)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print("explore_api -> http://127.0.0.1:%d/health  (%d chunks, %d working tools)"
          % (a.port, len(_CTX.chunks), len(_DECLARED)), file=sys.stderr)
    srv.serve_forever()


if __name__ == "__main__":
    main()
