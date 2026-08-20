"""
ฐานความรู้ของ harness — เอกสาร D1-D9

🔴 **ไม่มีกราฟความรู้แล้ว** (Toy สั่ง 2026-08-11) งานนี้ใช้การค้นคืนแบบเวกเตอร์
   ร่วมกับวงจรการใช้เหตุผลแบบ ReACT อย่างเดียว ความสัมพันธ์ระหว่างหน่วยข้อมูล
   ต้องปรากฏเป็นข้อความในเอกสาร แล้วให้แบบจำลองเดินตามด้วยการค้นคืนหลายรอบ
   **ซึ่งคือสิ่งที่ตั้งใจวัด ไม่ใช่ข้อจำกัดที่หลบเลี่ยง**
   Neo4jGraph กับ HybridCorpus อยู่ที่ `_retired/corpus_graph_backends.py`

การค้นคืนใช้ BM25 เขียนเอง ไม่พึ่ง embedding ด้วยเหตุผลเชิงการทดลอง:
embedding model เป็นตัวแปรอีกตัวที่จะปนกับ quantization ที่กำลังวัด
ถ้าจะเปิด semantic search ให้ทำเป็น backend แยกแล้วประกาศใน methodology
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Protocol

HERE = Path(__file__).resolve().parent
CORPUS_DIR = HERE / "corpus"
DOC_DIR = CORPUS_DIR / "documents"

CHUNK_CHARS = 900
CHUNK_OVERLAP = 150


# ---------------------------------------------------------------- tokenizer

def _thai_tokenize(text: str) -> list[str]:
    """pythainlp ถ้ามี ไม่มีก็ถอยไป n-gram ระดับอักขระ

    ภาษาไทยไม่มีเว้นวรรคระหว่างคำ การ split ด้วย whitespace จะได้ token เดียว
    ยาวทั้งประโยค แล้ว BM25 จะไม่แมตช์อะไรเลย ตัวถอยหลังเป็น 3-gram
    ซึ่งหยาบแต่ทำงานได้ และ deterministic เหมือนกัน
    """
    try:
        from pythainlp.tokenize import word_tokenize

        return [t for t in word_tokenize(text, engine="newmm") if t.strip()]
    except Exception:
        s = re.sub(r"\s+", "", text)
        return [s[i : i + 3] for i in range(max(1, len(s) - 2))]


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text.lower())
    out: list[str] = []
    # แยกส่วนละติน/ตัวเลข ออกจากส่วนไทยก่อน แล้วค่อยตัดคำเฉพาะส่วนไทย
    for part in re.findall(r"[a-z0-9][a-z0-9._\-]*|[^\Wa-z0-9_]+", text, re.UNICODE):
        if re.match(r"^[a-z0-9]", part):
            out.append(part)
        else:
            out.extend(_thai_tokenize(part))
    return [t for t in out if t.strip()]


# ---------------------------------------------------------------- data model

@dataclass
class Chunk:
    chunk_id: str          # "D2#003" — เสถียรข้ามการรัน ใช้ตรง gold_chunk_ids
    doc_id: str            # "D2"
    doc_title: str
    ordinal: int
    text: str
    tokens: list[str] = field(default_factory=list)
    # 🔴 เพิ่ม 2026-08-12 · เดิม dataclass ไม่มีฟิลด์นี้ ทั้งที่เอกสารทุกใบประกาศ
    #    `kind:` ใน frontmatter และ `rag_search` กรองด้วยมัน · ผลคือ
    #    `runner.py` ที่อ่านด้วย getattr(c,"kind",None) ได้ None ทุก chunk
    #    แล้ว scope ที่ไม่ใช่ "all" กรองทิ้งหมดทั้งคลัง คืน status "empty"
    #    ซึ่งหน้าตาเหมือน "ค้นไม่เจอ" ปกติ ไม่มี error ไม่มีอะไรเตือน
    kind: str = ""

    def cite(self) -> dict:
        return {"chunk_id": self.chunk_id, "doc_id": self.doc_id, "doc_title": self.doc_title}


class CorpusBackend(Protocol):
    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]: ...
    def chunk(self, chunk_id: str) -> Chunk | None: ...
    def is_empty(self) -> bool: ...


# ---------------------------------------------------------------- BM25

class _BM25:
    """BM25 Okapi. k1=1.5 b=0.75 ตามค่ามาตรฐาน ประกาศไว้ใน methodology"""

    K1 = 1.5
    B = 0.75

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.N = len(chunks)
        self.avgdl = (sum(len(c.tokens) for c in chunks) / self.N) if self.N else 0.0
        self.df: Counter[str] = Counter()
        for c in chunks:
            self.df.update(set(c.tokens))
        self.tf: list[Counter[str]] = [Counter(c.tokens) for c in chunks]

    def _idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def score(self, q_tokens: Iterable[str], i: int) -> float:
        tf, dl, total = self.tf[i], len(self.chunks[i].tokens), 0.0
        for t in q_tokens:
            f = tf.get(t, 0)
            if not f:
                continue
            denom = f + self.K1 * (1 - self.B + self.B * dl / (self.avgdl or 1))
            total += self._idf(t) * f * (self.K1 + 1) / denom
        return total


# ---------------------------------------------------------------- FileCorpus

class FileCorpus:
    """อ่านเอกสารจาก corpus/documents/*.md — หนึ่งไฟล์ต่อหนึ่ง doc_id

    frontmatter ที่รองรับ:
        ---
        doc_id: D2
        kind: policy
        title: แผนปฏิบัติการรับมือน้ำท่วม เทศบาลเมืองสมมติ
        ---
    ไม่มี frontmatter ก็ได้ จะใช้ชื่อไฟล์เป็น doc_id
    """

    def __init__(self, doc_dir: Path = DOC_DIR):
        self.doc_dir = doc_dir
        self.chunks: list[Chunk] = []
        self._by_id: dict[str, Chunk] = {}
        self._load_documents()
        self.bm25 = _BM25(self.chunks)

    # ---- loading

    def _load_documents(self) -> None:
        if not self.doc_dir.exists():
            return
        for path in sorted(self.doc_dir.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            doc_id, title, body, kind = path.stem, path.stem, raw, ""
            m = re.match(r"^---\s*\n(.*?)\n---\s*\n", raw, re.S)
            # 🔴 ต้องมี doc_id ใน frontmatter ถึงจะ index · ไม่งั้น README.md ถูกนับ
            #    เป็นเอกสารวิจัย แล้ว rag_search คืน README#000 กลับไปเป็น status ok
            #    วัดได้จริง 161 ครั้งจาก 412 run ในชุด 2026-08-11 · กรองด้วยชื่อไฟล์
            #    ไม่พอ เพราะไฟล์ชื่ออื่นที่ไม่ใช่เอกสารก็หลุดเข้ามาได้เหมือนกัน
            if not (m and re.search(r"^doc_id:\s*\S", m.group(1), re.M)):
                continue
            if m:
                fm, body = m.group(1), raw[m.end() :]
                for line in fm.splitlines():
                    if ":" in line:
                        k, v = line.split(":", 1)
                        k, v = k.strip(), v.strip()
                        if k == "doc_id":
                            doc_id = v
                        elif k == "title":
                            title = v
                        elif k == "kind":
                            kind = v
            for i, text in enumerate(self._split(body)):
                c = Chunk(f"{doc_id}#{i:03d}", doc_id, title, i, text, tokenize(text), kind=kind)
                self.chunks.append(c)
                self._by_id[c.chunk_id] = c

    @staticmethod
    def _split(body: str) -> list[str]:
        """ตัด chunk แบบ fixed-size + overlap

        ตั้งใจไม่ตัดตามหัวข้อ เพราะความยาว chunk เป็นตัวแปรที่ protocol
        ประกาศจะ ablate (150/500/1500 ตัวอักษร) การตัดตามโครงสร้างเอกสาร
        จะทำให้ความยาวไม่คงที่แล้ว ablation นั้นตีความไม่ได้
        """
        body = re.sub(r"\n{3,}", "\n\n", body).strip()
        if not body:
            return []
        step = max(1, CHUNK_CHARS - CHUNK_OVERLAP)
        return [body[i : i + CHUNK_CHARS] for i in range(0, len(body), step) if body[i : i + CHUNK_CHARS].strip()]

    # ---- CorpusBackend

    def is_empty(self) -> bool:
        return not self.chunks

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        q = tokenize(query)
        scored = [(self.chunks[i], self.bm25.score(q, i)) for i in range(len(self.chunks))]
        scored = [(c, s) for c, s in scored if s > 0]
        scored.sort(key=lambda x: (-x[1], x[0].chunk_id))
        return scored[:k]

    def chunk(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)



def load_corpus(kind: str = "file") -> CorpusBackend:
    """มีแบ็กเอนด์เดียว: เอกสารจากไฟล์ + BM25 ที่เขียนเอง

    🔴 Graph RAG ถูกถอดออก 2026-08-11 · งานนี้ใช้การค้นคืนแบบเวกเตอร์ร่วมกับ
       วงจร ReACT อย่างเดียว ความสัมพันธ์ระหว่างหน่วยข้อมูลต้องปรากฏเป็นข้อความ
       ในเอกสาร แล้วให้แบบจำลองเดินตามด้วยการค้นคืนหลายรอบ **ซึ่งคือสิ่งที่ตั้งใจวัด**
       โค้ดเดิมอยู่ที่ `_retired/corpus_graph_backends.py`
    """
    return {"file": FileCorpus}[kind]()
