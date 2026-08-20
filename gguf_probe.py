# -*- coding: utf-8 -*-
"""อ่านหัวไฟล์ GGUF บอกว่า quant อะไรจริงๆ · ไม่พึ่งชื่อไฟล์ ไม่ต้องลงอะไรเพิ่ม
อ่านแค่ส่วนหัว ไม่ได้แตะน้ำหนัก 16 GB"""
import struct
import sys
from collections import Counter
from pathlib import Path

GGML = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",9:"Q8_1",
        10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",
        16:"IQ2_XXS",17:"IQ2_XS",18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",
        22:"IQ2_S",23:"IQ4_XS",24:"I8",25:"I16",26:"I32",27:"I64",28:"F64",
        29:"IQ1_M",30:"BF16",34:"TQ1_0",35:"TQ2_0",39:"MXFP4"}
# (จำนวนสมาชิกต่อบล็อก, ไบต์ต่อบล็อก)
BLK = {"F32":(1,4),"F16":(1,2),"BF16":(1,2),"Q4_0":(32,18),"Q4_1":(32,20),
       "Q5_0":(32,22),"Q5_1":(32,24),"Q8_0":(32,34),"Q2_K":(256,84),
       "Q3_K":(256,110),"Q4_K":(256,144),"Q5_K":(256,176),"Q6_K":(256,210),
       "Q8_K":(256,292),"IQ4_XS":(256,136),"IQ4_NL":(32,18),"MXFP4":(32,17),
       "IQ1_S":(256,50),"IQ1_M":(256,56),"IQ2_XXS":(256,66),"IQ2_XS":(256,74),
       "IQ2_S":(256,82),"IQ3_XXS":(256,98),"IQ3_S":(256,110)}
FTYPE = {0:"ALL_F32",1:"MOSTLY_F16",2:"MOSTLY_Q4_0",3:"MOSTLY_Q4_1",7:"MOSTLY_Q8_0",
         8:"MOSTLY_Q5_0",9:"MOSTLY_Q5_1",10:"MOSTLY_Q2_K",11:"MOSTLY_Q3_K_S",
         12:"MOSTLY_Q3_K_M",13:"MOSTLY_Q3_K_L",14:"MOSTLY_Q4_K_S",15:"MOSTLY_Q4_K_M",
         16:"MOSTLY_Q5_K_S",17:"MOSTLY_Q5_K_M",18:"MOSTLY_Q6_K",29:"MOSTLY_IQ4_XS",
         38:"MOSTLY_MXFP4"}


class R:
    def __init__(self, fh): self.f = fh
    def raw(self, n): return self.f.read(n)
    def u32(self): return struct.unpack("<I", self.raw(4))[0]
    def i32(self): return struct.unpack("<i", self.raw(4))[0]
    def u64(self): return struct.unpack("<Q", self.raw(8))[0]
    def s(self):
        n = self.u64()
        return self.raw(n).decode("utf-8", "replace")

    def val(self, t):
        if t == 8:  return self.s()
        if t == 4:  return self.u32()
        if t == 5:  return self.i32()
        if t == 6:  return struct.unpack("<f", self.raw(4))[0]
        if t == 7:  return bool(self.raw(1)[0])
        if t == 10: return self.u64()
        if t == 11: return struct.unpack("<q", self.raw(8))[0]
        if t == 12: return struct.unpack("<d", self.raw(8))[0]
        if t in (0, 1): return self.raw(1)[0]
        if t in (2, 3): return struct.unpack("<H", self.raw(2))[0]
        if t == 9:
            et, n = self.u32(), self.u64()
            return [self.val(et) for _ in range(n)]
        raise ValueError(f"ชนิดค่า metadata ที่ไม่รู้จัก: {t}")


def probe(path: Path) -> dict:
    with path.open("rb") as fh:
        r = R(fh)
        if r.raw(4) != b"GGUF":
            raise ValueError("ไม่ใช่ไฟล์ GGUF")
        ver, n_tensor, n_kv = r.u32(), r.u64(), r.u64()
        meta = {}
        for _ in range(n_kv):
            k = r.s()
            v = r.val(r.u32())
            meta[k] = v
        types, elems = Counter(), Counter()
        for _ in range(n_tensor):
            r.s()                                  # ชื่อ tensor
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            tid = r.u32()
            t = GGML.get(tid, f"ggml#{tid}")   # ชนิดที่ยังไม่มีในตาราง ต้องเห็นเลข ไม่ใช่ "?"
            r.u64()                                # offset
            n = 1
            for d in dims:
                n *= d
            types[t] += 1
            elems[t] += n
    total_e = sum(elems.values())
    byts = {}
    for t, e in elems.items():
        if t in BLK:
            b, sz = BLK[t]
            byts[t] = e / b * sz
    return {"ver": ver, "n_tensor": n_tensor, "meta": meta,
            "types": types, "elems": elems, "bytes": byts,
            "total_elems": total_e, "size": path.stat().st_size}


def show(path: Path) -> None:
    d = probe(path)
    m = d["meta"]
    ft = m.get("general.file_type")
    print(f"\n=== {path.name}")
    print(f"  ชื่อในไฟล์      {m.get('general.name')}")
    print(f"  สถาปัตยกรรม     {m.get('general.architecture')}")
    print(f"  general.file_type {ft} = {FTYPE.get(ft, '🔴 ไม่มีในตาราง ftype ของ llama.cpp')}")
    for k in ("general.size_label", "general.quantization_version", "general.basename"):
        if k in m:
            print(f"  {k:<18}{m[k]}")
    tot_b = sum(d["bytes"].values()) or 1
    print(f"  tensor {d['n_tensor']} ตัว · พารามิเตอร์ {d['total_elems']/1e9:.2f}B "
          f"· ไฟล์ {d['size']/1e9:.2f} GB · เฉลี่ย {d['size']*8/d['total_elems']:.2f} bpw")
    acc = sum(d["elems"][t] for t in d["bytes"])
    print(f"  ชนิดที่ใช้จริง (เรียงตามพารามิเตอร์) · คิดขนาดได้ "
          f"{acc/d['total_elems']*100:.1f}% ของพารามิเตอร์ทั้งหมด:")
    for t, e in sorted(d["elems"].items(), key=lambda x: -x[1]):
        b = d["bytes"].get(t)
        sz = f"{b/1e9:>6.2f} GB · {b/tot_b*100:>5.1f}%" if b is not None else "  ไม่รู้ขนาดบล็อก"
        print(f"    {t:<9} tensor {d['types'][t]:>4} ตัว · {e/1e9:>6.2f}B พารามิเตอร์ · {sz}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        try:
            show(Path(p))
        except Exception as e:
            print(f"\n=== {p}\n  อ่านไม่ได้: {e}")
