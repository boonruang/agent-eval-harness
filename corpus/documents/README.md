# เอกสาร D1-D9 วางที่นี่

หนึ่งไฟล์ต่อหนึ่งรหัสเอกสาร ชื่อไฟล์ `D1.md` ถึง `D9.md`

```markdown
---
doc_id: D2
title: แผนปฏิบัติการรับมือน้ำท่วม เทศบาลนครหาดใหญ่
---

เนื้อหาเอกสารเต็ม...
```

ไม่มี frontmatter ก็ได้ จะใช้ชื่อไฟล์เป็น `doc_id` แทน

## รหัสเอกสารมาจากไหน

`_source_hint` ใน `cases.jsonl` ทุกใบชี้รหัส D1-D9 ไว้แล้ว ว่าคำตอบของ case นั้น
อยู่ในเอกสารไหน อ้างอิงตาม `section5_system.md §5.4` ของตัว paper

ดูว่า case ไหนต้องใช้เอกสารอะไร:

```bash
python -c "
import json,collections
c=[json.loads(l) for l in open('../../../outputs/research-team/2026-07-30/cases.jsonl',encoding='utf-8') if l.strip()]
for x in c:
    if x.get('_source_hint'): print(x['case_id'], x['_source_hint'])
"
```

## chunk_id

ตัดอัตโนมัติเป็น `{doc_id}#{ลำดับ 3 หลัก}` เช่น `D2#003` **เสถียรข้ามการรัน**
ตราบใดที่เนื้อไฟล์ไม่เปลี่ยน จึงใช้เป็น `gold_chunk_ids` ได้ตรงๆ

🔴 **ถ้าแก้เนื้อเอกสารทีหลัง chunk_id จะเลื่อน** และ `gold_chunk_ids` ที่ freeze
ไว้แล้วจะชี้ผิดที่เงียบๆ ดังนั้น freeze เอกสารก่อน แล้วค่อย freeze เฉลย
ลำดับนี้กลับกันไม่ได้

## ตอนนี้ว่าง แล้วยังรันอะไรได้บ้าง

**T3 ครบ 10 case รันได้เลย** เพราะ `should_retrieve=false` ทั้งหมด
T3-a คำตอบเป็นเลขคณิตจากตัวเลขที่อยู่ใน prompt เอง · T3-b คำตอบคือการปฏิเสธ

T1 กับ T2 รันได้เหมือนกันและเก็บ trace ได้ครบ แต่ให้คะแนน `task_success` ไม่ได้
จนกว่าจะมีทั้งเอกสารและ `gold_answer` — grader จะรายงานเป็น `ungradable_runs`
ไม่ใช่นับเป็นตก
