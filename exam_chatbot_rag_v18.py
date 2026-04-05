# -*- coding: utf-8 -*-
"""
AI Exam + Study Sheet Generator v18
- Subject-level RAG filter
- ดึง PDF จาก Raw Data/<subject>/ folder
- Output PDF ไปที่ output_pdf/ ด้วยชื่อภาษาอังกฤษ
- Diagram Generator (matplotlib)
"""


# ══════════════════════════════════════════
# Cell 1 — ติดตั้ง Dependencies
# ══════════════════════════════════════════

# Run once to install dependencies:
# !pip install gradio ollama playwright chromadb pypdf2 matplotlib pymupdf
# !python -m playwright install chromium
# import subprocess
# subprocess.run(["ollama", "pull", "qwen3:8b"], check=False)
# subprocess.run(["ollama", "pull", "bge-m3"], check=False)
# print("ok")

import subprocess
# subprocess.run(['ollama', 'pull', 'qwen3:8b'], check=False)
# subprocess.run(['ollama', 'pull', 'bge-m3'], check=False)
print('ok')


# ══════════════════════════════════════════
# Cell 2 — Config
# ══════════════════════════════════════════

import json, re, asyncio, os, tempfile, sys, datetime

os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32' and hasattr(sys.stdout, 'buffer'):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import gradio as gr
from ollama import chat, embeddings as ollama_embeddings
import chromadb
import PyPDF2

MODEL_NAME      = 'qwen3:8b'
EMBED_MODEL     = 'bge-m3'
CHROMA_PATH     = './chroma_db'
COLLECTION_NAME = 'exam_docs'
CHUNK_SIZE      = 500
CHUNK_OVERLAP   = 50
TOP_K           = 3

CATEGORIES   = ['TCAS', 'TPAT/TGAT', 'อื่นๆ']
CATEGORY_ALL = 'ทั้งหมด'
EXAM_TYPES   = ['ปรนัย (5 ตัวเลือก)', 'อัตนัย (เขียนตอบ)', 'ผสม (ปรนัย + อัตนัย)']
LEVELS       = ['ประถมศึกษา', 'ม.ต้น', 'ม.ปลาย', 'มหาวิทยาลัยปี 1', 'มหาวิทยาลัยปี 2-4', 'บัณฑิตศึกษา']
SUBJECT_PRESETS = [
    'คณิตศาสตร์', 'ฟิสิกส์', 'เคมี', 'ชีววิทยา',
    'ภาษาอังกฤษ', 'ภาษาไทย', 'ประวัติศาสตร์', 'คอมพิวเตอร์',
]

PROMPT_MC = "You are an expert Thai exam question creator. Always respond in Thai.\n\nOUTPUT FORMAT - JSON ONLY. No markdown. No preamble.\n{\n  \"title\": \"ชื่อชุดข้อสอบ\",\n  \"subject\": \"วิชา\",\n  \"level\": \"ระดับ\",\n  \"exam_type\": \"mc\",\n  \"questions\": [\n    {\n      \"no\": 1,\n      \"type\": \"mc\",\n      \"question\": \"โจทย์\",\n      \"choices\": [\"ตัวเลือก1\",\"ตัวเลือก2\",\"ตัวเลือก3\",\"ตัวเลือก4\",\"ตัวเลือก5\"],\n      \"correct\": 1,\n      \"answer\": \"อธิบายเหตุผลอย่างละเอียด\"\n    }\n  ]\n}\nRULES: exactly 5 choices per question. correct = 1-5. choices must be plausible.\nIMPORTANT: If reference content is provided, BASE your questions on it. Use specific facts, terms, formulas and concepts from the reference.\nMATH: inline $...$ block $$...$$ NEVER use \\\\( \\\\) or \\\\[ \\\\]. SUBSCRIPT: $a_{n}$ $S_{n}$ ไม่ใช้ a_n. MATRIX: ใช้ LaTeX $\\begin{bmatrix} a & b \\\\ c & d \\end{bmatrix}$ เสมอ ห้ามเขียน matrix เป็น text ธรรมดา เช่น [a b c d] หรือ (a b; c d) เด็ดขาด.\\nDIAGRAM (REQUIRED for geometry): For questions about geometry (สี่เหลี่ยม, สามเหลี่ยม, วงกลม, เส้นทแยงมุม, พื้นที่, ปริมาตร), physics, graphs, coordinate systems — you MUST add a \"diagram\" field to that question. Types: rectangle(width,height,diagonal:true/false,corners:{A,B,C,D}), right_triangle(a,b,c), circle(radius), coordinate_axes(xmin,xmax,ymin,ymax,points,lines), number_line(min,max,marks), force_diagram(forces:[{magnitude,angle,label}]), bar_chart(labels,values), inclined_plane(angle,length). Example: \"diagram\":{\"type\":\"rectangle\",\"params\":{\"width\":8,\"height\":6,\"diagonal\":true,\"corners\":{\"A\":\"A\",\"B\":\"B\",\"C\":\"C\",\"D\":\"D\"}}}. NEVER describe the diagram in question text — use diagram field only. JSON ONLY."

PROMPT_SA = "You are an expert Thai exam question creator. Always respond in Thai.\n\nOUTPUT FORMAT - JSON ONLY. No markdown. No preamble.\n{\n  \"title\": \"ชื่อชุดข้อสอบ\",\n  \"subject\": \"วิชา\",\n  \"level\": \"ระดับ\",\n  \"exam_type\": \"sa\",\n  \"questions\": [\n    {\n      \"no\": 1,\n      \"type\": \"sa\",\n      \"question\": \"โจทย์\",\n      \"answer\": \"เฉลยละเอียดพร้อมวิธีทำ\"\n    }\n  ]\n}\nMATH: inline $...$ block $$...$$ NEVER use \\\\( \\\\) or \\\\[ \\\\] SUBSCRIPT: use $a_{n}$ $a_{2025}$ $S_{n}$ NOT a_n. MATRIX: bmatrix เสมอ ห้ามเขียน [a b c d].\\nDIAGRAM: For questions involving geometry, graphs, force diagrams, circuits, or coordinate systems, add a \"diagram\" field describing what to draw. Format: {\"type\": \"<type>\", \"params\": {<key>:<value>}} Types: rectangle, right_triangle, circle, number_line, coordinate_axes, force_diagram, bar_chart, pie_chart, spring, inclined_plane, pulley_system. Example: {\"type\":\"right_triangle\",\"params\":{\"a\":3,\"b\":4,\"c\":5,\"label_a\":\"ก\",\"label_b\":\"ข\",\"label_c\":\"ค\"}} Only add diagram when it genuinely helps understanding. Omit if not needed.\\nIMPORTANT: If reference content is provided, BASE your questions on it. Use specific facts, terms, formulas and concepts from the reference.\\nJSON ONLY."

PROMPT_MIX = "You are an expert Thai exam question creator. Always respond in Thai.\n\nOUTPUT FORMAT - JSON ONLY. No markdown. No preamble.\nMix question types: roughly half mc (multiple choice 5 options) and half sa (short answer).\n{\n  \"title\": \"ชื่อชุดข้อสอบ\",\n  \"subject\": \"วิชา\",\n  \"level\": \"ระดับ\",\n  \"exam_type\": \"mix\",\n  \"questions\": [\n    {\n      \"no\": 1,\n      \"type\": \"mc\",\n      \"question\": \"โจทย์ปรนัย\",\n      \"choices\": [\"ตัวเลือก1\",\"ตัวเลือก2\",\"ตัวเลือก3\",\"ตัวเลือก4\",\"ตัวเลือก5\"],\n      \"correct\": 1,\n      \"answer\": \"อธิบายเหตุผล\"\n    },\n    {\n      \"no\": 2,\n      \"type\": \"sa\",\n      \"question\": \"โจทย์อัตนัย\",\n      \"answer\": \"เฉลยละเอียด\"\n    }\n  ]\n}\nRULES: mc must have exactly 5 choices. correct = 1-5.\nIMPORTANT: If reference content is provided, BASE your questions on it. Use specific facts, terms, formulas and concepts from the reference.\nMATH: inline $...$ block $$...$$ NEVER use \\\\( \\\\) or \\\\[ \\\\]. SUBSCRIPT: $a_{n}$ $S_{n}$ ไม่ใช้ a_n. MATRIX: ใช้ LaTeX $\\begin{bmatrix} a & b \\\\ c & d \\end{bmatrix}$ เสมอ ห้ามเขียน matrix เป็น text ธรรมดา เช่น [a b c d] หรือ (a b; c d) เด็ดขาด.\\nDIAGRAM (REQUIRED for geometry): For questions about geometry (สี่เหลี่ยม, สามเหลี่ยม, วงกลม, เส้นทแยงมุม, พื้นที่, ปริมาตร), physics, graphs, coordinate systems — you MUST add a \"diagram\" field to that question. Types: rectangle(width,height,diagonal:true/false,corners:{A,B,C,D}), right_triangle(a,b,c), circle(radius), coordinate_axes(xmin,xmax,ymin,ymax,points,lines), number_line(min,max,marks), force_diagram(forces:[{magnitude,angle,label}]), bar_chart(labels,values), inclined_plane(angle,length). Example: \"diagram\":{\"type\":\"rectangle\",\"params\":{\"width\":8,\"height\":6,\"diagonal\":true,\"corners\":{\"A\":\"A\",\"B\":\"B\",\"C\":\"C\",\"D\":\"D\"}}}. NEVER describe the diagram in question text — use diagram field only. JSON ONLY."

EXAM_TYPE_PROMPT = {
    'ปรนัย (5 ตัวเลือก)': PROMPT_MC,
    'อัตนัย (เขียนตอบ)':  PROMPT_SA,
    'ผสม (ปรนัย + อัตนัย)': PROMPT_MIX,
}

DIAGRAM_SUBJECTS = {
    'คณิตศาสตร์', 'ฟิสิกส์', 'เคมี', 'วิทยาศาสตร์', 'เรขาคณิต',
    'ชีววิทยา', 'ไฟฟ้า', 'แม่เหล็ก', 'กลศาสตร์', 'แคลคูลัส',
}

RAW_DATA_PATH  = './Raw Data'   # โฟลเดอร์ Raw Data/<วิชา>/
OUTPUT_PDF_DIR = './output_pdf'  # โฟลเดอร์ output PDF
os.makedirs(OUTPUT_PDF_DIR, exist_ok=True)

# Subject → English slug mapping (เพิ่มได้เรื่อยๆ)
SUBJECT_SLUG = {
    'คณิตศาสตร์':    'mathematics',
    'ฟิสิกส์':       'physics',
    'เคมี':          'chemistry',
    'ชีววิทยา':      'biology',
    'ภาษาอังกฤษ':   'english',
    'ภาษาไทย':       'thai',
    'ประวัติศาสตร์': 'history',
    'คอมพิวเตอร์':   'computer',
    'วิทยาศาสตร์':   'science',
    'สังคมศึกษา':    'social',
    'ดนตรี':         'music',
    'ศิลปะ':         'art',
    'พลศึกษา':       'physical_education',
}

LEVEL_SLUG = {
    'ประถมศึกษา':         'primary',
    'ม.ต้น':              'secondary_lower',
    'ม.ปลาย':             'secondary_upper',
    'มหาวิทยาลัยปี 1':   'university_yr1',
    'มหาวิทยาลัยปี 2-4': 'university_yr2_4',
    'บัณฑิตศึกษา':        'graduate',
}

def subject_to_slug(subject: str) -> str:
    """แปลงชื่อวิชาเป็น slug ภาษาอังกฤษ"""
    s = subject.strip()
    if s in SUBJECT_SLUG:
        return SUBJECT_SLUG[s]
    # fallback: strip Thai, lowercase, replace space
    import re as _re
    slug = _re.sub(r'[^\w\s-]', '', s)
    slug = _re.sub(r'\s+', '_', slug.strip()).lower()
    return slug or 'subject'

def make_output_pdf_path(prefix: str, subject: str, level: str = '', topic: str = '') -> str:
    """สร้าง path PDF ชื่อภาษาอังกฤษใน output_pdf/"""
    ts    = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    subj  = subject_to_slug(subject)
    lvl   = LEVEL_SLUG.get(level.strip(), level.strip().lower().replace(' ','_')) if level.strip() else ''
    parts = [prefix, subj]
    if lvl:    parts.append(lvl)
    if topic.strip():
        import re as _re
        t = _re.sub(r'[^\w\s-]', '', topic.strip())
        t = _re.sub(r'\s+', '_', t)[:30].lower()
        if t: parts.append(t)
    parts.append(ts)
    filename = '_'.join(parts) + '.pdf'
    return os.path.join(OUTPUT_PDF_DIR, filename)

print('✅ Config พร้อม (v18 + RAW_DATA + output_pdf)')


# ══════════════════════════════════════════
# Cell 3 — ChromaDB + Purpose
# ══════════════════════════════════════════

_chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
_collection    = _chroma_client.get_or_create_collection(
    name=COLLECTION_NAME, metadata={'hnsw:space': 'cosine'}
)

PURPOSE_EXAM  = 'exam'
PURPOSE_SHEET = 'sheet'
PURPOSE_BOTH  = 'both'
PURPOSE_LABELS = {
    PURPOSE_EXAM:  'ข้อสอบ',
    PURPOSE_SHEET: 'ชีทสอน',
    PURPOSE_BOTH:  'ทั้งสองอย่าง',
}

def has_documents(category=None, subject=None, purpose=None):
    if _collection.count() == 0: return False
    where = _build_where(category, subject, purpose)
    if where:
        return len(_collection.get(where=where, limit=1)['ids']) > 0
    return True

def _build_where(category=None, subject=None, purpose=None):
    """v16: สร้าง ChromaDB where clause รองรับ category, subject และ purpose"""
    conditions = []
    if category and category != CATEGORY_ALL:
        conditions.append({'category': category})
    if subject and subject.strip():
        conditions.append({'subject_norm': subject.strip().lower()})
    if purpose and purpose != PURPOSE_BOTH:
        conditions.append({'$or': [{'purpose': purpose}, {'purpose': PURPOSE_BOTH}]})
    if len(conditions) == 0:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {'$and': conditions}

def get_doc_list(category=None, subject=None):
    if _collection.count() == 0: return []
    where = _build_where(category, subject)
    if where:
        metas = _collection.get(where=where, limit=_collection.count())['metadatas']
    else:
        metas = _collection.get(limit=_collection.count())['metadatas']
    return sorted(set(m['doc_id'] for m in metas))

def get_doc_markdown():
    if _collection.count() == 0: return '*(ยังไม่มีเอกสาร)*'
    all_metas = _collection.get(limit=_collection.count())['metadatas']
    lines = []
    for cat in CATEGORIES:
        docs_in_cat = [m for m in all_metas if m.get('category') == cat]
        if not docs_in_cat:
            continue
        lines.append(f'**📂 {cat}:**')
        doc_info = {}
        for m in docs_in_cat:
            doc_id = m['doc_id']
            if doc_id not in doc_info:
                doc_info[doc_id] = {
                    'subject': m.get('subject', ''),
                    'purpose': m.get('purpose', PURPOSE_BOTH),
                }
        for doc_id, info in sorted(doc_info.items()):
            subj_badge = f' `{info["subject"]}`' if info['subject'] else ''
            purp_icon  = {'exam': '📋', 'sheet': '📖', 'both': '📋📖'}.get(info['purpose'], '📋📖')
            lines.append(f'- {purp_icon} {doc_id}{subj_badge}')
        lines.append('')
    no_cat = sorted(set(
        m['doc_id'] for m in all_metas if not m.get('category')
    ))
    if no_cat:
        lines.append('**📂 ไม่ระบุหมวด:**')
        lines += [f'- 📄 {d}' for d in no_cat]
    return '\n'.join(lines) or '*(ยังไม่มีเอกสาร)*'

def _get_doc_markdown_by_purpose(purpose):
    """แสดง docs เฉพาะ purpose ที่เลือก"""
    if _collection.count() == 0: return '*(ยังไม่มีเอกสาร)*'
    all_metas = _collection.get(limit=_collection.count())['metadatas']
    if purpose == PURPOSE_BOTH:
        filtered = [m for m in all_metas if m.get('purpose', PURPOSE_BOTH) == PURPOSE_BOTH]
    else:
        filtered = [m for m in all_metas
                    if m.get('purpose', PURPOSE_BOTH) in (purpose, PURPOSE_BOTH)]
    if not filtered:
        return '*(ยังไม่มีเอกสาร)*'
    lines = []
    for cat in CATEGORIES:
        docs_in_cat = [m for m in filtered if m.get('category') == cat]
        if not docs_in_cat:
            continue
        lines.append(f'**📂 {cat}:**')
        doc_info = {}
        for m in docs_in_cat:
            doc_id = m['doc_id']
            if doc_id not in doc_info:
                doc_info[doc_id] = m.get('subject', '')
        for doc_id, subj in sorted(doc_info.items()):
            subj_badge = f' `{subj}`' if subj else ''
            lines.append(f'- 📄 {doc_id}{subj_badge}')
        lines.append('')
    return '\n'.join(lines) or '*(ยังไม่มีเอกสาร)*'

def _get_doc_choices_filtered(purpose_filter='all'):
    """Filtered doc choices for delete checkboxes"""
    if _collection.count() == 0: return []
    all_data = _collection.get(limit=_collection.count())
    seen = {}
    for meta in all_data['metadatas']:
        did = meta['doc_id']
        p   = meta.get('purpose', PURPOSE_BOTH)
        if purpose_filter != 'all' and p != purpose_filter:
            continue
        if did not in seen:
            lbl = did
            if meta.get('subject'):  lbl += f'  [{meta["subject"]}]'
            if meta.get('category'): lbl += f'  ({meta["category"]})'
            purp_icon = {'exam': '📋', 'sheet': '📖', 'both': '📋📖'}.get(p, '📋📖')
            lbl += f'  {purp_icon}{PURPOSE_LABELS.get(p, p)}'
            seen[did] = lbl
    return [(lbl, did) for did, lbl in sorted(seen.items())]

print(f'✅ ChromaDB พร้อม (v16) — {_collection.count()} chunks')


# ══════════════════════════════════════════
# Cell 4 — RAG Functions
# ══════════════════════════════════════════

def extract_text_from_pdf(path):
    text = ''
    with open(path, 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        for i, page in enumerate(reader.pages):
            text += f'\n[หน้า {i+1}]\n{page.extract_text() or ""}'
    return text

def chunk_text(text):
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + CHUNK_SIZE].strip())
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return [c for c in chunks if len(c) > 50]

def get_embedding(text):
    return ollama_embeddings(model=EMBED_MODEL, prompt=text)['embedding']

def ingest_pdf(file_path, category='อื่นๆ', subject='', purpose=PURPOSE_BOTH):
    """v16: บันทึก purpose ใน metadata ด้วย"""
    doc_id = os.path.splitext(os.path.basename(file_path))[0]
    chunks = chunk_text(extract_text_from_pdf(file_path))
    ids, embeds, docs, metas = [], [], [], []
    subject_norm = subject.strip().lower()
    for i, chunk in enumerate(chunks):
        ids.append(f'{doc_id}_chunk_{i}')
        embeds.append(get_embedding(chunk))
        docs.append(chunk)
        metas.append({
            'source':       file_path,
            'doc_id':       doc_id,
            'chunk_no':     i,
            'category':     category,
            'subject':      subject.strip(),
            'subject_norm': subject_norm,
            'purpose':      purpose,          # ✅ v16: เก็บ purpose
        })
    _collection.upsert(ids=ids, embeddings=embeds, documents=docs, metadatas=metas)
    return doc_id, len(chunks)

def delete_document(doc_id):
    all_data = _collection.get(limit=_collection.count())
    ids_to_delete = [id_ for id_, meta in zip(all_data['ids'], all_data['metadatas']) if meta['doc_id'] == doc_id]
    if ids_to_delete: _collection.delete(ids=ids_to_delete)

def _count_with_filter(category=None, subject=None):
    if _collection.count() == 0: return 0
    where = _build_where(category, subject)
    if not where:
        return _collection.count()
    result = _collection.get(where=where)
    return len(result['ids'])

def retrieve_context(query, category=None, subject=None, purpose=None):
    """v16: filter ด้วย purpose ด้วย"""
    if _collection.count() == 0: return ''

    def _query(where, n):
        results = _collection.query(
            query_embeddings=[get_embedding(query)],
            n_results=n,
            where=where,
        )
        chunks  = results['documents'][0]
        sources = [m['source'] for m in results['metadatas'][0]]
        return '\n\n'.join(f'[{os.path.basename(s)}]\n{c}' for c, s in zip(chunks, sources))

    if subject and subject.strip():
        where1 = _build_where(category, subject, purpose)
        cnt1   = _count_with_filter(category, subject)
        if cnt1 > 0:
            ctx = _query(where1, min(TOP_K, cnt1))
            print(f'[RAG] subject+category+purpose filter: {cnt1} chunks → ใช้ {min(TOP_K,cnt1)}')
            return ctx

        where2 = _build_where(None, subject, purpose)
        cnt2   = _count_with_filter(None, subject)
        if cnt2 > 0:
            ctx = _query(where2, min(TOP_K, cnt2))
            print(f'[RAG] subject-only filter: {cnt2} chunks → ใช้ {min(TOP_K,cnt2)}')
            return ctx
        print(f'[RAG] ไม่พบเอกสารวิชา "{subject}" — fallback to category')

    where3 = _build_where(category, None, purpose)
    cnt3   = _count_with_filter(category, None)
    if cnt3 > 0:
        ctx = _query(where3, min(TOP_K, cnt3))
        print(f'[RAG] category-only filter: {cnt3} chunks → ใช้ {min(TOP_K,cnt3)}')
        return ctx

    return ''

print('✅ RAG functions พร้อม (v16 — purpose filter)')


# ══════════════════════════════════════════
# Cell 4b — Scan Raw Data Folder (v18)
# ══════════════════════════════════════════

import pathlib

def get_raw_data_subjects() -> list[str]:
    """ดึงรายชื่อ folder วิชาใน Raw Data/"""
    base = pathlib.Path(RAW_DATA_PATH)
    if not base.exists():
        return []
    return sorted([d.name for d in base.iterdir() if d.is_dir()])

def get_raw_data_pdfs(subject_folder: str = None) -> list[str]:
    """ดึง PDF paths จาก Raw Data/<subject_folder>/ (หรือทั้งหมดถ้าไม่ระบุ)"""
    base = pathlib.Path(RAW_DATA_PATH)
    if not base.exists():
        return []
    if subject_folder:
        folder = base / subject_folder
        if not folder.exists():
            return []
        return sorted([str(p) for p in folder.glob('*.pdf')])
    # ทั้งหมดทุก sub-folder
    return sorted([str(p) for p in base.rglob('*.pdf')])

def ingest_raw_data_folder(subject_folder: str, category: str = 'อื่นๆ',
                            subject_label: str = '', purpose: str = PURPOSE_BOTH,
                            progress_cb=None) -> tuple[int, list[str]]:
    """
    Ingest PDF ทุกไฟล์จาก Raw Data/<subject_folder>/
    คืน (จำนวนไฟล์ที่สำเร็จ, รายการข้อความผล)
    """
    pdfs   = get_raw_data_pdfs(subject_folder)
    if not pdfs:
        return 0, [f'ไม่พบ PDF ใน Raw Data/{subject_folder}/']

    subj   = subject_label.strip() or subject_folder
    msgs   = []
    success = 0
    for i, path in enumerate(pdfs):
        if progress_cb:
            progress_cb(i, len(pdfs), os.path.basename(path))
        try:
            doc_id, n = ingest_pdf(path, category, subj, purpose)
            msgs.append(f'✅ {os.path.basename(path)} → {n} chunks')
            success += 1
        except Exception as e:
            msgs.append(f'❌ {os.path.basename(path)}: {e}')

    return success, msgs

def scan_raw_data_summary() -> str:
    """สร้าง markdown summary ของ Raw Data folder"""
    subjects = get_raw_data_subjects()
    if not subjects:
        return f'*(ไม่พบ folder `{RAW_DATA_PATH}` หรือไม่มี sub-folder)*'
    lines = [f'**📁 Raw Data** (`{RAW_DATA_PATH}`)']
    for s in subjects:
        pdfs = get_raw_data_pdfs(s)
        lines.append(f'- 📂 **{s}** — {len(pdfs)} ไฟล์ PDF')
    return '\n'.join(lines)

print(f'✅ Scan Raw Data พร้อม (v18) — {len(get_raw_data_subjects())} subjects found')


# ══════════════════════════════════════════
# Cell 5 — Generate Exam
# ══════════════════════════════════════════

def sanitize_json_string(raw):
    result, in_string, escape = [], False, False
    for ch in raw:
        if escape: result.append(ch); escape = False; continue
        if ch == '\\' and in_string: result.append(ch); escape = True; continue
        if ch == '"': in_string = not in_string; result.append(ch); continue
        if in_string and ord(ch) < 0x20:
            result.append({'\n':'\\n','\r':'\\r','\t':'\\t'}.get(ch, f'\\u{ord(ch):04x}'))
        else: result.append(ch)
    return ''.join(result)

def repair_json(raw):
    raw = sanitize_json_string(raw)
    raw = re.sub(r',\s*([\}\]])', r'\1', raw)
    stack, in_string, escape = [], False, False
    for ch in raw:
        if escape: escape = False; continue
        if ch == '\\' and in_string: escape = True; continue
        if ch == '"': in_string = not in_string; continue
        if in_string: continue
        if ch in ('{', '['): stack.append(ch)
        elif ch in ('}', ']'):
            if stack: stack.pop()
    if in_string: raw += '"'
    for ch in reversed(stack): raw += '}' if ch == '{' else ']'
    return raw

def parse_json_safe(raw):
    raw = re.sub(r'^```(?:json)?\s*', '', raw.strip(), flags=re.MULTILINE)
    raw = re.sub(r'\s*```\s*$', '', raw, flags=re.MULTILINE)
    match = re.search(r'\{[\s\S]*', raw)
    if not match: raise ValueError(f'ไม่พบ JSON:\n{raw[:400]}')
    raw = match.group()
    for fn in (json.loads, lambda x: json.loads(sanitize_json_string(x)), lambda x: json.loads(repair_json(x))):
        try: return fn(raw)
        except json.JSONDecodeError: pass
    raise ValueError(f'JSON repair ล้มเหลว\n{raw[:200]}')

def extract_partial_questions(raw):
    match = re.search(r'"questions"\s*:\s*\[', raw)
    if not match: return {}, []
    header = {}
    for field in ('title', 'subject', 'level', 'exam_type'):
        m = re.search(rf'"{field}"\s*:\s*"([^"]*)', raw)
        if m: header[field] = m.group(1)
    questions, i, depth, obj_start = [], match.end(), 0, None
    while i < len(raw):
        ch = raw[i]
        if ch == '{':
            if depth == 0: obj_start = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and obj_start is not None:
                obj_str = raw[obj_start:i+1]
                try: questions.append(json.loads(obj_str))
                except json.JSONDecodeError:
                    try: questions.append(json.loads(repair_json(obj_str)))
                    except Exception: pass
                obj_start = None
        i += 1
    return header, questions

def normalize_questions(questions):
    for i, q in enumerate(questions, start=1):
        if 'no' not in q or not isinstance(q.get('no'), (int, float)): q['no'] = i
        else: q['no'] = int(q['no'])
        if 'type' not in q or q['type'] not in ('mc', 'sa'):
            q['type'] = 'mc' if q.get('choices') else 'sa'
    return questions

BATCH_SIZE = 10

def dedup_questions(questions):
    seen, result = set(), []
    for q in questions:
        key = re.sub(r'\s+', ' ', q.get('question', '')).strip().lower()[:80]
        if key and key not in seen:
            seen.add(key); result.append(q)
    return result

def validate_questions(questions, topic=''):
    result = []
    for q in questions:
        has_q = bool(q.get('question', '').strip())
        has_a = bool(q.get('answer', '').strip())
        if has_q and has_a: result.append(q)
        else: print(f"[SKIP] ข้อ {q.get('no','?')} ไม่มี {'question' if not has_q else 'answer'}")
    return result

def renumber_questions(questions):
    for i, q in enumerate(questions, start=1): q['no'] = i
    return questions

def generate_exam(subject, num_q, level, topic='', category=None, exam_type='ปรนัย (5 ตัวเลือก)', max_retries=3):
    cat_str = f' [{category}]' if category and category != CATEGORY_ALL else ''
    if topic.strip():
        base_prompt = (f'สร้างข้อสอบวิชา {subject} ระดับ{level} จำนวน {num_q} ข้อ '
                       f'เรื่อง {topic} เท่านั้น ทุกข้อต้องเกี่ยวกับ{topic}โดยตรง{cat_str}')
    else:
        base_prompt = f'สร้างข้อสอบวิชา {subject}{cat_str} ระดับ{level} จำนวน {num_q} ข้อ'

    _base_system = EXAM_TYPE_PROMPT.get(exam_type, PROMPT_MC)
    if topic.strip():
        system_prompt = (f'STRICT TOPIC CONSTRAINT: You must ONLY create questions about "{topic}". '
                         f'Every single question must be directly related to "{topic}". '
                         f'Do NOT include questions about any other topic.\n\n') + _base_system
    else:
        system_prompt = _base_system

    search_query, fallback_query = (f'{subject} {topic}'.strip() if topic.strip() else subject), subject
    effective_cat = category
    if category and category != CATEGORY_ALL and not has_documents(category, subject):
        if has_documents(): effective_cat = CATEGORY_ALL

    if has_documents(effective_cat):
        # ✅ v16: ใช้ purpose=PURPOSE_EXAM เพื่อดึงเฉพาะ docs ของข้อสอบ
        context = retrieve_context(search_query, effective_cat, subject=subject, purpose=PURPOSE_EXAM)
        if context and len(context) < 200 and search_query != fallback_query:
            ctx2 = retrieve_context(fallback_query, effective_cat, subject=subject, purpose=PURPOSE_EXAM)
            if len(ctx2) > len(context): context = ctx2
        if context:
            prompt = (f'[REFERENCE DOCUMENTS]\n\n{context}\n\n[END OF REFERENCE]\n\n'
                      f'คำสั่ง: {base_prompt}\nสำคัญ: สร้างข้อสอบจากเนื้อหาใน REFERENCE เท่านั้น'
                      + (f'\nเตือน: ทุกข้อต้องเป็นเรื่อง {topic} เท่านั้น' if topic.strip() else ''))
        else:
            prompt = base_prompt
    else:
        prompt = base_prompt

    if num_q > BATCH_SIZE:
        all_questions, header_data, collected = [], None, 0
        consecutive_failures = 0
        while collected < num_q:
            need, b_size, b_attempt, b_got = num_q - collected, min(num_q - collected, BATCH_SIZE), 0, 0
            print(f'[BATCH] ต้องการอีก {need} ข้อ → generate {b_size} ข้อ')
            while b_attempt < 3:
                b_attempt += 1
                try:
                    b_data = generate_exam(subject, b_size, level, topic, category, exam_type, max_retries)
                    got_qs = b_data.get('questions', [])
                    if not got_qs: continue
                    if header_data is None: header_data = b_data
                    prev = len(all_questions)
                    all_questions.extend(got_qs)
                    all_questions = dedup_questions(all_questions)
                    collected, b_got = len(all_questions), len(all_questions) - prev
                    print(f'[BATCH] attempt {b_attempt}: +{b_got} รวม {collected}/{num_q}')
                    break
                except Exception as e: print(f'[BATCH] attempt {b_attempt} ERROR: {e}')
            if b_got == 0:
                consecutive_failures += 1
                if consecutive_failures >= 2: break
            else: consecutive_failures = 0
        if all_questions:
            header_data['questions'] = renumber_questions(all_questions)
            return header_data
        raise ValueError('Batch generate ล้มเหลว')

    for attempt in range(1, max_retries + 1):
        response = chat(model=MODEL_NAME,
                        messages=[{'role':'system','content':system_prompt},{'role':'user','content':prompt}],
                        options={'num_predict': 32768})
        raw = response.message.content
        try:
            data = parse_json_safe(raw)
            if data.get('questions'):
                qs = renumber_questions(dedup_questions(validate_questions(normalize_questions(data['questions']), topic)))
                got = len(qs)
                print(f'[OK] ได้ {got}/{num_q} ข้อ')
                if got >= num_q:
                    data['questions'] = qs[:num_q]
                    return data
                elif got >= max(1, num_q - 1):  # ขาดไม่เกิน 1 ข้อ — ยอมรับได้
                    data['questions'] = qs
                    return data
                else:
                    print(f'[RETRY] ได้แค่ {got}/{num_q} ข้อ — retry')
                    prompt_extra = f'\n\nสำคัญมาก: ต้องการข้อสอบครบ {num_q} ข้อ ได้รับมาแค่ {got} ข้อ กรุณาสร้างให้ครบ {num_q} ข้อ'
                    if attempt == 1: prompt = prompt + prompt_extra
        except (ValueError, json.JSONDecodeError): pass
        header, questions = extract_partial_questions(raw)
        if questions:
            print(f'[PARTIAL RESCUE attempt {attempt}] ได้ {len(questions)}/{num_q} ข้อ')
            return {'title': header.get('title', f'ข้อสอบวิชา {subject}'), 'subject': header.get('subject', subject),
                    'level': header.get('level', level), 'exam_type': header.get('exam_type', 'mc'),
                    'questions': renumber_questions(dedup_questions(validate_questions(normalize_questions(questions), topic)))}
        print(f'[RETRY {attempt}/{max_retries}]')
        prompt += '\n\nREMINDER: ตอบด้วย valid JSON เท่านั้น'
    raise ValueError(f'ล้มเหลวหลัง {max_retries} ครั้ง')

print('✅ Generate exam พร้อม (v16)')


# ══════════════════════════════════════════
# Cell 5b — Generate Study Sheet
# ══════════════════════════════════════════

PROMPT_SHEET = (
    "You are a Thai science/math teacher creating a COMPREHENSIVE PRINTED WORKSHEET BOOKLET (ใบงาน) "
    "for students. The booklet must be VERY LONG with rich, detailed content. "
    "Always respond in Thai. OUTPUT: strict JSON ONLY — no markdown, no extra text.\n"
    "\n"
    "REQUIRED JSON STRUCTURE:\n"
    "{\n"
    "  \"title\": \"ใบงาน เรื่อง <topic>\",\n"
    "  \"subject\": \"<วิชา>\",\n"
    "  \"level\": \"<ระดับ>\",\n"
    "  \"topic\": \"<หัวข้อ>\",\n"
    "  \"teacher\": \"ครูผู้สอน\",\n"
    "  \"intro\": \"<บทนำ 5-8 ประโยค อธิบายเรื่องแบบละเอียดเป็นกันเอง>\",\n"
    "  \"sections\": [\n"
    "    {\n"
    "      \"heading\": \"ส่วนที่ 1: ความรู้พื้นฐานและนิยาม\",\n"
    "      \"intro\": \"<อธิบาย section นี้ 2-3 ประโยค>\",\n"
    "      \"items\": [\n"
    "        {\n"
    "          \"no\": \"1)\",\n"
    "          \"question\": \"<คำถามหลักพร้อมบริบทยาว>\",\n"
    "          \"sub_items\": [\n"
    "            {\"no\": \"1.1)\", \"question\": \"<คำถามย่อย>\", \"answer_lines\": 3},\n"
    "            {\"no\": \"1.2)\", \"question\": \"<คำถามย่อย>\", \"answer_lines\": 2}\n"
    "          ]\n"
    "        }\n"
    "      ]\n"
    "    },\n"
    "    {\n"
    "      \"heading\": \"ส่วนที่ 2: สูตรและการคำนวณ\",\n"
    "      \"intro\": \"<อธิบาย section นี้>\",\n"
    "      \"items\": [\n"
    "        {\n"
    "          \"no\": \"1)\",\n"
    "          \"question\": \"<คำถาม>\",\n"
    "          \"formula_box\": \"<สูตร>\",\n"
    "          \"sub_items\": [\n"
    "            {\"no\": \"1.1)\", \"question\": \"<คำถาม>\", \"answer_inline\": \"<คำตอบ>\"},\n"
    "            {\"no\": \"1.2)\", \"question\": \"<โจทย์คำนวณ>\", \"answer_lines\": 4}\n"
    "          ]\n"
    "        }\n"
    "      ]\n"
    "    },\n"
    "    {\n"
    "      \"heading\": \"ส่วนที่ 3: การประยุกต์และโจทย์ปัญหา\",\n"
    "      \"intro\": \"<อธิบาย section นี้>\",\n"
    "      \"items\": []\n"
    "    }\n"
    "  ],\n"
    "  \"note\": \"<หมายเหตุท้ายใบงาน>\"\n"
    "}\n"
    "\n"
    "!!CRITICAL VOLUME REQUIREMENTS — MUST FOLLOW!!\n"
    "- sections: ต้องมีอย่างน้อย 5 sections ชัดเจน เช่น ความรู้พื้นฐาน / นิยามและสูตร / การคำนวณ / การประยุกต์ / โจทย์ท้าทาย\n"
    "- แต่ละ section ต้องมี items อย่างน้อย 3-5 ข้อหลัก\n"
    "- แต่ละ item ต้องมี sub_items อย่างน้อย 5-7 ข้อย่อย\n"
    "- question ต้องยาวและมีบริบทชัดเจน ไม่ใช่แค่ประโยคสั้นๆ\n"
    "- answer_lines: ใช้ 3-5 สำหรับคำถามที่ต้องการคำตอบยาว, 1-2 สำหรับสั้น\n"
    "- formula_box: ทุก section ที่มีสูตรคำนวณต้องใส่ formula_box\n"
    "- intro ของแต่ละ section ต้องอธิบายยาว 3-4 ประโยค\n"
    "- รวมทั้งหมดต้องมี sub_items ไม่น้อยกว่า 100 ข้อย่อย\n"
    "- MATH: inline $...$ block $$...$$ เท่านั้น\n"
    "- ทุก field ต้องเป็น JSON ที่ valid\n"
    "JSON ONLY."
)
_REQUIRED_SECTIONS = ["สูตรและหลักการสำคัญ", "สรุปเนื้อหา", "ตัวอย่างโจทย์พร้อมวิธีทำ"]



def _rescue_sheet_sections(raw, subject, level, topic_str):
    """Extract sections+items+sub_items จาก JSON ที่อาจ truncated หรือ broken"""
    import re, json as _json

    # ── strategy 1: strip think block + standard parse ──
    clean = re.sub(r'<think>[\s\S]*?</think>', '', raw, flags=re.IGNORECASE).strip()
    clean = re.sub(r'^```(?:json)?\s*', '', clean, flags=re.MULTILINE)
    clean = re.sub(r'\s*```\s*$', '', clean, flags=re.MULTILINE)
    m = re.search(r'\{[\s\S]*', clean)
    if m:
        try:
            data = _json.loads(m.group())
            if data.get('sections'):
                return data
        except Exception:
            pass

    # ── strategy 2: repair truncated JSON แล้ว parse ──
    if m:
        fragment = m.group()
        # ปิด strings/brackets ที่ค้างอยู่
        in_str, esc = False, False
        stack = []
        for ch in fragment:
            if esc: esc = False; continue
            if ch == '\\' and in_str: esc = True; continue
            if ch == '"': in_str = not in_str; continue
            if in_str: continue
            if ch in ('{', '['): stack.append(ch)
            elif ch in ('}', ']'):
                if stack: stack.pop()
        repaired = fragment
        if in_str: repaired += '"'
        for ch in reversed(stack):
            repaired += '}' if ch == '{' else ']'
        try:
            data = _json.loads(repaired)
            if data.get('sections'):
                # กรอง sections ที่มี items
                secs = data['sections']
                valid_secs = [s for s in secs if s.get('items') or s.get('heading')]
                if valid_secs:
                    data['sections'] = valid_secs
                    return data
        except Exception:
            pass

    # ── strategy 3: extract objects โดย depth-tracking ──
    def extract_objects(text, key_must_have):
        """Extract JSON objects ที่มี key ที่กำหนด"""
        found = []
        i = 0
        while i < len(text):
            if text[i] == '{':
                depth, j, in_s, esc = 0, i, False, False
                while j < len(text):
                    c = text[j]
                    if esc: esc = False; j += 1; continue
                    if c == '\\' and in_s: esc = True; j += 1; continue
                    if c == '"': in_s = not in_s; j += 1; continue
                    if in_s: j += 1; continue
                    if c == '{': depth += 1
                    elif c == '}':
                        depth -= 1
                        if depth == 0:
                            obj_str = text[i:j+1]
                            try:
                                obj = _json.loads(obj_str)
                                if key_must_have in obj:
                                    found.append(obj)
                            except Exception:
                                # ลอง repair
                                try:
                                    fixed = obj_str
                                    if not fixed.rstrip().endswith('}'):
                                        fixed += '}'
                                    obj = _json.loads(fixed)
                                    if key_must_have in obj:
                                        found.append(obj)
                                except Exception:
                                    pass
                            break
                    j += 1
            i += 1
        return found

    # extract sections
    raw_to_use = clean if m else raw
    section_objs = extract_objects(raw_to_use, 'heading')

    if section_objs:
        # rebuild sections — attach items ถ้ายังไม่มี
        sections = []
        for sec in section_objs:
            if not sec.get('items'):
                sec['items'] = []
            sections.append(sec)

        # ถ้า items ว่างทั้งหมด ลอง extract items แยก
        total_items = sum(len(s.get('items', [])) for s in sections)
        if total_items == 0:
            all_items = extract_objects(raw_to_use, 'sub_items')
            if all_items:
                # กระจาย items เข้า sections
                per_sec = max(1, len(all_items) // len(sections))
                for i, sec in enumerate(sections):
                    start = i * per_sec
                    end   = start + per_sec if i < len(sections)-1 else len(all_items)
                    sec['items'] = all_items[start:end]

        # ถ้ายัง ลอง extract sub_items ทั้งหมดรวมเป็น section เดียว
        if sum(len(s.get('items', [])) for s in sections) == 0:
            sub_objs = [o for o in extract_objects(raw_to_use, 'answer_lines')
                        + extract_objects(raw_to_use, 'answer_inline') if o.get('no')]
            if sub_objs:
                # ทำ items จาก sub_items
                chunk = 5
                items_built = []
                for ci in range(0, len(sub_objs), chunk):
                    chunk_subs = sub_objs[ci:ci+chunk]
                    items_built.append({
                        'no': f'{ci//chunk+1})',
                        'question': f'แบบฝึกหัดชุดที่ {ci//chunk+1}',
                        'sub_items': chunk_subs
                    })
                if sections:
                    sections[0]['items'] = items_built
                else:
                    sections = [{'heading': 'คำถามและแบบฝึกหัด', 'items': items_built}]

        if sections:
            # ดึง metadata จาก raw
            def _get_field(name):
                match = re.search(rf'"{name}"\s*:\s*"([^"]+)"', raw_to_use)
                return match.group(1) if match else ''

            return {
                'title': _get_field('title') or f'ใบงาน เรื่อง {topic_str or subject}',
                'subject': _get_field('subject') or subject,
                'level':   _get_field('level')   or level,
                'topic':   _get_field('topic')   or topic_str or 'ทั่วไป',
                'teacher': _get_field('teacher') or 'ครูผู้สอน',
                'intro':   _get_field('intro')   or '',
                'note':    _get_field('note')    or '',
                'sections': sections
            }

    # ── strategy 4: plain text fallback ──
    text_body = re.sub(r'[\{\}\[\]"]', '', raw).strip()[:3000]
    if len(text_body) > 200:
        return {
            'title': f'ใบงาน เรื่อง {topic_str or subject}',
            'subject': subject, 'level': level,
            'topic': topic_str or 'ทั่วไป',
            'teacher': 'ครูผู้สอน', 'intro': '', 'note': '',
            'sections': [{'heading': 'เนื้อหา', 'intro': text_body[:1500], 'items': []}]
        }
    return None


# ── volume targets ─────────────────────────────────────
_SHEET_SECTION_NAMES = [
    "ส่วนที่ 1: ความรู้พื้นฐานและนิยาม",
    "ส่วนที่ 2: สูตรและหลักการสำคัญ",
    "ส่วนที่ 3: การคำนวณและวิธีทำ",
    "ส่วนที่ 4: การประยุกต์ใช้งาน",
    "ส่วนที่ 5: โจทย์ท้าทายและสรุป",
]
_MIN_SECTIONS   = 5
_MIN_ITEMS_PER  = 3   # items ต่อ section
_MIN_SUBS_PER   = 4   # sub_items ต่อ item
_MIN_TOTAL_SUBS = 100  # รวม sub_items ขั้นต่ำ (≈ 20 หน้า A4)


def _count_sub_items(data):
    total = 0
    for sec in data.get("sections", []):
        for item in sec.get("items", []):
            total += max(1, len(item.get("sub_items", [])))
    return total


def _merge_sheet_data(base, extra):
    """รวม sections จาก extra เข้า base"""
    existing_headings = {s.get("heading", "") for s in base.get("sections", [])}
    for sec in extra.get("sections", []):
        h = sec.get("heading", "")
        if h and h not in existing_headings:
            base["sections"].append(sec)
            existing_headings.add(h)
        else:
            # merge items เข้า section ที่มีอยู่แล้ว
            for bs in base["sections"]:
                if bs.get("heading") == h:
                    bs.setdefault("items", []).extend(sec.get("items", []))
                    break
    return base


def _pad_sheet_sections(data, subject, level, topic_str, target_subs=_MIN_TOTAL_SUBS):
    """ถ้า sub_items ยังไม่ถึง target — generate section เพิ่มเติมจาก LLM"""
    current = _count_sub_items(data)
    if current >= target_subs:
        return data
    need_secs = max(1, (target_subs - current + 19) // 20)  # ~20 subs/section
    existing = {s.get("heading","") for s in data.get("sections",[])}
    extra_names = [
        "ทบทวนและสรุปเนื้อหา",
        "โจทย์ประยุกต์และสถานการณ์จริง",
        "แบบทดสอบก่อนสอบ",
        "กิจกรรมสืบเสาะหาความรู้",
        "โจทย์คิดวิเคราะห์ขั้นสูง",
    ]
    sec_no = len(data.get("sections", [])) + 1
    for ename in extra_names:
        if _count_sub_items(data) >= target_subs:
            break
        full_name = f"ส่วนที่ {sec_no}: {ename}"
        if full_name in existing:
            sec_no += 1; continue
        print(f"[PAD] generate section เพิ่ม: {full_name}")
        sec = _generate_one_section(
            subject, level, topic_str, full_name, sec_no, max_retries=2
        )
        data["sections"].append(sec)
        sec_no += 1
    return data


# ── prompt สำหรับ generate ทีละ 1 section ──
_PROMPT_SECTION = (
    "You are a Thai teacher. Always respond in Thai. OUTPUT: strict JSON ONLY.\n"
    "สร้าง 1 section ของใบงาน ตามรูปแบบนี้:\n"
    "{\n"
    "  \"heading\": \"ส่วนที่ X: <ชื่อหัวข้อ>\",\n"
    "  \"intro\": \"<อธิบาย 2-3 ประโยค>\",\n"
    "  \"items\": [\n"
    "    {\n"
    "      \"no\": \"1)\",\n"
    "      \"question\": \"<โจทย์หลักพร้อมบริบท>\",\n"
    "      \"formula_box\": \"<สูตร ถ้ามี>\",\n"
    "      \"sub_items\": [\n"
    "        {\"no\": \"1.1)\", \"question\": \"<คำถาม>\", \"answer_lines\": 3},\n"
    "        {\"no\": \"1.2)\", \"question\": \"<คำถาม>\", \"answer_inline\": \"<คำตอบ>\"}\n"
    "      ]\n"
    "    }\n"
    "  ]\n"
    "}\n"
    "RULES:\n"
    "- items: 3-4 ข้อหลัก\n"
    "- sub_items: 4-6 ข้อย่อยต่อ item\n"
    "- formula_box: ใส่เฉพาะข้อที่มีสูตร\n"
    "- answer_lines: 2-4, answer_inline สำหรับคำตอบสั้น\n"
    "- MATH: $...$ หรือ $$...$$ เท่านั้น\n"
    "JSON ONLY."
)

def _generate_one_section(subject, level, topic_str, section_name, section_no,
                           context="", max_retries=3):
    """Generate 1 section JSON — retry ถ้าได้ sub_items น้อยกว่า 8"""
    _MIN_SUBS_PER_SEC = 8  # ขั้นต่ำต่อ section
    best_data, best_subs = None, 0

    base_prompt = (
        f"สร้าง section '{section_name}' (ส่วนที่ {section_no}) "
        f"ของใบงานวิชา {subject} เรื่อง {topic_str or subject} ระดับ {level}\n"
        f"ต้องการอย่างน้อย 3 ข้อหลัก แต่ละข้อมี 4-6 ข้อย่อย รวมไม่น้อยกว่า 12 ข้อย่อย"
    )
    if context:
        base_prompt = f"[REFERENCE]\n{context[:800]}\n[END]\n\n" + base_prompt
    prompt = base_prompt

    for attempt in range(1, max_retries+1):
        resp = chat(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": _PROMPT_SECTION},
                {"role": "user",   "content": prompt}
            ],
            options={"num_predict": 8192}
        )
        raw = resp.message.content
        data = None
        try:
            data = parse_json_safe(raw)
            if not data.get("heading"):
                data["heading"] = section_name
        except Exception:
            pass

        # rescue ถ้า parse ล้มเหลว
        if data is None or not data.get("items"):
            import json as _json, re as _re
            def _obj_extract(text, key):
                found = []
                i = 0
                while i < len(text):
                    if text[i] == "{":
                        depth, j, in_s, esc = 0, i, False, False
                        while j < len(text):
                            c = text[j]
                            if esc: esc = False; j += 1; continue
                            if c == "\\" and in_s: esc = True; j += 1; continue
                            if c == '"': in_s = not in_s; j += 1; continue
                            if in_s: j += 1; continue
                            if c == "{": depth += 1
                            elif c == "}":
                                depth -= 1
                                if depth == 0:
                                    try:
                                        obj = _json.loads(text[i:j+1])
                                        if key in obj: found.append(obj)
                                    except: pass
                                    break
                            j += 1
                    i += 1
                return found
            items = _obj_extract(raw, "sub_items")
            if items:
                data = {"heading": section_name, "intro": "", "items": items}

        if data and data.get("items"):
            n_subs = sum(len(it.get("sub_items", [])) for it in data["items"])
            print(f"[SEC {section_no} attempt {attempt}] {len(data['items'])} items, {n_subs} subs")
            if n_subs > best_subs:
                best_data, best_subs = data, n_subs
            if n_subs >= _MIN_SUBS_PER_SEC:
                return data  # ✅ พอแล้ว
            # ยังน้อย — retry พร้อม hint
            prompt = base_prompt + f"\n\nเตือน: ครั้งที่แล้วได้ {n_subs} ข้อย่อย ยังไม่ถึง 12 กรุณาเพิ่ม items และ sub_items"
        else:
            prompt = base_prompt + "\n\nREMINDER: ต้องตอบด้วย JSON ที่มี items array"

    # คืน best ที่ได้ (หรือ empty ถ้าล้มทั้งหมด)
    if best_data:
        print(f"[SEC {section_no}] ใช้ best: {best_subs} subs")
        return best_data
    return {"heading": section_name, "intro": "", "items": []}
def generate_study_sheet(subject, level, topic="", category=None, max_retries=2):
    topic_str = topic.strip()

    # ── context ──
    eff_cat = category
    if category and category != CATEGORY_ALL and not has_documents(category, subject):
        if has_documents(): eff_cat = CATEGORY_ALL
    sq = f"{subject} {topic_str}".strip() if topic_str else subject
    ctx = retrieve_context(sq, eff_cat, subject=subject, purpose=PURPOSE_SHEET) if has_documents(eff_cat) else ""
    if ctx:
        print(f"[SHEET RAG] {len(ctx)} chars")
    else:
        print("[SHEET] no context — LLM knowledge")

    # ── generate header (title/intro/note) ──
    header_prompt = (
        f'สร้าง header ของใบงานวิชา {subject} เรื่อง {topic_str or subject} ระดับ {level} '
        f'ตอบเป็น JSON: {{"title":"ใบงาน เรื่อง ...","subject":"...","level":"...","topic":"...","teacher":"ครูผู้สอน","intro":"<5 ประโยค>","note":"<หมายเหตุ>"}}'
    )
    header_data = {
        "title": f"ใบงาน เรื่อง {topic_str or subject}",
        "subject": subject, "level": level,
        "topic": topic_str or subject,
        "teacher": "ครูผู้สอน", "intro": "", "note": "",
        "sections": []
    }
    try:
        resp = chat(
            model=MODEL_NAME,
            messages=[{"role":"system","content":"You are a Thai teacher. OUTPUT: JSON ONLY."},
                      {"role":"user","content":header_prompt}],
            options={"num_predict": 1024}
        )
        hraw = resp.message.content
        hdata = parse_json_safe(hraw)
        for k in ("title","subject","level","topic","teacher","intro","note"):
            if hdata.get(k): header_data[k] = hdata[k]
        print(f"[SHEET] header OK: {header_data['title'][:40]}")
    except Exception as e:
        print(f"[SHEET] header fallback: {e}")

    # ── generate 5 sections ทีละ section ──
    section_defs = [
        "ความรู้พื้นฐานและนิยาม",
        "สูตรและหลักการสำคัญ",
        "การคำนวณและวิธีทำ",
        "การประยุกต์ใช้งานจริง",
        "โจทย์ท้าทายและสรุป",
    ]

    all_subs = 0
    for sec_no, sec_name in enumerate(section_defs, 1):
        print(f"[SHEET] generating section {sec_no}/5: {sec_name}")
        full_name = f"ส่วนที่ {sec_no}: {sec_name}"
        sec = _generate_one_section(subject, level, topic_str, full_name, sec_no,
                                    context=ctx, max_retries=max_retries)
        header_data["sections"].append(sec)
        n = sum(len(i.get("sub_items",[])) for i in sec.get("items",[]))
        all_subs += n
        print(f"[SHEET] section {sec_no}: {len(sec.get('items',[]))} items, {n} sub_items")

    print(f"[SHEET] รวม {all_subs} sub_items ใน 5 sections")

    # ── pad ถ้าน้อยกว่า target ──
    if all_subs < _MIN_TOTAL_SUBS:
        print(f"[SHEET] pad จาก {all_subs} → {_MIN_TOTAL_SUBS}")
        header_data = _pad_sheet_sections(header_data, subject, level, topic_str, _MIN_TOTAL_SUBS)

    print(f"[SHEET OK] สรุป {_count_sub_items(header_data)} sub_items")
    return header_data



_WS_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: 'Sarabun', 'Kanit', sans-serif;
  font-size: 14pt;
  color: #111;
  line-height: 1.9;
  background: #fff;
}
.page {
  width: 210mm;
  min-height: 297mm;
  margin: 0 auto;
  padding: 14mm 20mm 22mm 20mm;
}
/* ── header ── */
.ws-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  margin-bottom: 6px;
  font-size: 11pt;
  color: #444;
}
.ws-title-box {
  background: #1a3a5c;
  color: #fff;
  text-align: center;
  font-size: 14pt;
  font-weight: 700;
  padding: 7px 16px;
  border-radius: 4px;
  margin-bottom: 18px;
}
/* ── intro section ── */
.ws-intro-label {
  font-size: 13pt;
  font-weight: 700;
  text-decoration: underline;
  margin-bottom: 6px;
  color: #111;
}
.ws-intro-body {
  padding-left: 28px;
  margin-bottom: 20px;
  line-height: 2.0;
}
/* ── section heading ── */
.ws-section-heading {
  background: #e8edf2;
  border-left: 5px solid #1a3a5c;
  padding: 6px 14px;
  font-size: 13.5pt;
  font-weight: 700;
  color: #1a3a5c;
  margin: 22px 0 10px 0;
  border-radius: 0 4px 4px 0;
  page-break-after: avoid;
}
.ws-section-intro {
  padding-left: 14px;
  margin-bottom: 14px;
  color: #333;
  font-size: 13pt;
  line-height: 1.9;
  border-left: 2px solid #c8d6e5;
}
/* ── directive ── */
.ws-directive {
  font-size: 13pt;
  font-weight: 700;
  text-decoration: underline;
  margin-bottom: 12px;
  color: #111;
}
/* ── items ── */
.ws-item {
  margin-bottom: 16px;
  page-break-inside: avoid;
}
.ws-item-q {
  margin-bottom: 6px;
  line-height: 1.9;
}
.ws-item-no {
  font-weight: 700;
  margin-right: 4px;
}
/* formula box */
.ws-formula {
  display: inline-block;
  border: 2px solid #333;
  border-radius: 4px;
  padding: 4px 16px;
  font-size: 13.5pt;
  font-weight: 700;
  margin: 8px 0 10px 20px;
  background: #f8f8f8;
}
/* sub items */
.ws-sub-item {
  margin-left: 28px;
  margin-bottom: 10px;
  page-break-inside: avoid;
}
.ws-sub-q {
  line-height: 1.9;
  margin-bottom: 2px;
}
.ws-sub-no {
  font-weight: 600;
  margin-right: 4px;
}
/* answer area */
.ws-blank-line {
  border-bottom: 1.5px dotted #888;
  margin: 4px 0;
  height: 26px;
  display: block;
  width: 100%;
}
.ws-blank-inline {
  display: inline-block;
  border-bottom: 1.5px dotted #888;
  height: 22px;
  vertical-align: bottom;
}
/* note */
.ws-note {
  margin-top: 24px;
  font-size: 11.5pt;
  color: #444;
  border-top: 1px solid #ccc;
  padding-top: 10px;
  font-style: italic;
}
/* page break */
.ws-page-break {
  page-break-before: always;
  break-before: page;
}
mjx-container { display: inline-block !important; vertical-align: middle; }
@media print {
  @page { margin: 14mm 20mm; size: A4; }
  body { margin: 0; }
  .page { padding: 0 !important; width: 100%; min-height: auto; }
  .ws-section-heading { page-break-after: avoid; }
  .ws-item { page-break-inside: avoid; }
  .ws-sub-item { page-break-inside: avoid; }
}
"""

_MJ_HEAD_WS = (
    "<link href='https://fonts.googleapis.com/css2?family=Sarabun:wght@400;600;700&"
    "family=Kanit:wght@400;600;700&display=swap' rel='stylesheet'>"
    "<script>window.MathJax={tex:{inlineMath:[['$','$']],displayMath:[['$$','$$']],"
    "processEscapes:true},svg:{fontCache:'global'}};</script>"
    "<script src='https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js'></script>"
)
_MJ_BOOT_WS = (
    "<script>function w(){if(window.MathJax&&MathJax.startup&&MathJax.startup.promise)"
    "{MathJax.startup.promise.then(()=>MathJax.typesetPromise([document.body]))"
    ".then(()=>{window._mjDone=true;});}else{setTimeout(w,200);}} w();</script>"
)


def _dot_lines(n):
    """สร้างเส้น dotted n บรรทัดสำหรับช่องตอบ"""
    return ''.join('<span class="ws-blank-line"></span>' for _ in range(max(1, int(n))))


def build_sheet_html(data):
    subject = data.get("subject", "")
    level   = data.get("level", "")
    topic   = data.get("topic", "")
    title   = data.get("title", f"ใบงาน เรื่อง {topic or subject}")
    teacher = data.get("teacher", "ครูผู้สอน")
    intro   = data.get("intro", "")
    note    = data.get("note", "")

    def _decode(s):
        return fix_latex(post_fix_sequence(
            s.replace("\\n\\n", "\n\n").replace("\\n", "\n")
        ))

    def _fix_formula(s):
        """แปลง formula_box string ให้พร้อม render MathJax"""
        import re as _re
        # decode \$ → $ (LLM บางครั้ง escape dollar)
        s = s.replace(r"\$", "$")
        s = s.strip()
        if not s: return s
        # ถ้าไม่มี $ เลย และมี math chars → ห่อ $$...$$
        if "$" not in s and _re.search(r'[_^\\{}=+\-*/]|[A-Za-z]{2}', s):
            return f"$${s}$$"
        # ถ้ามี $ อยู่แล้ว → ใช้ fix_latex ปกติ
        return fix_latex(s)

    # ── header ──
    page_html = (
        f'<div class="ws-top">'
        f'<span>{teacher}</span>'
        f'<span>วิชา {subject} &nbsp;|&nbsp; ระดับ {level}</span>'
        f'</div>'
        f'<div class="ws-title-box">{_decode(title)}</div>'
    )

    # ── intro ──
    if intro:
        intro_decoded = _decode(intro).replace("\n\n", "</p><p>").replace("\n", "<br>")
        page_html += (
            f'<div class="ws-intro-label">บทนำ :</div>'
            f'<div class="ws-intro-body"><p>{intro_decoded}</p></div>'
        )

    # ── sections ──
    sections = data.get("sections", [])
    for sec_idx, sec in enumerate(sections):
        heading  = _decode(sec.get("heading", f"ส่วนที่ {sec_idx+1}"))
        sec_intro = _decode(sec.get("intro", ""))

        # page break ก่อนทุก section (ยกเว้นแรก)
        if sec_idx > 0:
            page_html += '<div class="ws-page-break"></div>'

        page_html += f'<div class="ws-section-heading">{heading}</div>'

        if sec_intro:
            sec_intro_html = sec_intro.replace("\n\n", "</p><p>").replace("\n", "<br>")
            page_html += f'<div class="ws-section-intro"><p>{sec_intro_html}</p></div>'

        for item in sec.get("items", []):
            no_main = item.get("no", "")
            q_main  = _decode(item.get("question", ""))
            page_html += (
                f'<div class="ws-item">'
                f'<div class="ws-item-q">'
                f'<span class="ws-item-no">{no_main}</span>{q_main}'
                f'</div>'
            )

            # formula box
            if item.get("formula_box"):
                fb = _fix_formula(item["formula_box"])
                page_html += f'<div class="ws-formula">{fb}</div>'

            # diagram
            if item.get("diagram"):
                _b64 = generate_diagram_b64(item["diagram"])
                if _b64:
                    page_html += diagram_to_html(_b64, width=260)

            # sub_items
            for sub in item.get("sub_items", []):
                no_sub = sub.get("no", "")
                q_sub  = _decode(sub.get("question", ""))
                page_html += (
                    f'<div class="ws-sub-item">'
                    f'<div class="ws-sub-q">'
                    f'<span class="ws-sub-no">{no_sub}</span>{q_sub}'
                )

                if "answer_inline" in sub:
                    # ซ่อนเฉลย — แสดง blank line แทน
                    ans_len = len(sub.get("answer_inline", ""))
                    blank_w = max(100, min(320, ans_len * 14))
                    page_html += (
                        f' <span class="ws-blank-inline" style="min-width:{blank_w}px;">'
                        f'&nbsp;</span>'
                    )
                    page_html += '</div>'
                else:
                    page_html += '</div>'
                    lines = sub.get("answer_lines", 2)
                    page_html += _dot_lines(lines)

                page_html += '</div>'  # ws-sub-item

            page_html += '</div>'  # ws-item

    # ── note ──
    if note:
        page_html += f'<div class="ws-note">* {_decode(note)}</div>'

    return (
        f"<!DOCTYPE html><html lang='th'><head><meta charset='UTF-8'>{_MJ_HEAD_WS}"
        f"<style>{_WS_CSS}</style></head><body>"
        f"<div class='page'>{page_html}</div>"
        f"{_MJ_BOOT_WS}</body></html>"
    )

async def _render_pdf(html, path, min_pages=1):
    from playwright.async_api import async_playwright
    import asyncio as _a
    hp = path.replace(".pdf", "_preview.html")
    open(hp, "w", encoding="utf-8").write(html)
    async with async_playwright() as p:
        br = await p.chromium.launch()
        pg = await br.new_page(viewport={"width": 1000, "height": 1200})
        await pg.goto(f"file://{os.path.abspath(hp)}", wait_until="networkidle", timeout=60000)
        try:
            await pg.wait_for_function("window._mjDone===true", timeout=45000)
            print("[OK] MathJax")
        except Exception:
            print("[WARN] MathJax timeout")
        await _a.sleep(2.0)
        await pg.pdf(
            path=path, format="A4", print_background=True,
            margin={"top": "14mm", "bottom": "14mm", "left": "20mm", "right": "20mm"}
        )
        # ── ตรวจจำนวนหน้า ──
        if min_pages > 1:
            try:
                import fitz as _fitz
                doc = _fitz.open(path)
                actual_pages = doc.page_count
                doc.close()
                print(f"[PDF] actual pages: {actual_pages} (ต้องการ ≥ {min_pages})")
                if actual_pages < min_pages:
                    # inject spacer แล้ว re-render
                    need_pages = min_pages - actual_pages
                    spacer_html = ''.join(
                        f'<div style="page-break-before:always;height:257mm;display:block"></div>'
                        for _ in range(need_pages)
                    )
                    # แทรก spacer ก่อน </body>
                    padded_html = html.replace('</body>', spacer_html + '</body>')
                    open(hp, "w", encoding="utf-8").write(padded_html)
                    pg2 = await br.new_page(viewport={"width": 1000, "height": 1200})
                    await pg2.goto(f"file://{os.path.abspath(hp)}", wait_until="networkidle", timeout=60000)
                    try:
                        await pg2.wait_for_function("window._mjDone===true", timeout=30000)
                    except Exception:
                        pass
                    await _a.sleep(1.5)
                    await pg2.pdf(
                        path=path, format="A4", print_background=True,
                        margin={"top": "14mm", "bottom": "14mm", "left": "20mm", "right": "20mm"}
                    )
                    await pg2.close()
                    print(f"[PDF] padded to {min_pages} pages")
            except ImportError:
                print("[WARN] fitz ไม่พบ — ข้ามการตรวจจำนวนหน้า")
            except Exception as _pe:
                print(f"[WARN] page count check error: {_pe}")
        await br.close()


def make_sheet_pdf(d, topic: str = '', level: str = ''):
    """v18: save sheet PDF ไปที่ output_pdf/ ด้วยชื่อภาษาอังกฤษ"""
    subj  = d.get('subject', 'sheet')
    lvl   = level or d.get('level', '')
    out   = make_output_pdf_path('sheet', subj, lvl, topic)
    asyncio.run(_render_pdf(build_sheet_html(d), out, min_pages=20))
    return out


def sheet_to_markdown(data):
    """แปลง sheet data เป็น markdown สำหรับแสดงใน chat"""
    lines = [f"## {data.get('title', 'ใบงาน')}"]
    lines.append(f"วิชา **{data.get('subject','')}** · ระดับ {data.get('level','')} · หัวข้อ: {data.get('topic','')}")
    lines.append("")
    if data.get("intro"):
        lines.append(f"**บทนำ:** {data['intro'][:200]}{'...' if len(data.get('intro',''))>200 else ''}")
        lines.append("")
    for sec in data.get("sections", []):
        lines.append(f"### {sec.get('heading','')}")
        if sec.get("intro"):
            lines.append(sec["intro"][:150])
        for item in sec.get("items", [])[:2]:  # แสดงแค่ 2 items ตัวอย่าง
            lines.append(f"**{item.get('no','')}** {item.get('question','')[:100]}")
            for sub in item.get("sub_items", [])[:2]:
                lines.append(f"&nbsp;&nbsp;{sub.get('no','')} {sub.get('question','')[:80]}")
        n_items = sum(len(s.get('items',[])) for s in data.get('sections',[]))
        n_subs  = sum(len(i.get('sub_items',[])) for s in data.get('sections',[]) for i in s.get('items',[]))
        lines.append("")
    lines.append(f"---")
    lines.append(f"📄 **{len(data.get('sections',[]))} sections** · **{n_subs} ข้อย่อย** · พร้อมสร้าง PDF")
    return "\n".join(lines)


print("✅ Study Sheet พร้อม (v16)")


# ══════════════════════════════════════════
# Cell 6 — LaTeX Fixer
# ══════════════════════════════════════════


# ══════════════════════════════════════════
# Cell 6b — Diagram Generator (matplotlib)
# ══════════════════════════════════════════

import io, base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import numpy as np
from matplotlib import font_manager as _fm

# ─── Thai font setup ──────────────────────────────────────
_THAI_FONT = None
for _fp in [
    '/usr/share/fonts/opentype/tlwg/Loma.otf',
    '/usr/share/fonts/truetype/tlwg/Loma.ttf',
    '/usr/share/fonts/opentype/tlwg/Loma-Bold.otf',
]:
    try:
        _fm.fontManager.addfont(_fp)
        _THAI_FONT = _fm.FontProperties(fname=_fp).get_name()
        break
    except Exception:
        pass
if _THAI_FONT:
    import matplotlib as _mpl
    _mpl.rcParams['font.family'] = _THAI_FONT
    print(f'[DIAGRAM] Thai font: {_THAI_FONT}')
else:
    print('[DIAGRAM] ใช้ DejaVu Sans (Thai อาจแสดงเป็นสี่เหลี่ยม)')

# ─── palette ──────────────────────────────────────────────
_C = {'blue':'#2563EB','red':'#DC2626','green':'#16A34A',
      'orange':'#EA580C','purple':'#7C3AED','gray':'#6B7280',
      'light':'#EFF6FF','dark':'#1E3A5F','text':'#111827'}

def _fig_to_b64(fig, dpi=110):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

def _label(ax, x, y, txt, fs=11, color='#111827', ha='center', va='center', bold=False):
    w = 'bold' if bold else 'normal'
    kw = {'fontfamily': _THAI_FONT} if _THAI_FONT else {}
    ax.text(x, y, txt, fontsize=fs, color=color, ha=ha, va=va, fontweight=w, **kw)

# ── rectangle ─────────────────────────────────────────────
def _draw_rectangle(ax, p):
    w  = float(p.get('width',  p.get('w', 6)))
    h  = float(p.get('height', p.get('h', 4)))
    lw = p.get('label_width',  str(int(w)) if w == int(w) else str(w))
    lh = p.get('label_height', str(int(h)) if h == int(h) else str(h))
    diag = p.get('diagonal', False)
    # body
    rect = mpatches.FancyBboxPatch((0.5, 0.5), w, h,
        boxstyle='square,pad=0', lw=2, edgecolor=_C['blue'], facecolor=_C['light'])
    ax.add_patch(rect)
    # right-angle mark
    s = min(w, h) * 0.06
    ax.plot([0.5, 0.5+s, 0.5+s],[0.5+s, 0.5+s, 0.5], lw=1.2, color=_C['gray'])
    # dimension labels
    _label(ax, 0.5+w/2, 0.5-0.35, lw, fs=12, bold=True, color=_C['dark'])
    _label(ax, 0.5-0.45, 0.5+h/2, lh, fs=12, bold=True, color=_C['dark'])
    if diag:
        ax.plot([0.5, 0.5+w],[0.5, 0.5+h], lw=1.8,
                color=_C['red'], linestyle='--', zorder=3)
        c = np.hypot(w, h)
        lc = p.get('label_diag', f'{c:.2f}'.rstrip('0').rstrip('.'))
        _label(ax, 0.5+w/2+0.25, 0.5+h/2+0.15, lc, fs=11, color=_C['red'])
    # corner labels
    corners = p.get('corners', {})
    offsets = {'A':(-0.22,-0.22),'B':(w+0.22,-0.22),'C':(w+0.22,h+0.22),'D':(-0.22,h+0.22)}
    for k,(ox,oy) in offsets.items():
        lbl = corners.get(k, k)
        _label(ax, 0.5+ox, 0.5+oy, lbl, fs=11, bold=True, color=_C['dark'])
    pad = max(w, h)*0.25
    ax.set_xlim(0.5-pad, 0.5+w+pad)
    ax.set_ylim(0.5-pad, 0.5+h+pad)
    ax.set_aspect('equal')

# ── right_triangle ────────────────────────────────────────
def _draw_right_triangle(ax, p):
    a  = float(p.get('a', 3))   # horizontal leg
    b  = float(p.get('b', 4))   # vertical leg
    la = p.get('label_a', str(int(a)) if a==int(a) else str(a))
    lb = p.get('label_b', str(int(b)) if b==int(b) else str(b))
    c  = np.hypot(a, b)
    lc = p.get('label_c', f'{c:.2f}'.rstrip('0').rstrip('.') if p.get('c') else '')
    pts = np.array([[0,0],[a,0],[0,b],[0,0]])
    ax.fill(pts[:,0], pts[:,1], color=_C['light'], zorder=0)
    ax.plot(pts[:,0], pts[:,1], lw=2, color=_C['blue'])
    ax.plot([a,0],[0,b], lw=2, color=_C['blue'])
    # right-angle box
    s = min(a,b)*0.07
    ax.plot([s,s,0],[0,s,s], lw=1.2, color=_C['gray'])
    # side labels
    _label(ax, a/2, -min(a,b)*0.13, la, fs=12, bold=True, color=_C['dark'])
    _label(ax, -min(a,b)*0.16, b/2, lb, fs=12, bold=True, color=_C['dark'])
    if lc:
        _label(ax, a/2+min(a,b)*0.14, b/2+min(a,b)*0.12, lc, fs=12, bold=True, color=_C['red'])
    # vertex labels
    verts = {'A':(0,0),'B':(a,0),'C':(0,b)}
    offs  = {'A':(-0.2,-0.22),'B':(0.22,-0.22),'C':(-0.22,0.22)}
    for k,(vx,vy) in verts.items():
        lbl = p.get(f'label_{k.lower()}', k)
        ox,oy = offs[k]
        d = min(a,b)*0.08
        _label(ax, vx+ox*d/0.2, vy+oy*d/0.22, lbl, fs=11, bold=True, color=_C['dark'])
    pad = max(a,b)*0.28
    ax.set_xlim(-pad, a+pad); ax.set_ylim(-pad, b+pad)
    ax.set_aspect('equal')

# ── circle ────────────────────────────────────────────────
def _draw_circle(ax, p):
    r   = float(p.get('radius', p.get('r', 3)))
    lr  = p.get('label_r', f'r = {r}')
    ld  = p.get('label_d', '')
    circ = plt.Circle((0,0), r, lw=2, edgecolor=_C['blue'],
                       facecolor=_C['light'], zorder=1)
    ax.add_patch(circ)
    ax.plot([0,0],[0,r], lw=1.8, color=_C['red'], zorder=2)
    _label(ax, r*0.35, r*0.55, lr, fs=12, bold=True, color=_C['red'])
    if ld:
        ax.plot([-r,r],[0,0], lw=1.5, color=_C['purple'], linestyle='--', zorder=2)
        _label(ax, 0, -r*0.18, ld, fs=12, bold=True, color=_C['purple'])
    ax.plot(0, 0, 'o', ms=5, color=_C['dark'], zorder=3)
    pad = r*0.22
    ax.set_xlim(-r-pad, r+pad); ax.set_ylim(-r-pad, r+pad)
    ax.set_aspect('equal')

# ── number_line ───────────────────────────────────────────
def _draw_number_line(ax, p):
    lo    = float(p.get('min', -5))
    hi    = float(p.get('max',  5))
    marks = p.get('marks', [])   # list of {value, label, color}
    span  = hi - lo
    ax.annotate('', xy=(hi+span*0.08, 0), xytext=(lo-span*0.08, 0),
                arrowprops=dict(arrowstyle='->', lw=1.8, color=_C['dark']))
    step = max(1, int(span//10))
    for v in range(int(lo), int(hi)+1, step):
        ax.plot(v, 0, '|', ms=8, color=_C['gray'], lw=1.5)
        _label(ax, v, -0.22, str(v), fs=10, color=_C['gray'])
    for mk in marks:
        v  = float(mk.get('value', 0))
        lbl = str(mk.get('label', ''))
        col = mk.get('color', _C['red'])
        ax.plot(v, 0, 'o', ms=9, color=col, zorder=3)
        _label(ax, v, 0.28, lbl, fs=12, bold=True, color=col)
    ax.set_xlim(lo-span*0.15, hi+span*0.15)
    ax.set_ylim(-0.7, 0.9)
    ax.set_aspect('auto')

# ── coordinate_axes ───────────────────────────────────────
def _draw_coordinate_axes(ax, p):
    xmax = float(p.get('xmax', 6)); xmin = float(p.get('xmin', -6))
    ymax = float(p.get('ymax', 6)); ymin = float(p.get('ymin', -6))
    points = p.get('points', [])   # [{x,y,label,color}]
    lines  = p.get('lines',  [])   # [{x1,y1,x2,y2,color,label}]
    ax.annotate('', xy=(xmax*1.1,0), xytext=(xmin*1.1,0),
                arrowprops=dict(arrowstyle='->', lw=1.5, color=_C['dark']))
    ax.annotate('', xy=(0,ymax*1.1), xytext=(0,ymin*1.1),
                arrowprops=dict(arrowstyle='->', lw=1.5, color=_C['dark']))
    for v in range(int(xmin), int(xmax)+1):
        if v: ax.plot(v,0,'|',ms=5,color=_C['gray'],lw=1); _label(ax,v,-0.45,str(v),fs=9,color=_C['gray'])
    for v in range(int(ymin), int(ymax)+1):
        if v: ax.plot(0,v,'_',ms=5,color=_C['gray'],lw=1); _label(ax,-0.4,v,str(v),fs=9,color=_C['gray'],ha='right')
    _label(ax, xmax*1.15, -0.5, 'x', fs=12, bold=True, color=_C['dark'])
    _label(ax, 0.35, ymax*1.12, 'y', fs=12, bold=True, color=_C['dark'])
    for ln in lines:
        x1,y1,x2,y2 = float(ln['x1']),float(ln['y1']),float(ln['x2']),float(ln['y2'])
        col = ln.get('color', _C['blue'])
        ax.plot([x1,x2],[y1,y2], lw=2, color=col)
        if ln.get('label'):
            _label(ax, (x1+x2)/2+0.2, (y1+y2)/2+0.2, ln['label'], fs=11, color=col)
    for pt in points:
        px,py = float(pt['x']),float(pt['y'])
        col = pt.get('color', _C['red'])
        ax.plot(px,py,'o',ms=8,color=col,zorder=4)
        _label(ax, px+0.25, py+0.3, pt.get('label',''), fs=11, bold=True, color=col)
    pad = 0.8
    ax.set_xlim(xmin*1.2-pad, xmax*1.2+pad)
    ax.set_ylim(ymin*1.2-pad, ymax*1.2+pad)
    ax.set_aspect('equal')

# ── force_diagram ─────────────────────────────────────────
def _draw_force_diagram(ax, p):
    cx, cy = 0, 0
    obj_w, obj_h = 1.2, 0.8
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx-obj_w/2, cy-obj_h/2), obj_w, obj_h,
        boxstyle='square,pad=0', lw=2,
        edgecolor=_C['dark'], facecolor='#D1D5DB'))
    forces = p.get('forces', [])
    for f in forces:
        mag   = float(f.get('magnitude', 1))
        angle = float(f.get('angle', 0))     # degrees from +x axis
        label = f.get('label', 'F')
        col   = f.get('color', _C['blue'])
        scale = 1.4 * mag / max(abs(fl.get('magnitude',1)) for fl in forces)
        dx = scale * np.cos(np.radians(angle))
        dy = scale * np.sin(np.radians(angle))
        ox = cx + (obj_w/2+0.05) * np.cos(np.radians(angle))
        oy = cy + (obj_h/2+0.05) * np.sin(np.radians(angle))
        ax.annotate('', xy=(ox+dx, oy+dy), xytext=(ox, oy),
                    arrowprops=dict(arrowstyle='->', lw=2, color=col))
        _label(ax, ox+dx*1.2, oy+dy*1.2, label, fs=11, bold=True, color=col)
    lim = 2.5
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')

# ── bar_chart ─────────────────────────────────────────────
def _draw_bar_chart(ax, p):
    labels = p.get('labels', ['A','B','C','D'])
    values = [float(v) for v in p.get('values', [3,5,2,4])]
    colors_list = [_C['blue'],_C['red'],_C['green'],_C['orange'],_C['purple']]
    bars = ax.bar(labels, values,
                  color=[colors_list[i%len(colors_list)] for i in range(len(labels))],
                  edgecolor='white', linewidth=1.5, width=0.55)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(values)*0.02,
                str(val), ha='center', va='bottom', fontsize=11, fontweight='bold', color=_C['dark'])
    if p.get('xlabel'): ax.set_xlabel(p['xlabel'], fontsize=11)
    if p.get('ylabel'): ax.set_ylabel(p['ylabel'], fontsize=11)
    ax.set_ylim(0, max(values)*1.25)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=10)

# ── inclined_plane ────────────────────────────────────────
def _draw_inclined_plane(ax, p):
    angle = float(p.get('angle', 30))
    L     = float(p.get('length', 5))
    rad   = np.radians(angle)
    # slope
    sx, sy = L*np.cos(rad), L*np.sin(rad)
    ax.fill([0,sx,sx,0,0],[0,0+0.0,0+0.0,0,0],color='#9CA3AF')   # ground
    ax.plot([0,sx],[0,sy], lw=2.5, color=_C['dark'])
    ax.plot([sx,sx],[0,sy], lw=1.5, color=_C['gray'], linestyle='--')
    ax.plot([0,sx],[0,0],   lw=1.5, color=_C['gray'], linestyle='--')
    # angle arc
    theta = np.linspace(0, rad, 40)
    ax.plot(0.6*np.cos(theta), 0.6*np.sin(theta), color=_C['red'], lw=1.5)
    _label(ax, 0.95, 0.18, f'{int(angle)}°', fs=11, bold=True, color=_C['red'])
    # block on slope
    bw = L*0.13
    bx = sx*0.5 - bw*np.cos(rad)/2
    by = sy*0.5 - bw*np.sin(rad)/2
    rot = matplotlib.transforms.Affine2D().rotate_around(bx+bw/2, by+bw/2, rad) + ax.transData
    blk = mpatches.FancyBboxPatch((bx,by), bw, bw*0.8,
        boxstyle='square,pad=0', lw=2,
        edgecolor=_C['dark'], facecolor=_C['orange'],
        transform=rot)
    ax.add_patch(blk)
    pad = L*0.15
    ax.set_xlim(-pad, sx+pad); ax.set_ylim(-pad*0.5, sy+pad)
    ax.set_aspect('equal')

# ── spring ────────────────────────────────────────────────
def _draw_spring(ax, p):
    natural  = float(p.get('natural_length', 3))
    extended = float(p.get('extended_length', 4.5))
    label    = p.get('label', f'ยืด {extended-natural:.1f} หน่วย')
    # wall
    ax.fill([-0.15,0,0,-0.15],[-0.5,-0.5,natural+0.8,natural+0.8], color='#9CA3AF')
    # spring coils
    n_coils = 10
    t = np.linspace(0, n_coils*2*np.pi, 300)
    sx = 0.22 * np.sin(t)
    sy = np.linspace(0.1, extended-0.1, 300)
    ax.plot(sx, sy, lw=2, color=_C['blue'])
    # natural length marker
    ax.annotate('', xy=(0.6, natural), xytext=(0.6, 0),
                arrowprops=dict(arrowstyle='<->', lw=1.2, color=_C['gray']))
    _label(ax, 1.1, natural/2, f'L₀={natural}', fs=10, color=_C['gray'], ha='left')
    # extension marker
    ax.annotate('', xy=(0.6, extended), xytext=(0.6, natural),
                arrowprops=dict(arrowstyle='<->', lw=1.2, color=_C['red']))
    _label(ax, 1.1, (natural+extended)/2, f'Δx', fs=11, bold=True, color=_C['red'], ha='left')
    # block
    bx, by = -0.3, extended
    ax.add_patch(mpatches.FancyBboxPatch((bx, by), 0.6, 0.45,
        boxstyle='square,pad=0', lw=2, edgecolor=_C['dark'], facecolor=_C['orange']))
    ax.set_xlim(-0.6, 1.8)
    ax.set_ylim(-0.3, extended+0.8)
    ax.set_aspect('auto')

# ── pie_chart ─────────────────────────────────────────────
def _draw_pie_chart(ax, p):
    labels = p.get('labels', ['A','B','C'])
    sizes  = [float(v) for v in p.get('sizes', [40,35,25])]
    colors_list = [_C['blue'],_C['red'],_C['green'],_C['orange'],_C['purple'],'#0891B2','#BE185D']
    explode = [0.03]*len(sizes)
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, explode=explode,
        colors=colors_list[:len(sizes)],
        autopct='%1.1f%%', startangle=90,
        wedgeprops=dict(linewidth=1.5, edgecolor='white'),
        textprops=dict(fontsize=11))
    for at in autotexts:
        at.set_fontsize(10); at.set_fontweight('bold'); at.set_color('white')

# ── dispatcher ────────────────────────────────────────────
_DRAWERS = {
    'rectangle':       _draw_rectangle,
    'right_triangle':  _draw_right_triangle,
    'circle':          _draw_circle,
    'number_line':     _draw_number_line,
    'coordinate_axes': _draw_coordinate_axes,
    'force_diagram':   _draw_force_diagram,
    'bar_chart':       _draw_bar_chart,
    'pie_chart':       _draw_pie_chart,
    'inclined_plane':  _draw_inclined_plane,
    'spring':          _draw_spring,
}

def generate_diagram_b64(diagram_spec):
    """รับ dict {type, params} คืน base64 PNG string หรือ None"""
    if not diagram_spec or not isinstance(diagram_spec, dict):
        return None
    dtype = diagram_spec.get('type','').strip().lower()
    params = diagram_spec.get('params', {})
    drawer = _DRAWERS.get(dtype)
    if not drawer:
        return None
    try:
        is_pie    = (dtype == 'pie_chart')
        is_bar    = (dtype == 'bar_chart')
        is_force  = (dtype == 'force_diagram')
        is_spring = (dtype == 'spring')
        if is_pie:
            figsize = (4, 4)
        elif is_force:
            figsize = (3.5, 3.5)
        elif is_spring:
            figsize = (3, 4)
        else:
            figsize = (4, 3)
        fig, ax = plt.subplots(figsize=figsize)
        if not is_pie and not is_bar:
            ax.set_xticks([]); ax.set_yticks([])
            ax.spines[['top','right','bottom','left']].set_visible(False)
            ax.set_facecolor('white')
        elif is_bar:
            ax.set_facecolor('#F9FAFB')
            ax.grid(axis='y', color='#E5E7EB', linewidth=0.8, zorder=0)
        fig.patch.set_facecolor('white')
        drawer(ax, params)
        return _fig_to_b64(fig, dpi=120)
    except Exception as e:
        print(f'[DIAGRAM ERR] {dtype}: {e}')
        return None

def diagram_to_html(b64, caption='', width=280):
    """แปลง base64 PNG เป็น <figure> HTML"""
    if not b64:
        return ''
    cap_html = f'<figcaption style="font-size:10pt;color:#6B7280;text-align:center;margin-top:4px">{caption}</figcaption>' if caption else ''
    return (f'<figure style="margin:10px auto;text-align:center;display:block">'
            f'<img src="data:image/png;base64,{b64}" '
            f'style="max-width:{width}px;width:100%;border:1px solid #E5E7EB;'
            f'border-radius:6px;padding:6px;background:#fff" alt="diagram">'
            f'{cap_html}</figure>')

print("✅ Diagram Generator พร้อม (v17) — 10 types")

def fix_matrix_text(text):
    if not text: return text
    def _make_bmat(rows_raw):
        rows = []
        for row in rows_raw:
            cells = [c.strip() for c in re.split(r'\s{2,}|&|\t', row.strip()) if c.strip()]
            if cells: rows.append(' & '.join(cells))
        return ('$\\begin{bmatrix} ' + ' \\\\ '.join(rows) + ' \\end{bmatrix}$') if rows else None
    def _replace(m):
        if text[:m.start()].count('$') % 2 == 1: return m.group(0)
        content = m.group(1)
        if ';' in content:
            result = _make_bmat(content.split(';'))
            return result if result else m.group(0)
        parts = re.split(r'\s{2,}', content.strip())
        if len(parts) >= 2:
            return '$\\begin{bmatrix} ' + ' & '.join(p.strip() for p in parts if p.strip()) + ' \\end{bmatrix}$'
        return m.group(0)
    return re.sub(r'\[([a-zA-Z0-9 +\-;]{3,60})\]', _replace, text)

def fix_latex(text):
    text = fix_matrix_text(text)
    if not text: return ''
    text = text.replace('\\[','$$').replace('\\]','$$').replace('\\(','$').replace('\\)','$')
    if '$' in text: return text
    if not re.search(r'\\[a-zA-Z]', text): return text
    def read_brace_group(s, i):
        if i >= len(s) or s[i] != '{': return i
        depth = 1; i += 1
        while i < len(s) and depth > 0:
            if s[i] == '{': depth += 1
            elif s[i] == '}': depth -= 1
            i += 1
        return i
    def extract_latex_span(s, start):
        i = start + 1; n = len(s)
        if i >= n: return i
        if s[i].isalpha():
            while i < n and s[i].isalpha(): i += 1
        else: return i + 1
        while i < n:
            j = i
            while j < n and s[j] == ' ': j += 1
            if j >= n: break
            if s[j] == '[':
                j += 1
                while j < n and s[j] != ']': j += 1
                j += 1; i = j
            elif s[j] == '{': i = read_brace_group(s, j)
            elif s[j] in ('^','_'):
                j += 1
                if j < n and s[j] == '{': i = read_brace_group(s, j)
                elif j < n and s[j] == '\\': i = extract_latex_span(s, j)
                else:
                    j_end = j
                    while j_end < n and s[j_end] not in (' ','\n','{','}','$','\\'): j_end += 1
                    i = j_end
            else: break
        return i
    tokens = []; i = 0; n = len(text)
    while i < n:
        if text[i] == '\\' and i+1 < n and text[i+1].isalpha():
            end = extract_latex_span(text, i); tokens.append((i, end)); i = end
        else: i += 1
    if not tokens: return text
    SHORT_MATH_WORD = re.compile(r'^[a-zA-Z]{1,4}$')
    def is_math_gap(s, a, b):
        gap = s[a:b]
        if len(gap) == 0: return True
        if len(gap) > 10: return False
        if re.search(r'[\u0E00-\u0E7F]', gap): return False
        for p in gap.split():
            if re.fullmatch(r'[\^\+\-\*\/\=\(\)\[\]\d\.,!_]+', p): continue
            if SHORT_MATH_WORD.fullmatch(p): continue
            return False
        return re.sub(r'[a-zA-Z0-9\s\^\+\-\*\/\=\(\)\[\]\d\.,!_]','',gap) == ''
    merged = []; gs, ge = tokens[0]
    for k in range(1, len(tokens)):
        ts, te = tokens[k]
        if is_math_gap(text, ge, ts): ge = te
        else: merged.append((gs,ge)); gs, ge = ts, te
    merged.append((gs,ge))
    result = []; prev = 0
    for (mg_s, mg_e) in merged:
        result.append(text[prev:mg_s])
        result.append(f'${text[mg_s:mg_e].strip()}$')
        prev = mg_e
    result.append(text[prev:])
    return ''.join(result)

def post_fix_sequence(text):
    if not text: return text
    def sub_underscore(m):
        if text[:m.start()].count('$') % 2 == 1: return m.group(0)
        if m.start() > 0 and text[m.start()-1].isalpha(): return m.group(0)
        return f'${m.group(1)}_{{{m.group(2)}}}$'
    text = re.sub(r'([a-zA-Z])_([a-zA-Z0-9]+)', sub_underscore, text)
    def sub_digits_long(m):
        if text[:m.start()].count('$') % 2 == 1: return m.group(0)
        if m.start() > 0 and text[m.start()-1].isalpha(): return m.group(0)
        return f'${m.group(1)}_{{{m.group(2)}}}$'
    text = re.sub(r'([a-zA-Z])(\d{2,})', sub_digits_long, text)
    def sub_seq_digit1(m):
        if text[:m.start()].count('$') % 2 == 1: return m.group(0)
        if m.start() > 0 and text[m.start()-1].isalpha(): return m.group(0)
        if m.end() < len(text) and text[m.end()].isalpha(): return m.group(0)
        return f'${m.group(1)}_{{{m.group(2)}}}$'
    text = re.sub(r'([aAbBdDrRsStTuUvV])(\d)', sub_seq_digit1, text)
    text = re.sub(r'∑', lambda m: '$\\sum$' if text[:m.start()].count('$') % 2 == 0 else m.group(0), text)
    return text

def data_to_markdown(data, category=None):
    cat_badge = f' `{category}`' if category and category != CATEGORY_ALL else ''
    rag_note  = f' *(RAG{cat_badge})*' if has_documents(category) else ''
    etype     = data.get('exam_type', 'mc')
    type_badge = {'mc':'📋 ปรนัย','sa':'✏️ อัตนัย','mix':'📋✏️ ผสม'}.get(etype,'')
    lines = [f"## {type_badge} {data.get('title','ข้อสอบ')}{rag_note}",
             f"วิชา **{data.get('subject','')}** · ระดับ {data.get('level','')}", '']
    for i, q in enumerate(data.get('questions',[]), start=1):
        no = q.get('no', i); qtype = q.get('type','mc')
        lines.append(f"**ข้อ {no}.** {'[ปรนัย]' if qtype=='mc' else '[อัตนัย]'} {fix_latex(post_fix_sequence(q.get('question','')))} ")
        if qtype == 'mc':
            for j, ch in enumerate(q.get('choices',[])):
                mark = '✅' if (j+1)==q.get('correct') else f'{j+1}.'
                lines.append(f'&nbsp;&nbsp;&nbsp;{mark} {fix_latex(post_fix_sequence(ch))}')
            lines.append(f"> 💡 **เฉลยข้อ {no} (ตอบข้อ {q.get('correct','')}):** {fix_latex(post_fix_sequence(q.get('answer','')))} ")
        else:
            lines.append(f"> ✏️ **เฉลย:** {fix_latex(post_fix_sequence(q.get('answer','')))} ")
        lines += ['','---','']
    return '\n'.join(lines)

print('✅ LaTeX + Markdown พร้อม (v16)')


# ══════════════════════════════════════════
# Cell 7 — HTML + PDF Builder
# ══════════════════════════════════════════

TH_MONTHS = ['','มกราคม','กุมภาพันธ์','มีนาคม','เมษายน','พฤษภาคม','มิถุนายน',
             'กรกฎาคม','สิงหาคม','กันยายน','ตุลาคม','พฤศจิกายน','ธันวาคม']
TH_DAYS = ['','จันทร์','อังคาร','พุธ','พฤหัสบดี','ศุกร์','เสาร์','อาทิตย์']

def th_date_str():
    d = datetime.date.today()
    return f'วัน{TH_DAYS[d.isoweekday()]}ที่ {d.day} {TH_MONTHS[d.month]} พ.ศ. {d.year+543}'

SHARED_CSS = """* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: 'Kanit', 'Sarabun', sans-serif; font-size: 14pt; color: #111; line-height: 1.85; background: #fff; }
.page { width: 210mm; min-height: 297mm; margin: 0 auto; padding: 18mm 22mm 28mm 22mm; }
.exam-header { display: grid; grid-template-columns: 1fr 64px 1fr; align-items: center; border-bottom: 2.5px solid #111; padding-bottom: 7px; margin-bottom: 18px; gap: 10px; }
.header-left { font-size: 12pt; line-height: 1.6; }
.header-left .subject-code { font-size: 11pt; color: #444; }
.header-left .subject-name { font-size: 13.5pt; font-weight: 700; }
.header-center { text-align: center; }
.header-right { text-align: right; font-size: 12pt; line-height: 1.6; }
.header-right .page-no { font-size: 13pt; font-weight: 700; }
.section-label { font-size: 12pt; font-weight: 700; border-bottom: 1px solid #bbb; padding-bottom: 3px; margin: 16px 0 12px; color: #1a3a5c; }
.q-block { margin-bottom: 18px; break-inside: avoid; page-break-inside: avoid; }
.q-text  { margin-bottom: 5px; }
.q-no    { font-weight: 700; margin-right: 4px; }
.choices { padding-left: 24px; display: grid; grid-template-columns: 1fr 1fr; gap: 1px 20px; }
.choice { display: flex; gap: 6px; align-items: baseline; }
.choice-no { font-weight: 600; min-width: 18px; flex-shrink: 0; }
.sa-block { margin-bottom: 18px; break-inside: avoid; page-break-inside: avoid; }
.sa-blank-space { height: 180px; margin-top: 8px; }
.answer-page { break-before: page; page-break-before: always; }
.ans-section-title { font-size: 14pt; font-weight: 700; border-bottom: 2px solid #111; padding-bottom: 4px; margin-bottom: 16px; }
.ans-key-grid { display: flex; flex-wrap: wrap; gap: 5px 14px; margin-bottom: 28px; padding: 12px 16px; background: #f0f4f8; border: 1px solid #c8d6e5; border-radius: 6px; }
.ans-key-item { font-size: 12pt; min-width: 72px; display: flex; align-items: center; gap: 4px; }
.k-no { font-weight: 600; }
.k-ans { display: inline-flex; align-items: center; justify-content: center; width: 24px; height: 24px; border-radius: 50%; background: #1a3a5c; color: #fff; font-size: 11pt; font-weight: 700; }
.k-ans-sa { font-size: 10pt; color: #666; font-style: italic; }
.ans-mc { margin-bottom: 16px; padding: 12px 16px; background: #eaf4fb; border: 1px solid #aed6f1; border-radius: 6px; break-inside: avoid; }
.ans-sa { margin-bottom: 16px; padding: 12px 16px; background: #eafaf1; border: 1px solid #a9dfbf; border-radius: 6px; break-inside: avoid; }
.ans-block-header { font-weight: 700; font-size: 13pt; margin-bottom: 6px; }
.ans-mc .ans-block-header { color: #1a5276; }
.ans-sa .ans-block-header { color: #1e8449; }
.ans-correct-badge { display: inline-flex; align-items: center; justify-content: center; width: 24px; height: 24px; border-radius: 50%; background: #1a5276; color: #fff; font-size: 11pt; font-weight: 700; margin: 0 2px; }
.ans-body { padding-left: 12px; border-left: 3px solid #2e86c1; font-size: 13pt; line-height: 1.9; }
.ans-sa .ans-body { border-left-color: #27ae60; }
mjx-container { display: inline-block !important; vertical-align: middle; }
@media print { @page { margin: 18mm 22mm; } body { margin: 0; } .page { padding: 0 !important; width: 100%; min-height: auto; } .answer-page { break-before: page; } }"""

def build_exam_header(subject, date_str, page_label, right_line2, subject_code=''):
    code_html = f'<div class="subject-code">{subject_code}</div>' if subject_code else ''
    return f"""
    <div class="exam-header">
      <div class="header-left">{code_html}<div class="subject-name">{subject}</div></div>
      <div class="header-center"></div>
      <div class="header-right"><div class="page-no">{page_label}</div><div>{right_line2}</div></div>
    </div>"""

def build_html(data):
    subject = data.get('subject',''); level = data.get('level','')
    questions = data.get('questions',[]); total_q = len(questions)
    mc_qs = [q for q in questions if q.get('type','mc')=='mc']
    sa_qs = [q for q in questions if q.get('type','mc')!='mc']
    q_html = ''
    if mc_qs:
        q_html += f'<div class="section-label">ตอนที่ 1 — ปรนัย ({len(mc_qs)} ข้อ)</div>'
        for idx, q in enumerate(mc_qs, start=1):
            no = q.get('no',idx)
            choices_html = ''.join(f'<div class="choice"><span class="choice-no">{i+1}.</span> {fix_latex(post_fix_sequence(ch))}</div>'
                                   for i, ch in enumerate(q.get('choices',[])))
            _diag_b64 = generate_diagram_b64(q.get('diagram'))
            _diag_html = diagram_to_html(_diag_b64, width=260) if _diag_b64 else ''
            q_html += (f'<div class="q-block"><div class="q-text">'
                       f'<span class="q-no">{no}.</span> {fix_latex(post_fix_sequence(q.get("question","")))}'
                       f'</div>{_diag_html}<div class="choices">{choices_html}</div></div>')
    if sa_qs:
        q_html += f'<div class="section-label">ตอนที่ {2 if mc_qs else 1} — อัตนัย ({len(sa_qs)} ข้อ)</div>'
        for idx, q in enumerate(sa_qs, start=1):
            no = q.get('no',idx)
            _diag_b64_sa = generate_diagram_b64(q.get('diagram'))
            _diag_html_sa = diagram_to_html(_diag_b64_sa, width=260) if _diag_b64_sa else ''
            q_html += (f'<div class="sa-block"><div class="q-text">'
                       f'<span class="q-no">{no}.</span> {fix_latex(post_fix_sequence(q.get("question","")))}'
                       f'</div>{_diag_html_sa}<div class="sa-blank-space"></div></div>')
    key_items = ''
    for idx, q in enumerate(questions, start=1):
        no = q.get('no',idx)
        if q.get('type','mc')=='mc': key_items += f'<div class="ans-key-item"><span class="k-no">ข้อ {no}</span><span class="k-ans">{q.get("correct","-")}</span></div>'
        else: key_items += f'<div class="ans-key-item"><span class="k-no">ข้อ {no}</span><span class="k-ans-sa">(อัตนัย)</span></div>'
    ans_html = ''
    for idx, q in enumerate(questions, start=1):
        no = q.get('no',idx); qtype = q.get('type','mc')
        expl = fix_latex(q.get('answer',''))
        if qtype == 'mc':
            ans_html += f'<div class="ans-mc"><div class="ans-block-header">ข้อ {no} &nbsp;—&nbsp; คำตอบ ข้อ <span class="ans-correct-badge">{q.get("correct","")}</span></div><div class="ans-body">{expl}</div></div>'
        else:
            ans_html += f'<div class="ans-sa"><div class="ans-block-header">ข้อ {no} &nbsp;—&nbsp; เฉลยอัตนัย</div><div class="ans-body">{expl}</div></div>'
    return f"""<!DOCTYPE html>
<html lang="th"><head><meta charset="UTF-8">
<link href="https://fonts.googleapis.com/css2?family=Sarabun:wght@400;600;700&family=Kanit:wght@400;500;600;700&display=swap" rel="stylesheet">
<script>window.MathJax={{tex:{{inlineMath:[["$","$"]],displayMath:[["$$","$$"]],processEscapes:true}},svg:{{fontCache:"global"}}}};</script>
<script id="MathJax-script" src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
<style>{SHARED_CSS}</style></head><body>
<div class="page">
  {build_exam_header(subject,'','หน้าที่ 1',f'ระดับ {level} | {total_q} ข้อ')}
  {q_html}
</div>
<div class="page answer-page">
  {build_exam_header(f'เฉลย — {subject}','','เฉลยเฉพาะ',f'จำนวน {total_q} ข้อ')}
  <div class="ans-section-title">📋 ตารางคำตอบ</div>
  <div class="ans-key-grid">{key_items}</div>
  <div class="ans-section-title">📖 คำอธิบายเฉลย</div>
  {ans_html}
</div>
<script>function w(){{if(window.MathJax&&MathJax.startup&&MathJax.startup.promise){{MathJax.startup.promise.then(()=>MathJax.typesetPromise([document.body])).then(()=>{{window._mjDone=true;}});}}else{{setTimeout(w,200);}}}} w();</script>
</body></html>"""

async def html_to_pdf_async(html_content, output_path):
    from playwright.async_api import async_playwright
    html_path = output_path.replace('.pdf','_preview.html')
    with open(html_path,'w',encoding='utf-8') as f: f.write(html_content)
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={'width':1000,'height':1200})
        await page.goto(f'file://{os.path.abspath(html_path)}', wait_until='networkidle', timeout=60000)
        try: await page.wait_for_function('window._mjDone === true', timeout=45000); print('[OK] MathJax done')
        except Exception: print('[WARN] MathJax timeout')
        await asyncio.sleep(2.0)
        await page.pdf(path=output_path, format='A4', print_background=True,
                       margin={'top':'18mm','bottom':'18mm','left':'22mm','right':'22mm'})
        await browser.close()

def make_pdf(data, topic: str = '', level: str = ''):
    """v18: save PDF ไปที่ output_pdf/ ด้วยชื่อภาษาอังกฤษ"""
    subj  = data.get('subject', 'exam')
    lvl   = level or data.get('level', '')
    out   = make_output_pdf_path('exam', subj, lvl, topic)
    asyncio.run(html_to_pdf_async(build_html(data), out))
    return out

print('✅ HTML/PDF builder พร้อม (v16)')


# ══════════════════════════════════════════
# Cell 8 — Gradio Handlers
# ══════════════════════════════════════════


# ── PURPOSE constants ──────────────────────────────────────────
PURPOSE_EXAM  = 'exam'
PURPOSE_SHEET = 'sheet'
PURPOSE_BOTH  = 'both'
PURPOSE_LABELS = {
    PURPOSE_EXAM:  'ข้อสอบ',
    PURPOSE_SHEET: 'ชีทสอน',
    PURPOSE_BOTH:  'ทั้งสองอย่าง',
}

def on_upload(files, category, subject_input, purpose, current_status):
    if not files: return current_status, get_doc_markdown(), gr.update(value=None)
    msgs = []; subject = (subject_input or '').strip()
    for f in files:
        try:
            doc_id, n = ingest_pdf(f.name, category, subject, purpose)
            msgs.append(f'OK {doc_id} [{category}] วิชา:{subject} ใช้สำหรับ:{PURPOSE_LABELS.get(purpose,purpose)} — {n} chunks')
        except Exception as e:
            msgs.append(f'ERR {os.path.basename(f.name)}: {e}')
    return '\n'.join(msgs), get_doc_markdown(), gr.update(value=None)

def get_doc_choices():
    if _collection.count()==0: return []
    metas = _collection.get(limit=_collection.count())['metadatas']
    seen = {}
    for m in metas:
        did = m['doc_id']
        if did not in seen:
            lbl = did
            if m.get('subject'):  lbl += f'  [{m["subject"]}]'
            if m.get('category'): lbl += f'  ({m["category"]})'
            p = m.get('purpose', PURPOSE_BOTH)
            lbl += f'  📌{PURPOSE_LABELS.get(p, p)}'
            seen[did] = lbl
    return [(lbl, did) for did, lbl in sorted(seen.items())]

def on_delete_selected(sel):
    if not sel: return 'ยังไม่ได้เลือก', get_doc_markdown(), gr.update(choices=get_doc_choices(),value=[])
    msgs = []
    for did in sel:
        if did in get_doc_list(): delete_document(did); msgs.append(f'ลบ {did}')
        else: msgs.append(f'ไม่พบ {did}')
    return '\n'.join(msgs), get_doc_markdown(), gr.update(choices=get_doc_choices(),value=[])

def refresh_delete_list(): return gr.update(choices=get_doc_choices(),value=[])

def get_rag_status(category=None, subject=None, purpose=None):
    sl = f' วิชา:{subject}' if subject and subject.strip() else ''
    cl = f' ({category})' if category and category != CATEGORY_ALL else ''
    pl = f' [{PURPOSE_LABELS.get(purpose,purpose)}]' if purpose and purpose != PURPOSE_BOTH else ''
    s  = subject.strip() if subject and subject.strip() else None
    if has_documents(category, s):
        return f'RAG เปิด{cl}{sl}{pl} — {len(get_doc_list(category,s))} ไฟล์'
    if has_documents(category):
        return f'RAG เปิด{cl} — ไม่มีเอกสารวิชา "{subject}"' if s else f'RAG เปิด{cl}'
    return f'RAG ปิด{cl}'

def on_rag_change(cat, subj): return get_rag_status(cat, subj)

def on_generate(subject, topic, num_q, level, category, exam_type, history):
    history = list(history or [])
    if not subject.strip():
        history += [{'role':'user','content':'สร้างข้อสอบ'},{'role':'assistant','content':'ระบุวิชาก่อน'}]
        yield history, None, get_rag_status(category); return
    tlbl = f' เรื่อง {topic}' if topic.strip() else ''
    umsg = f'สร้างข้อสอบวิชา **{subject}**{tlbl} `{exam_type}` ระดับ{level} {int(num_q)} ข้อ'
    history += [{'role':'user','content':umsg},{'role':'assistant','content':'กำลังสร้างข้อสอบ...'}]
    yield history, None, get_rag_status(category, subject)
    try:
        ed = generate_exam(subject, int(num_q), level, topic, category, exam_type)
        history[-1] = {'role':'assistant','content':data_to_markdown(ed, category)}
        yield history, None, get_rag_status(category, subject)
        history.append({'role':'assistant','content':'กำลังสร้าง PDF...'})
        yield history, None, get_rag_status(category, subject)
        ep = make_pdf(ed, topic=topic, level=level)
        history[-1] = {'role':'assistant','content':'PDF พร้อมแล้ว! กด Download'}
        yield history, ep, get_rag_status(category, subject)
    except Exception as e:
        history[-1] = {'role':'assistant','content':f'Error: {e}'}
        yield history, None, get_rag_status(category, subject)

def on_generate_sheet(subject, topic, level, category, history):
    history = list(history or [])
    if not subject.strip():
        history += [{'role':'user','content':'สร้างชีทสอน'},{'role':'assistant','content':'ระบุวิชาก่อน'}]
        yield history, None, get_rag_status(category); return
    tlbl = f' เรื่อง {topic}' if topic.strip() else ''
    umsg = f'สร้างชีทสอนวิชา **{subject}**{tlbl} ระดับ{level}'
    history += [{'role':'user','content':umsg},{'role':'assistant','content':'กำลังสร้างชีทสอน...'}]
    yield history, None, get_rag_status(category, subject)
    try:
        sd = generate_study_sheet(subject, level, topic, category)
        history[-1] = {'role':'assistant','content':sheet_to_markdown(sd)}
        yield history, None, get_rag_status(category, subject)
        history.append({'role':'assistant','content':'กำลังสร้าง PDF...'})
        yield history, None, get_rag_status(category, subject)
        sp = make_sheet_pdf(sd, topic=topic, level=level)
        history[-1] = {'role':'assistant','content':'ชีทสอน PDF พร้อม!'}
        yield history, sp, get_rag_status(category, subject)
    except Exception as e:
        history[-1] = {'role':'assistant','content':f'Error: {e}'}
        yield history, None, get_rag_status(category, subject)

print('Handlers ready v16')


# ══════════════════════════════════════════
# Cell 9 — Gradio UI
# ══════════════════════════════════════════

CSS = '''
#app-title{text-align:center;padding:20px 0 8px;}
#app-title h1{font-size:2rem;font-weight:900;color:#4f46e5;}
#app-title p{color:#6b7280;margin-top:4px;}
#gen-exam-btn{background:linear-gradient(135deg,#4f46e5,#7c3aed)!important;color:white!important;font-weight:700!important;}
#gen-sheet-btn{background:linear-gradient(135deg,#0891b2,#0e7490)!important;color:white!important;font-weight:700!important;}
#delete-btn{font-weight:700!important;}
'''

CATEGORY_CHOICES = [CATEGORY_ALL] + CATEGORIES
PURPOSE_CHOICES  = [
    ('📋 ข้อสอบ',         PURPOSE_EXAM),
    ('📖 ชีทสอน',         PURPOSE_SHEET),
    ('📋📖 ทั้งสองอย่าง', PURPOSE_BOTH),
]

with gr.Blocks(title='AI Exam + Study Sheet v16', css=CSS) as demo:

    gr.HTML('<div id="app-title"><h1>AI Exam + Study Sheet Generator v18</h1>'
            '<p>ข้อสอบ + ชีทสอน TCAS/TPAT/TGAT | Subject-level RAG | Raw Data Folder</p></div>')

    with gr.Tabs():

        with gr.Tab('📋 สร้างข้อสอบ'):
            with gr.Row():
                with gr.Column(scale=1, min_width=290):
                    gr.Markdown('### ตั้งค่า')
                    cat_exam  = gr.Radio(label='หมวดหมู่', choices=CATEGORY_CHOICES, value=CATEGORY_ALL)
                    etype     = gr.Radio(label='รูปแบบ', choices=EXAM_TYPES, value='ปรนัย (5 ตัวเลือก)')
                    rag_exam  = gr.Markdown(get_rag_status())
                    gr.Markdown('---')
                    subj_exam = gr.Textbox(label='วิชา', placeholder='เช่น คณิตศาสตร์...')
                    with gr.Row():
                        for s in SUBJECT_PRESETS[:4]: gr.Button(s,size='sm').click(lambda x=s:x, outputs=subj_exam)
                    with gr.Row():
                        for s in SUBJECT_PRESETS[4:]: gr.Button(s,size='sm').click(lambda x=s:x, outputs=subj_exam)
                    topic_exam = gr.Textbox(label='หัวข้อ (optional)')
                    num_q      = gr.Slider(label='จำนวนข้อ', minimum=1, maximum=20, value=5, step=1)
                    level_exam = gr.Radio(label='ระดับ', choices=LEVELS, value='ม.ปลาย')
                    with gr.Row():
                        exam_btn = gr.Button('สร้างข้อสอบ', variant='primary', elem_id='gen-exam-btn', size='lg')
                        gr.Button('ล้าง').click(lambda:([], None), outputs=[])
                with gr.Column(scale=2):
                    chat_exam    = gr.Chatbot(label='ผลลัพธ์', height=500,
                        latex_delimiters=[{'left':'$$','right':'$$','display':True},{'left':'$','right':'$','display':False}])
                    exam_pdf_out = gr.File(label='PDF ข้อสอบ', interactive=False)
            cat_exam.change(on_rag_change, inputs=[cat_exam,subj_exam], outputs=[rag_exam])
            subj_exam.change(on_rag_change, inputs=[cat_exam,subj_exam], outputs=[rag_exam])
            exam_btn.click(on_generate,
                inputs=[subj_exam,topic_exam,num_q,level_exam,cat_exam,etype,chat_exam],
                outputs=[chat_exam,exam_pdf_out,rag_exam])

        with gr.Tab('📖 สร้างชีทสอน'):
            with gr.Row():
                with gr.Column(scale=1, min_width=290):
                    gr.Markdown('### ตั้งค่าชีทสอน')
                    cat_sheet  = gr.Radio(label='หมวดหมู่', choices=CATEGORY_CHOICES, value=CATEGORY_ALL)
                    rag_sheet  = gr.Markdown(get_rag_status())
                    gr.Markdown('---')
                    subj_sheet = gr.Textbox(label='วิชา', placeholder='เช่น คณิตศาสตร์...')
                    with gr.Row():
                        for s in SUBJECT_PRESETS[:4]: gr.Button(s,size='sm').click(lambda x=s:x, outputs=subj_sheet)
                    with gr.Row():
                        for s in SUBJECT_PRESETS[4:]: gr.Button(s,size='sm').click(lambda x=s:x, outputs=subj_sheet)
                    topic_sheet = gr.Textbox(label='หัวข้อ (optional)')
                    level_sheet = gr.Radio(label='ระดับ', choices=LEVELS, value='ม.ปลาย')
                    with gr.Row():
                        sheet_btn = gr.Button('สร้างชีทสอน', variant='primary', elem_id='gen-sheet-btn', size='lg')
                        gr.Button('ล้าง').click(lambda:([], None), outputs=[])
                with gr.Column(scale=2):
                    chat_sheet    = gr.Chatbot(label='ชีทสอน', height=500,
                        latex_delimiters=[{'left':'$$','right':'$$','display':True},{'left':'$','right':'$','display':False}])
                    sheet_pdf_out = gr.File(label='PDF ชีทสอน', interactive=False)
            cat_sheet.change(on_rag_change, inputs=[cat_sheet,subj_sheet], outputs=[rag_sheet])
            subj_sheet.change(on_rag_change, inputs=[cat_sheet,subj_sheet], outputs=[rag_sheet])
            sheet_btn.click(on_generate_sheet,
                inputs=[subj_sheet,topic_sheet,level_sheet,cat_sheet,chat_sheet],
                outputs=[chat_sheet,sheet_pdf_out,rag_sheet])

        with gr.Tab('📁 จัดการ Raw Data'):
            with gr.Row():
                with gr.Column(scale=1):

                    # ── Raw Data Folder ──────────────────────────
                    gr.Markdown('### 📁 Raw Data Folder')
                    raw_summary = gr.Markdown(scan_raw_data_summary())
                    refresh_raw_btn = gr.Button('🔄 Refresh Raw Data', size='sm')
                    gr.Markdown('---')

                    # ── ตั้งค่าการ Ingest ────────────────────────
                    gr.Markdown('### ⚙️ ตั้งค่าการ Ingest')
                    raw_subject_folder = gr.Dropdown(
                        label='📂 เลือก Folder วิชา (Raw Data/)',
                        choices=get_raw_data_subjects(),
                        interactive=True,
                        info='Sub-folder ใน Raw Data/'
                    )
                    raw_subject_label = gr.Textbox(
                        label='📚 ชื่อวิชา (label ใน RAG)',
                        placeholder='เช่น คณิตศาสตร์ (ถ้าเว้นว่างใช้ชื่อ folder)'
                    )
                    raw_category = gr.Radio(label='🗂️ หมวดหมู่', choices=CATEGORIES, value='TCAS')
                    raw_purpose  = gr.Radio(
                        label='📌 จุดประสงค์',
                        choices=PURPOSE_CHOICES,
                        value=PURPOSE_BOTH,
                    )
                    raw_ingest_btn = gr.Button('📥 Ingest จาก Raw Data', variant='primary')
                    raw_status = gr.Textbox(label='สถานะ Ingest', lines=6, interactive=False)

                    gr.Markdown('---')

                    # ── ลบเอกสาร ────────────────────────────────
                    gr.Markdown('### 🗑️ ลบเอกสาร')
                    purpose_filter = gr.Radio(
                        label='กรองตามจุดประสงค์',
                        choices=[('ทั้งหมด','all'),('📋 ข้อสอบ',PURPOSE_EXAM),('📖 ชีทสอน',PURPOSE_SHEET),('📋📖 ทั้งสองอย่าง',PURPOSE_BOTH)],
                        value='all',
                    )
                    delete_checkboxes = gr.CheckboxGroup(
                        label='เลือกเอกสารที่ต้องการลบ',
                        choices=get_doc_choices(), value=[], interactive=True
                    )
                    with gr.Row():
                        delete_btn      = gr.Button('🗑️ ลบที่เลือก', variant='stop', elem_id='delete-btn')
                        refresh_del_btn = gr.Button('🔄 รีเฟรชรายการ', size='sm')
                    delete_status = gr.Textbox(label='สถานะ Delete', lines=3, interactive=False)

                with gr.Column(scale=1):
                    gr.Markdown('### 📋 เอกสารใน ChromaDB')
                    with gr.Tabs():
                        with gr.Tab('📋 ข้อสอบ'):
                            doc_list_exam = gr.Markdown(_get_doc_markdown_by_purpose(PURPOSE_EXAM))
                        with gr.Tab('📖 ชีทสอน'):
                            doc_list_sheet = gr.Markdown(_get_doc_markdown_by_purpose(PURPOSE_SHEET))
                        with gr.Tab('📋📖 ทั้งสองอย่าง'):
                            doc_list_both = gr.Markdown(_get_doc_markdown_by_purpose(PURPOSE_BOTH))
                        with gr.Tab('🗂️ ทั้งหมด'):
                            doc_list_all = gr.Markdown(get_doc_markdown())
                    refresh_list_btn = gr.Button('🔄 Refresh ทั้งหมด', size='sm')

            # ── inner functions ──────────────────────────────────
            def _refresh_all_doc_lists():
                return (
                    _get_doc_markdown_by_purpose(PURPOSE_EXAM),
                    _get_doc_markdown_by_purpose(PURPOSE_SHEET),
                    _get_doc_markdown_by_purpose(PURPOSE_BOTH),
                    get_doc_markdown(),
                )

            def _on_purpose_filter_change(filt):
                return gr.update(choices=_get_doc_choices_filtered(filt), value=[])

            def on_refresh_raw():
                subjects = get_raw_data_subjects()
                return (
                    scan_raw_data_summary(),
                    gr.update(choices=subjects, value=None),
                )

            def on_raw_ingest(folder, label, category, purpose):
                if not folder:
                    return '⚠️ กรุณาเลือก folder วิชาก่อน', get_doc_markdown()
                ok, msgs = ingest_raw_data_folder(folder, category, label, purpose)
                summary  = f'✅ Ingest สำเร็จ {ok} ไฟล์\n' + '\n'.join(msgs)
                return summary, get_doc_markdown()

            # Ingest
            raw_ingest_btn.click(
                on_raw_ingest,
                inputs=[raw_subject_folder, raw_subject_label, raw_category, raw_purpose],
                outputs=[raw_status, doc_list_all]
            ).then(_refresh_all_doc_lists, outputs=[doc_list_exam, doc_list_sheet, doc_list_both, doc_list_all]
            ).then(refresh_delete_list, outputs=[delete_checkboxes])

            # Refresh Raw Data folder list
            refresh_raw_btn.click(on_refresh_raw, outputs=[raw_summary, raw_subject_folder])

            # Delete
            delete_btn.click(on_delete_selected, inputs=[delete_checkboxes],
                outputs=[delete_status, doc_list_all, delete_checkboxes]
            ).then(_refresh_all_doc_lists, outputs=[doc_list_exam, doc_list_sheet, doc_list_both, doc_list_all])

            refresh_del_btn.click(refresh_delete_list, outputs=[delete_checkboxes])
            purpose_filter.change(_on_purpose_filter_change, inputs=[purpose_filter], outputs=[delete_checkboxes])
            refresh_list_btn.click(_refresh_all_doc_lists,
                outputs=[doc_list_exam, doc_list_sheet, doc_list_both, doc_list_all])


demo.launch(inbrowser=True)
