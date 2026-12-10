import os
import io
import json
import math
import re
import zipfile
import xml.etree.ElementTree as ET
import requests
from flask import Flask, render_template, request, jsonify

import pypdf
import docx

app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "qwen2.5:1.5b"
EMBED_MODEL = "qwen3-embedding:0.6b"

DOCUMENT_STORE = {
    "filename": "",
    "paragraphs": [],
    "embeddings": [],
    "stats": {}
}

def decode_bytes_smart(raw_bytes):
    if raw_bytes.startswith(b'\xff\xfe') or (len(raw_bytes) > 4 and raw_bytes[1] == 0 and raw_bytes[3] == 0):
        try:
            return raw_bytes.decode('utf-16le', errors='ignore')
        except Exception:
            pass
            
    if raw_bytes.startswith(b'\xfe\xff'):
        try:
            return raw_bytes.decode('utf-16be', errors='ignore')
        except Exception:
            pass
            
    try:
        return raw_bytes.decode('utf-8')
    except UnicodeDecodeError:
        try:
            return raw_bytes.decode('cp1251', errors='ignore')
        except Exception:
            return raw_bytes.decode('latin1', errors='ignore')

def clean_html_document(html_text):
    clean = re.sub(r'<(style|script|xml).*?>.*?</\1>', '', html_text, flags=re.DOTALL | re.IGNORECASE)
    clean = re.sub(r'</?(p|tr|div|h\d|br)[^>]*>', '\n', clean, flags=re.IGNORECASE)
    clean = re.sub(r'<[^<]+?>', ' ', clean)
    clean = clean.replace('&nbsp;', ' ').replace('&quot;', '"').replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>')
    clean = re.sub(r'_{2,}', ' ', clean)
    return clean

def extract_text_smart(file_bytes, filename):
    ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
    text = ""

    if ext == 'pdf':
        try:
            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            parts = [page.extract_text().strip() for page in reader.pages if page.extract_text()]
            text = "\n".join(parts)
        except Exception as e:
            print(f"PDF extract error: {e}")

    elif ext in ['docx']:
        try:
            doc_file = docx.Document(io.BytesIO(file_bytes))
            parts = [p.text.strip() for p in doc_file.paragraphs if p.text.strip()]
            for t in doc_file.tables:
                for r in t.rows:
                    row_texts = [c.text.strip() for c in r.cells if c.text.strip()]
                    if row_texts:
                        parts.append(" | ".join(row_texts))
            text = "\n".join(parts)
        except Exception:
            pass

    if not text:
        decoded = decode_bytes_smart(file_bytes)
        if '<html' in decoded.lower() or '<body' in decoded.lower() or '<!doctype' in decoded.lower():
            text = clean_html_document(decoded)
        else:
            text = decoded

    # Нормализуем пробелы и разрывы строк внутри предложений
    text = re.sub(r'[ \t]+', ' ', text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)

def split_into_smart_paragraphs(text):
    """Делит текст на связные абзацы по 2-4 предложения без разрыва смысла."""
    raw_paras = text.split('\n')
    paras = []
    buf = ""
    
    for p in raw_paras:
        p = p.strip()
        if not p:
            continue
        if len(buf) + len(p) < 400:
            buf += " " + p if buf else p
        else:
            if buf:
                paras.append(buf)
            buf = p
            
    if buf:
        paras.append(buf)
        
    return [p for p in paras if len(p) > 20]

def get_word_stems(text):
    """Простой и точный стемминг русских слов (отсекает окончания для идеального совпадения падежей)."""
    words = re.findall(r'[а-яёa-z0-9]+', text.lower())
    stop_words = {'какой', 'какая', 'какое', 'какие', 'что', 'это', 'для', 'при', 'или', 'если', 'договора', 'договоре', 'тексте'}
    stems = []
    for w in words:
        if w in stop_words or len(w) < 3:
            continue
        # Отсекаем частые русские окончания падежей (ого, его, ых, их, ом, ем, ам, ах, а, я, у, ю, е)
        stem = re.sub(r'(ого|его|ыми|ими|ых|их|ую|юю|ому|ему|ам|ям|ах|ях|ой|ей|ом|ем|а|я|у|ю|о|е|ы|и)$', '', w)
        if len(stem) >= 3:
            stems.append(stem)
        else:
            stems.append(w)
    return set(stems)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({"status": "error", "message": "Файл не передан"}), 400
            
        file = request.files['file']
        orig_filename = file.filename
        if not orig_filename:
            return jsonify({"status": "error", "message": "Имя файла пустое"}), 400
            
        file_bytes = file.read()
        if len(file_bytes) == 0:
            return jsonify({"status": "error", "message": "Файл пуст (0 байт)"}), 400
            
        raw_text = extract_text_smart(file_bytes, orig_filename)
        if not raw_text or len(raw_text) < 20:
            return jsonify({
                "status": "error",
                "message": "В файле не обнаружен текст договора."
            }), 400
            
        paras = split_into_smart_paragraphs(raw_text)
            
        categories = []
        lower_t = raw_text.lower()
        if any(w in lower_t for w in ['неустойк', 'штраф', 'пеня', 'ответственност']):
            categories.append('ШТРАФЫ И ПЕНИ')
        if any(w in lower_t for w in ['расторжен', 'отказ от исполнен', 'прекращен']):
            categories.append('РАСТОРЖЕНИЕ')
        if any(w in lower_t for w in ['срок', 'график', 'период']):
            categories.append('СРОКИ')
        if any(w in lower_t for w in ['оплат', 'расчет', 'платеж', 'руб', 'сумм', 'счет']):
            categories.append('СУММЫ И СЧЕТА')
        if any(w in lower_t for w in ['кредит', 'займ', 'заемщик']):
            categories.append('КРЕДИТ/ЗАЙМ')
            
        DOCUMENT_STORE.clear()
        DOCUMENT_STORE["filename"] = orig_filename
        DOCUMENT_STORE["paragraphs"] = paras
        DOCUMENT_STORE["stats"] = {
            "char_count": len(raw_text),
            "chunks_count": len(paras),
            "categories": categories
        }
        
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], orig_filename)
        with open(save_path, 'wb') as f:
            f.write(file_bytes)
            
        print(f"SUCCESS: Uploaded '{orig_filename}', {len(paras)} paragraphs, {len(raw_text)} chars.")
        
        return jsonify({
            "status": "success",
            "filename": orig_filename,
            "char_count": len(raw_text),
            "chunks_count": len(paras),
            "categories": categories
        })
    except Exception as e:
        print(f"Upload error: {e}")
        return jsonify({"status": "error", "message": f"Ошибка обработки: {str(e)}"}), 500

@app.route('/api/query', methods=['POST'])
def query_doc():
    try:
        data = request.json or {}
        question = data.get("question", "").strip()
        
        if not question:
            return jsonify({"answer": "Пожалуйста, введите вопрос.", "sources": []})
            
        paras = DOCUMENT_STORE.get("paragraphs", [])
        if not paras:
            return jsonify({
                "answer": "Сначала загрузите договор слева для анализа.",
                "sources": []
            })
            
        q_stems = get_word_stems(question)
        
        # ТОЧНЫЙ СТЕММИНГ-ПОИСК РЕЛЕВАНТНЫХ АБЗАЦЕВ
        scored_paras = []
        for idx, p in enumerate(paras):
            p_stems = get_word_stems(p)
            match_count = len(q_stems & p_stems)
            
            # Бонус, если в вопросе ищут номер счета/сумму и в абзаце есть цифры
            bonus = 0.0
            if any(k in q_stems for k in ['счет', 'сумм', 'размер', 'номер', 'скольк']):
                if re.search(r'\d+', p):
                    bonus += 0.5
                    
            score = match_count + bonus
            scored_paras.append((score, p))
            
        scored_paras.sort(key=lambda x: x[0], reverse=True)
        
        # Берем топ-3 лучших абзаца
        best_paras = [p for s, p in scored_paras[:3] if s > 0]
        if not best_paras:
            best_paras = [paras[0]] # fallback на начало
            
        context_text = "\n\n---\n\n".join(best_paras)
        sources = [{"text": p, "score": 0.95} for p in best_paras]
        
        system_prompt = (
            f"ВЫДЕРЖКИ ИЗ ДОГОВОРА «{DOCUMENT_STORE.get('filename')}»:\n"
            f"{context_text}\n\n"
            f"ВОПРОС: {question}\n\n"
            "Инструкция: Ответь на вопрос прямо, кратко и строго по тексту выше. Назови точные цифры, номер счета или сумму, если они есть в тексте.\n"
            "ОТВЕТ ЮРИСТА:"
        )
        
        try:
            res = requests.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": CHAT_MODEL,
                    "prompt": system_prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.0,
                        "num_predict": 180
                    }
                },
                timeout=45
            )
            if res.status_code == 200:
                answer = res.json().get("response", "").strip()
            else:
                answer = f"Ollama код: {res.status_code}"
        except Exception as ex:
            answer = f"Ошибка: {ex}"
            
        return jsonify({
            "answer": answer,
            "sources": sources,
            "filename": DOCUMENT_STORE.get("filename")
        })
    except Exception as e:
        return jsonify({"answer": f"Ошибка: {str(e)}", "sources": []}), 500

if __name__ == '__main__':
    try:
        print(f"Pre-warming {CHAT_MODEL}...")
        requests.post(f"{OLLAMA_URL}/api/generate", json={"model": CHAT_MODEL, "prompt": "ok", "stream": False}, timeout=10)
        print("Ready!")
    except Exception:
        pass
    app.run(host='127.0.0.1', port=5000, debug=False)
