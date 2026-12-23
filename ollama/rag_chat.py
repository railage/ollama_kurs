# 202 - обрезка окончаний (stem_root) | 221 - поисковый класс (LegalHybridRetriever) | 249 - очистка и нарезка слов (tokenize) | 
# 268 - подсчет баллов и отбор Top-3 (retrieve, 331 - сортировка) | 401 - запрос к LLM и вывод ответа с цитатой (answer_contract)

# НАЗНАЧЕНИЕ: Главный бэкенд-сервер веб-приложения RAG (Flask).

# Обеспечивает:

# 1. Полнотекстовый и векторный RAG по лекциям и документам (PostgreSQL pgvector / Ollama).

# 2. Аудио-диалог с локальным распознаванием речи (Vosk/Whisper) и синтезом (F5-TTS/pyttsx3).

# 3. Компьютерное зрение и детекцию объектов на фотографиях (YOLOv8).

# 4. Промышленный юридический RAG-анализ договоров (.docx, .doc, .pdf) с гибридным

#    поиском BM25 + морфологический стемминг корней + юридический тезаурус.
import os
import io
import re
import math
import uuid
import json
import logging
from collections import Counter
from flask import Flask, render_template, request, jsonify, send_from_directory, session
from werkzeug.security import generate_password_hash, check_password_hash
import requests
try:
    import docx
except ImportError:
    docx = None
try:
    import pypdf
except ImportError:
    pypdf = None
try:
    import psycopg2
except ImportError:
    psycopg2 = None

# Конфигурация приложения и путей
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
CHATS_FILE = os.path.join(BASE_DIR, "chats.json")
VOICE_SAMPLE_FILE = os.path.join(BASE_DIR, "audio", "my_voice.wav") if os.path.exists(os.path.join(BASE_DIR, "audio", "my_voice.wav")) else os.path.join(BASE_DIR, "my_voice.wav")
VOICE_TEXT_FILE = os.path.join(BASE_DIR, "audio", "my_voice_text.txt") if os.path.exists(os.path.join(BASE_DIR, "audio", "my_voice_text.txt")) else os.path.join(BASE_DIR, "my_voice_text.txt")
OLLAMA_URL = "http://localhost:11434"
DEFAULT_CHAT_MODEL = "qwen2.5:1.5b"
DEFAULT_EMBED_MODEL = "qwen3-embedding:0.6b"
F5_TTS_API_URL = ""
GPU_AVATAR_URL = os.environ.get("GPU_AVATAR_URL", "http://127.0.0.1:8000")
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024  # 64 MB
SECRET_FILE = os.path.join(BASE_DIR, ".webui_secret_key")
if os.path.exists(SECRET_FILE):
    with open(SECRET_FILE, "r", encoding="utf-8", errors="ignore") as _sf:
        app.secret_key = _sf.read().strip() or "ragchat-secret-key-2026"
else:
    app.secret_key = "ragchat-secret-key-2026"
USERS_FILE = os.path.join(BASE_DIR, "users.json")

def load_users():
    users = {}
    if os.path.exists(USERS_FILE):
        try:
            with open(USERS_FILE, "r", encoding="utf-8") as f:
                users = json.load(f)
        except Exception:
            users = {}
    if "rail" not in users:
        users["rail"] = generate_password_hash("1234")
        save_users(users)
    return users

def save_users(users):
    try:
        with open(USERS_FILE, "w", encoding="utf-8") as f:
            json.dump(users, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Error saving users: {e}")

def get_current_user():
    if "user" in session:
        return session["user"]
    host_only = (request.host or "").split(":")[0].lower()
    if not session.get("logged_out") and host_only in ("127.0.0.1", "localhost"):
        session["user"] = "rail"
        return "rail"
    return None

def get_owner():
    return get_current_user() or "guest"
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Хранилище сессий чатов и глобального состояния
CURRENT_CONTRACT = {
    "filename": "",
    "paragraphs": [],
    "categories": []
}

# Функция: загрузка истории чатов из постоянного JSON-файла

def load_chats():
    if os.path.exists(CHATS_FILE):
        try:
            with open(CHATS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logging.error(f"Ошибка чтения chats.json: {e}")
    return {}

# Функция: сохранение обновленной истории чатов в файл

def save_chats():
    try:
        with open(CHATS_FILE, "w", encoding="utf-8") as f:
            json.dump(CHATS, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logging.error(f"Ошибка записи chats.json: {e}")
CHATS = load_chats()

# Модуль YOLO: ленивая инициализация компьютерного зрения
yolo_model = None

# Функция: получение экземпляра нейросети YOLOv8 для детекции объектов на фото

def get_yolo():
    global yolo_model
    if yolo_model is None:
        try:
            from ultralytics import YOLO
            s_model = os.path.join(BASE_DIR, "yolov8s.pt")
            n_model = os.path.join(BASE_DIR, "yolov8n.pt")
            chosen = s_model if os.path.exists(s_model) else n_model
            yolo_model = YOLO(chosen)
        except Exception as e:
            logging.error(f"Ошибка загрузки YOLO: {e}")
            yolo_model = None
    return yolo_model
COCO_RU = {
    "person": "человек", "bicycle": "велосипед", "car": "автомобиль",
    "motorcycle": "мотоцикл", "airplane": "самолет", "bus": "автобус",
    "train": "поезд", "truck": "грузовик", "boat": "лодка",
    "traffic light": "светофор", "fire hydrant": "пожарный гидрант",
    "stop sign": "знак стоп", "bottle": "бутылка", "cup": "чашка",
    "fork": "вилка", "knife": "нож", "spoon": "ложка", "bowl": "миска",
    "chair": "стул", "couch": "диван", "potted plant": "растение",
    "bed": "кровать", "dining table": "стол", "tv": "телевизор",
    "laptop": "ноутбук", "mouse": "мышь", "remote": "пульт",
    "keyboard": "клавиатура", "cell phone": "телефон", "book": "книга"
}

# Модуль базового RAG (лекции и общая база знаний)
DB_CONFIG = {
    "dbname": "ragdb",
    "user": "postgres",
    "password": "password",
    "host": "localhost",
    "port": "5433"
}

# Функция: очистка и нормализация текста поискового запроса

def normalize_query(q):
    q = q.lower().strip()
    q = re.sub(r'[^\w\s]', ' ', q)
    return " ".join(q.split())

# Функция: получение векторного эмбеддинга строки через модель Ollama

def get_embedding(text):
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": DEFAULT_EMBED_MODEL, "prompt": text},
            timeout=10
        )
        if r.status_code == 200:
            return r.json().get("embedding", [])
    except Exception as e:
        logging.error(f"Ошибка генерации эмбеддинга: {e}")
    return [0.0] * 768

# Функция: поиск ответа в PostgreSQL pgvector по базе знаний лекций

def answer_rag(question, model):
    if not psycopg2:
        return "Модуль psycopg2 не установлен, подключение к БД невозможно."
    try:
        normalized_q = normalize_query(question)
        emb = get_embedding(normalized_q)
        emb_str = "[" + ",".join(map(str, emb)) + "]"
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()
        cur.execute(
            """
            SELECT title, content, chunk_number, embedding <=> %s::vector AS distance
            FROM documents
            ORDER BY embedding <=> %s::vector
            LIMIT 5
            """,
            (emb_str, emb_str)
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()
        if not rows:
            return "В предоставленном контексте ответа нет."
        if rows[0][3] > 0.62:
            return "В предоставленном контексте ответа нет."
        context = "\n\n---\n\n".join([f"[{r[0]} | чанк {r[2]}]:\n{r[1]}" for r in rows[:3]])
        prompt = (
            f"Контекст из базы знаний:\n{context}\n\n"
            f"Вопрос студента: {question}\n\n"
            "Инструкция: Ответь строго по контексту выше. Не придумывай факты."
        )
        r = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model or DEFAULT_CHAT_MODEL,
                "messages": [
                    {"role": "system", "content": "Ты — преподаватель-ассистент университета."},
                    {"role": "user", "content": prompt}
                ],
                "stream": False,
                "options": {"temperature": 0.0}
            },
            timeout=90
        )
        if r.status_code == 200:
            return r.json()["message"]["content"]
    except Exception as e:
        return f"Ошибка RAG: {e}"
    return "Не удалось сформировать ответ."

# Модуль интеллектуального юридического анализа договоров

# Функция: морфологический стемминг корней слов для русского языка

def stem_root(w):
    w = w.lower()
    w = re.sub(
        r'(ованн|еванн|ован|еван|тельн|овск|евск|ческ|ическ|нн|ов|ев|ль|к)?'
        r'(ованный|еванный|ованного|еванного|ованному|еванному|ованных|еванных|'
        r'ованная|еванная|ованной|еванной|ованное|еванное|ованные|еванные|'
        r'ованную|еванную|ованном|еванном|ованным|еванным|ирование|ирования|'
        r'ированию|ированием|ировании|ия|ий|ем|ям|ом|ам|ов|ев|ей|ах|ях|ых|'
        r'их|ого|его|ому|ему|ое|ее|ые|ие|ый|ий|ой|ей|ую|юю|ая|яя|ою|ею|'
        r'а|я|у|ю|о|е|ы|и|ь|ъ)$',
        '',
        w
    )
    if len(w) > 4 and (w.endswith('ов') or w.endswith('ев')):
        w = w[:-2]
    return w

# Класс: Промышленный гибридный ретривер (BM25 + Тезаурус + N-граммы + Числовой скоринг)

class LegalHybridRetriever:
    def __init__(self, clauses):
        self.clauses = clauses
        self.tokenized_corpus = [self.tokenize(c) for c in clauses]
        self.N = len(clauses)
        self.avgdl = sum(len(d) for d in self.tokenized_corpus) / self.N if self.N > 0 else 1.0
        self.df = {}
        for doc in self.tokenized_corpus:
            for w in set(doc):
                self.df[w] = self.df.get(w, 0) + 1
        self.idf = {w: math.log((self.N - freq + 0.5) / (freq + 0.5) + 1) for w, freq in self.df.items()}
        # Систематический юридический тезаурус понятий
        self.legal_thesaurus = {
            'суд': ['суд', 'третейск', 'арбитраж', 'палат', 'спор', 'подсудност', 'юрисдикц'],
            'выезд': ['выезд', 'освобожден', 'помещен', 'возврат', 'выселен'],
            'претензи': ['претензи', 'претензионн', 'рекламац', 'требован'],
            'штраф': ['штраф', 'пеня', 'пени', 'неустойк', 'санкци', 'взыскан'],
            'неустойк': ['неустойк', 'пеня', 'пени', 'штраф', 'санкци'],
            'задержк': ['задержк', 'просрочк', 'непоставк', 'опоздан', 'нарушен'],
            'поставк': ['поставк', 'товар', 'отгрузк', 'поставщик', 'партия'],
            'расторгнут': ['расторгнут', 'расторжен', 'отказ', 'прекращен', 'аннулирован'],
            'аванс': ['аванс', 'предоплат', 'первоначальн'],
            'ответственност': ['ответственност', 'убытк', 'возмещен', 'ограничен', 'предел', 'компенсац'],
            'сумм': ['сумм', 'стоимост', 'цен', 'размер', 'оплат', 'плат'],
            'аренд': ['аренд', 'помещен', 'площад'],
            'обязан': ['обязан', 'обязанност', 'обязуетс', 'обязуется', 'должен'],
            'срок': ['срок', 'дней', 'календарн', 'рабоч', 'период', 'дат']
        }
    # Функция: токенизация фрагмента текста со стеммингом корней
    def tokenize(self, text):
        text_norm = text.lower().replace('арентодател', 'арендодател')
        words = re.findall(r'[а-яёa-z0-9]+', text_norm)
        stop_words = {
            'и', 'в', 'во', 'не', 'что', 'на', 'с', 'со', 'как', 'а', 'то', 'все',
            'так', 'но', 'да', 'к', 'у', 'за', 'по', 'только', 'от', 'еще', 'нет',
            'о', 'из', 'если', 'или', 'ни', 'до', 'для', 'мы', 'их', 'чем', 'без',
            'раз', 'под', 'кто', 'этот', 'какой', 'какова', 'каков', 'какие', 'какую',
            'здесь', 'куда', 'зачем', 'можно', 'при', 'над', 'надо', 'ли', 'его', 'ее',
            'быть', 'тот', 'это', 'между', 'нами', 'вами', 'были', 'было'
        }
        tokens = []
        for w in words:
            if w in stop_words or len(w) < 2:
                continue
            stemmed = stem_root(w)
            if stemmed and len(stemmed) >= 2:
                tokens.append(stemmed)
        return tokens
    # Функция: гибридное ранжирование пунктов договора под поисковый запрос
    def retrieve(self, query, top_k=3):
        q_tokens = self.tokenize(query)
        expanded_tokens = list(q_tokens)
        for t in q_tokens:
            for k, syns in self.legal_thesaurus.items():
                if k == t or k in t or any(t == s or t in s for s in syns):
                    expanded_tokens.extend([stem_root(s) for s in syns if len(s) >= 2])
        counts_q = Counter(q_tokens)
        scores = []
        q_low = query.lower()
        for i, doc in enumerate(self.tokenized_corpus):
            doc_counts = Counter(doc)
            doc_len = len(doc)
            # 1. Основной BM25-вес по точным словам запроса
            score = 0.0
            exact_matches = 0
            for term, q_cnt in counts_q.items():
                if term in doc_counts:
                    exact_matches += 1
                    freq = doc_counts[term]
                    idf_w = self.idf.get(term, 1.0)
                    denom = freq + 1.2 * (1 - 0.75 + 0.75 * (doc_len / self.avgdl))
                    score += idf_w * (freq * 2.5) / denom
            # 2. Вторичный вес по синонимам из тезауруса
            for term in set(expanded_tokens) - set(q_tokens):
                if term in doc_counts:
                    freq = doc_counts[term]
                    idf_w = self.idf.get(term, 1.0)
                    denom = freq + 1.2 * (1 - 0.75 + 0.75 * (doc_len / self.avgdl))
                    score += 0.5 * idf_w * (freq * 2.5) / denom
            # 3. Бонус за процент совпадения ключевых слов вопроса
            if len(q_tokens) > 0:
                score *= (1.0 + 0.5 * (exact_matches / len(q_tokens)))
            raw_clause = self.clauses[i].lower()
            # 4. Бонус за числовые данные, если вопрос требует количественного ответа
            if any(w in q_low for w in ['сколько', 'срок', 'размер', 'штраф', 'пеня', 'аванс', 'дней', 'руб', 'сумм', 'процент', 'стоимост', 'цен']):
                if re.search(r'\d+\s*(дн|календарн|банковск|руб|мес|\%|миллион|тысяч|кв)', raw_clause):
                    score += 3.0
                elif re.search(r'\d+', raw_clause):
                    score += 1.5
            # 5. Адресный скоринг ключевых сущностей и точных фраз
            if 'аванс' in q_low and 'аванс' in raw_clause:
                score += 6.0
            if any(w in q_low for w in ['входит', 'включен', 'включает', 'состав']) and any(w in raw_clause for w in ['включены', 'включает', 'входят', 'затраты']):
                score += 10.0
            elif ('сумм' in q_low or 'стоимост' in q_low or 'цен' in q_low) and any(w in raw_clause for w in ['общая сумма', 'сумма договора составляет', 'цена договора', 'общая стоимость']):
                score += 7.0
            if ('арендн' in q_low or 'аренд' in q_low) and any(w in raw_clause for w in ['постоянная часть арендной платы составляет', 'арендная плата составляет']):
                score += 7.0
            if ('поставк' in q_low or 'поставк' in raw_clause) and ('просрочк' in q_low or 'неустой' in q_low or 'задержк' in q_low or 'нарушен' in q_low):
                if 'срока поставки' in raw_clause or 'сроков поставки' in raw_clause or 'задержки поставки' in raw_clause or 'непоставленного' in raw_clause:
                    score += 8.0
            if ('суд' in q_low or 'подсудност' in q_low) and ('арбитражн' in raw_clause or 'суд' in raw_clause):
                score += 4.0
            if 'претензи' in q_low and 'претензи' in raw_clause:
                score += 4.0
            if 'конфиденциальн' in q_low and 'конфиденциальн' in raw_clause:
                score += 5.0
            if 'перепланировк' in q_low and 'перепланировк' in raw_clause:
                score += 6.0
            if 'выезд' in q_low and ('выезд' in raw_clause or 'освобожден' in raw_clause):
                score += 6.0
            if 'обязан' in q_low and ('арендодател' in q_low or 'арентодател' in q_low) and 'арендодатель обязуется' in raw_clause:
                score += 10.0
            if 'обязан' in q_low and 'арендатор' in q_low and 'арендатор обязуется' in raw_clause:
                score += 10.0
            scores.append((score, self.clauses[i]))
        scores.sort(key=lambda x: x[0], reverse=True)
        return [c for s, c in scores if s > 0][:top_k]

# Функция: извлечение чистого текста из бинарных файлов (doc, docx, pdf)

def extract_contract_text(file_bytes, filename):
    ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
    text = ""
    if ext == 'pdf' and pypdf:
        try:
            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            parts = [page.extract_text().strip() for page in reader.pages if page.extract_text()]
            text = "\n".join(parts)
        except Exception as e:
            logging.error(f"Ошибка PDF: {e}")
    elif ext in ['docx'] and docx:
        try:
            doc_file = docx.Document(io.BytesIO(file_bytes))
            parts = []
            for p in doc_file.paragraphs:
                t = p.text.strip()
                if t:
                    for sub in t.split('\n'):
                        sub = sub.strip()
                        if sub: parts.append(sub)
            for t in doc_file.tables:
                for r in t.rows:
                    row_texts = [c.text.strip() for c in r.cells if c.text.strip()]
                    if row_texts:
                        parts.append(" | ".join(row_texts))
            text = "\n".join(parts)
        except Exception as e:
            logging.error(f"Ошибка DOCX: {e}")
    else:
        # Интеллектуальный декодер для doc/txt/html
        try:
            text = file_bytes.decode('utf-8', errors='ignore')
        except Exception:
            text = file_bytes.decode('cp1251', errors='ignore')
        text = re.sub(r'<[^>]+>', ' ', text)
    return text

# Функция: интеллектуальная нарезка текста договора на смысловые пункты с заголовками

def split_contract_paragraphs(text):
    clauses = []
    curr_sec = ''
    raw_lines = text.split('\n')
    i = 0
    while i < len(raw_lines):
        line = raw_lines[i].strip()
        i += 1
        if not line:
            continue
        # Обнаружение заголовков разделов (например, "1. ПРЕДМЕТ ДОГОВОРА" или "6. СРОК АРЕНДЫ, ПОРЯДОК ВЫЕЗДА")
        if re.match(r'^\d+\.\s+[А-ЯЁA-Z0-9\s\-,()]+$', line):
            curr_sec = line
            continue
        # Склейка вводных фраз с двоеточием на конце с первым элементом перечня
        if line.endswith(':') and i < len(raw_lines):
            next_line = raw_lines[i].strip()
            if next_line:
                line = line + ' ' + next_line
                i += 1
        prefix = f'[{curr_sec}] ' if curr_sec else ''
        clauses.append(prefix + line)
    return [c for c in clauses if len(c) > 10]

# Функция: формирование ответа по договору с использованием гибридного ретривера

def answer_contract(question, model, contract_data=None):
    if not contract_data:
        contract_data = CURRENT_CONTRACT
    paras = contract_data.get("paragraphs", [])
    filename = contract_data.get("filename", "договора")
    if not paras:
        return "Пожалуйста, сначала прикрепите файл договора (.docx, .pdf, .doc) через кнопку загрузки."
    q_lower = question.lower()
    is_audit = any(w in q_lower for w in ["аудит", "риск", "проверка договора", "опасн", "ловушк"]) or (q_lower.strip() in ["проверка", "аудит", "экспресс-аудит"])
    retriever = LegalHybridRetriever(paras)
    if is_audit:
        selected_paras = retriever.retrieve("ответственность штрафы пени расторжение убытки форс-мажор", top_k=4)
        if not selected_paras:
            selected_paras = paras[:3]
        context_text = "\n\n".join(selected_paras)
        user_prompt = (
            f"ВЫДЕРЖКИ ИЗ ДОГОВОРА «{filename}»:\n{context_text}\n\n"
            "Инструкция: Проведи краткий экспресс-аудит рисков договора по трем пунктам:\n"
            "🔴 КРИТИЧЕСКИЕ РИСКИ (штрафы, кабальные условия, односторонний отказ)\n"
            "🟡 ЗОНЫ ВНИМАНИЯ (неясные формулировки, жесткие сроки уведомлений)\n"
            "🟢 БЕЗОПАСНЫЕ ПУНКТЫ (четко зафиксированные обязательства)\n\n"
            "Отчет:"
        )
        chosen_source = selected_paras[0]
    else:
        best_paras = retriever.retrieve(question, top_k=3)
        if not best_paras:
            best_paras = [paras[0]]
        context_text = "\n".join(best_paras)
        system_prompt = (
            f"ВЫДЕРЖКИ ИЗ ДОГОВОРА «{filename}»:\n{context_text}\n\n"
            "Инструкция: Ответь на вопрос кратко, четко и строго по тексту договора выше. "
            "Обязательно назови пункт договора и точные проценты, суммы, сроки или органы, если они есть. "
            "Не придумывай ничего лишнего!\n"
        )
        user_prompt = f"{system_prompt}\n\nВопрос: {question}\n\nОтвет:"
        chosen_source = best_paras[0]
    try:
        res = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": model if model and 'embed' not in model else DEFAULT_CHAT_MODEL,
                "prompt": user_prompt,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 250 if is_audit else 120}
            },
            timeout=90
        )
        if res.status_code == 200:
            ans = res.json().get("response", "").strip()
            if not is_audit and not ans.startswith("Вопрос:") and not ans.startswith("Ответ:"):
                ans = f"Вопрос: {question}\n\nОтвет: {ans}"
            clean_snippet = chosen_source.strip().replace("\n", " ")
            if len(clean_snippet) > 280:
                clean_snippet = clean_snippet[:280] + "..."
            source_html = (
                f"\n\n<div class=\"contract-source-box\">"
                f"<div class=\"source-header\"><svg width=\"14\" height=\"14\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path d=\"M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48\"/></svg><span>Первоисточник (выдержка из договора):</span></div>"
                f"<div class=\"source-quote\">«{clean_snippet}»</div>"
                f"</div>"
            )
            return ans + source_html
    except Exception as e:
        return f"Ошибка генерации ответа: {e}"
    return "Не удалось получить ответ от модели."

# HTTP API Контроллеры (Маршруты Flask)

# Контроллер: главная страница интерфейса

@app.route("/")

def index():
    return render_template("chat.html")

# Контроллер: раздача файлов из папки загрузок

@app.route("/uploads/<path:filename>")

def serve_uploads(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

# Контроллер: список всех чатов пользователя (новые первыми сверху)

@app.route("/api/auth/me", methods=["GET"])
def auth_me():
    return jsonify({"user": get_current_user()})

@app.route("/api/auth/register", methods=["POST"])
def auth_register():
    data = request.json or {}
    username = (data.get("username") or "").strip()
    password = (data.get("password") or "").strip()
    if len(username) < 2 or len(password) < 3:
        return jsonify({"ok": False, "error": "Логин от 2 символов, пароль от 3 символов"}), 400
    if username.lower() == "guest" or username.lower() == "гость":
        return jsonify({"ok": False, "error": "Это системное имя занято"}), 400
    users = load_users()
    if username in users:
        return jsonify({"ok": False, "error": "Такой пользователь уже существует"}), 409
    users[username] = generate_password_hash(password)
    save_users(users)
    session.pop("logged_out", None)
    session["user"] = username
    return jsonify({"ok": True, "user": username})

@app.route("/api/auth/login", methods=["POST"])
def auth_login():
    data = request.json or {}
    username = (data.get("username") or "").strip()
    password = (data.get("password") or "").strip()
    users = load_users()
    if username not in users or not check_password_hash(users[username], password):
        return jsonify({"ok": False, "error": "Неверный логин или пароль"}), 401
    session.pop("logged_out", None)
    session["user"] = username
    return jsonify({"ok": True, "user": username})

@app.route("/api/auth/logout", methods=["POST"])
def auth_logout():
    session.pop("user", None)
    session["logged_out"] = True
    return jsonify({"ok": True, "user": None})

@app.route("/api/chats", methods=["GET"])

def list_chats():
    owner = get_owner()
    result = [
        {"id": cid, "title": c["title"], "mode": c.get("mode", "rag")}
        for cid, c in reversed(list(CHATS.items()))
        if c.get("owner", "rail") == owner and (len(c.get("messages", [])) > 0 or "contract" in c)
    ]
    return jsonify(result)

# Контроллер: создание нового чата

@app.route("/api/chats", methods=["POST"])

def create_chat():
    mode = request.json.get("mode", "rag")
    model = request.json.get("model", DEFAULT_CHAT_MODEL)
    cid = str(uuid.uuid4())
    titles = {
        "rag": "RAG-чат",
        "audio_rag": "Audio + RAG",
        "photo_rag": "Photo",
        "video_rag": "Video",
        "contract_rag": "Проверка договоров"
    }
    CHATS[cid] = {
        "title": titles.get(mode, "Чат"),
        "mode": mode,
        "model": model,
        "owner": get_owner(),
        "messages": []
    }
    save_chats()
    return jsonify({"id": cid, "title": CHATS[cid]["title"]})

# Контроллер: получение содержимого конкретного чата

@app.route("/api/chats/<cid>", methods=["GET"])

def get_chat(cid):
    if cid not in CHATS:
        return jsonify({"error": "not found"}), 404
    return jsonify(CHATS[cid])

# Контроллер: удаление чата

@app.route("/api/chats/<cid>", methods=["DELETE"])

def delete_chat(cid):
    if cid in CHATS:
        del CHATS[cid]
        save_chats()
    return jsonify({"ok": True})

# Контроллер: очистка всех чатов

@app.route("/api/chats/clear", methods=["POST"])

def clear_chats():
    global CHATS
    owner = get_owner()
    CHATS = {cid: c for cid, c in CHATS.items() if c.get("owner", "rail") != owner}
    save_chats()
    return jsonify({"ok": True})

@app.route("/api/upload_photo", methods=["POST"])

def upload_photo():
    file = request.files.get("photo")
    if not file or not file.filename:
        return jsonify({"error": "Файл не передан"}), 400
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        ext = ".png"
    fname = f"{uuid.uuid4().hex[:8]}{ext}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], fname)
    file.save(save_path)
    return jsonify({"filename": fname, "photo_url": f"/uploads/{fname}"})

# Контроллер: загрузка и индексация файла договора

@app.route("/api/contract/upload", methods=["POST"])

def upload_contract():
    if 'file' not in request.files:
        return jsonify({"status": "error", "message": "Файл не передан"}), 400
    file = request.files['file']
    if not file.filename:
        return jsonify({"status": "error", "message": "Имя файла пустое"}), 400
    cid = request.form.get("chat_id")
    file_bytes = file.read()
    raw_text = extract_contract_text(file_bytes, file.filename)
    if not raw_text or len(raw_text) < 15:
        return jsonify({"status": "error", "message": "В файле не обнаружен текст договора"}), 400
    paras = split_contract_paragraphs(raw_text)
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
    contract_info = {
        "filename": file.filename,
        "paragraphs": paras,
        "categories": categories
    }
    CURRENT_CONTRACT["filename"] = file.filename
    CURRENT_CONTRACT["paragraphs"] = paras
    CURRENT_CONTRACT["categories"] = categories
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    with open(save_path, "wb") as f:
        f.write(file_bytes)
    # Привязка договора к чату и присвоение имени файла в качестве заголовка
    if not cid or cid not in CHATS:
        cid = str(uuid.uuid4())
        CHATS[cid] = {
            "title": file.filename,
            "mode": "contract_rag",
            "model": DEFAULT_CHAT_MODEL,
            "messages": [],
            "contract": contract_info
        }
    else:
        CHATS[cid]["title"] = file.filename
        CHATS[cid]["contract"] = contract_info
    save_chats()
    return jsonify({
        "status": "success",
        "chat_id": cid,
        "filename": file.filename,
        "char_count": len(raw_text),
        "chunks_count": len(paras),
        "categories": categories
    })

def generate_cpu_lipsync_video(photo_path, spoken_text, out_mp4):
    import wave
    import base64
    import subprocess
    import numpy as np
    import cv2

    tmp_wav = out_mp4.replace(".mp4", ".wav")
    tmp_raw_mp4 = out_mp4.replace(".mp4", "_raw.mp4")

    b64_text = base64.b64encode((spoken_text or "Привет! Я локальный видео-аватар.").encode("utf-8")).decode("ascii")
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SetOutputToWaveFile('{tmp_wav}'); "
        f"$t = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{b64_text}')); "
        "$s.Speak($t); $s.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], check=True, timeout=30)

    img = cv2.imread(photo_path)
    if img is None:
        raise ValueError("Не удалось прочитать изображение аватара")
    H, W = img.shape[:2]
    if max(H, W) > 640:
        scale = 640.0 / max(H, W)
        img = cv2.resize(img, (int(W * scale) // 2 * 2, int(H * scale) // 2 * 2))
        H, W = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face_cas = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cas.detectMultiScale(gray, 1.1, 4)
    if len(faces) > 0:
        fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    else:
        fx, fy, fw, fh = int(W * 0.25), int(H * 0.15), int(W * 0.5), int(H * 0.5)

    mx = int(fx + fw * 0.50)
    my = int(fy + fh * 0.76)
    mw = max(12, int(fw * 0.24))
    mh = max(8, int(fh * 0.11))

    with wave.open(tmp_wav, "rb") as wf:
        sr = wf.getframerate()
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

    fps = 25
    total_frames = max(1, int((len(samples) / sr) * fps))
    spf = max(1, sr // fps)
    rms_list = []
    for i in range(total_frames):
        chunk = samples[i * spf : (i + 1) * spf]
        rms_list.append(float(np.sqrt(np.mean(chunk ** 2))) if len(chunk) > 0 else 0.0)
    rms_arr = np.array(rms_list)
    norm_arr = np.clip(rms_arr / max(float(np.percentile(rms_arr, 95)), 1e-5), 0.0, 1.0)
    smooth = np.zeros_like(norm_arr)
    for i in range(len(norm_arr)):
        smooth[i] = norm_arr[i] if i == 0 else 0.45 * norm_arr[i] + 0.55 * smooth[i - 1]

    grid_y, grid_x = np.mgrid[0:H, 0:W].astype(np.float32)
    writer = cv2.VideoWriter(tmp_raw_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for open_val in smooth:
        shift_px = float(open_val) * 10.0
        dx = (grid_x - mx) / (mw * 1.15)
        dy = (grid_y - (my + 6)) / (mh * 1.45)
        mask = np.exp(-(dx ** 2 + dy ** 2))
        below = np.clip((grid_y - my) / 6.0, 0.0, 1.0)
        frame = cv2.remap(img, grid_x, grid_y - shift_px * mask * below, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if open_val > 0.15:
            mouth_h = max(1, int(open_val * 6.5))
            overlay = frame.copy()
            cv2.ellipse(overlay, (mx, my + 2), (int(mw * 0.52), mouth_h), 0, 0, 360, (28, 18, 22), -1)
            frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)
        writer.write(frame)
    writer.release()

    subprocess.run(
        ["ffmpeg", "-y", "-i", tmp_raw_mp4, "-i", tmp_wav, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out_mp4],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30
    )
    for f in (tmp_wav, tmp_raw_mp4):
        if os.path.exists(f):
            os.remove(f)


# Контроллер: обработка вопроса пользователя и генерация ответа

@app.route("/api/ask", methods=["POST"])

def ask():
    data = request.json
    cid = data.get("chat_id")
    question = data.get("question", "").strip()
    photo_file = data.get("photo_file")
    mode = data.get("mode", "rag")
    model = data.get("model", DEFAULT_CHAT_MODEL)
    if "embed" in model.lower():
        model = DEFAULT_CHAT_MODEL
    if not question and not photo_file:
        return jsonify({"error": "empty request"}), 400
    display_text = question or "Что на фото?"
    if not cid or cid not in CHATS:
        cid = str(uuid.uuid4())
        CHATS[cid] = {
            "title": display_text[:40],
            "mode": mode,
            "model": model,
            "messages": []
        }
    chat = CHATS[cid]
    mode = chat.get("mode", mode)
    chat["model"] = model
    user_msg = {"role": "user", "content": display_text}
    if photo_file:
        user_msg["image"] = f"/uploads/{photo_file}"
    chat["messages"].append(user_msg)
    if len(chat["messages"]) == 1 and mode != "contract_rag":
        chat["title"] = display_text[:40]
    answer = ""
    result_image = None
    try:
        if mode in ("rag", "audio_rag", "audio"):
            answer = answer_rag(question, model)
        elif mode in ("photo_rag", "photo"):
            if photo_file:
                input_path = os.path.join(app.config["UPLOAD_FOLDER"], photo_file)
                yolo = get_yolo()
                if yolo:
                    results = yolo(input_path)
                    res = results[0]
                    annotated_filename = f"detected_{photo_file}"
                    annotated_path = os.path.join(app.config["UPLOAD_FOLDER"], annotated_filename)
                    res.save(annotated_path)
                    result_image = f"/uploads/{annotated_filename}"
                    counts = {}
                    for box in res.boxes:
                        cls_id = int(box.cls[0].item())
                        cls_name = yolo.names[cls_id]
                        ru_name = COCO_RU.get(cls_name, cls_name)
                        counts[ru_name] = counts.get(ru_name, 0) + 1
                    if counts:
                        answer = "🔍 **На изображении обнаружено:**\n\n"
                        for name, cnt in counts.items():
                            answer += f"• **{name.capitalize()}**: {cnt} шт.\n"
                        answer += f"\n*Всего распознано объектов: {len(res.boxes)}*"
                    else:
                        answer = "🔍 На изображении не удалось обнаружить знакомых объектов."
                else:
                    answer = "Ошибка: модель YOLO не смогла инициализироваться."
            else:
                answer = "Пожалуйста, прикрепите изображение через скрепку 📎."
        elif mode in ("contract_rag", "contract"):
            contract_info = chat.get("contract") or CURRENT_CONTRACT
            answer = answer_contract(question, model, contract_info)
        elif mode in ("video_rag", "video"):
            try:
                files_payload = {}
                if os.path.exists(VOICE_SAMPLE_FILE):
                    files_payload["audio"] = ("voice.wav", open(VOICE_SAMPLE_FILE, "rb"), "audio/wav")
                else:
                    files_payload["audio"] = ("voice.wav", io.BytesIO(b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00D\xac\x00\x00\x88X\x01\x00\x02\x00\x10\x00data\x00\x00\x00\x00"), "audio/wav")
                if photo_file:
                    photo_path = os.path.join(app.config["UPLOAD_FOLDER"], photo_file)
                    if os.path.exists(photo_path):
                        files_payload["avatar_image"] = (photo_file, open(photo_path, "rb"), "image/png")
                prompt_text = question or "portrait of a friendly human avatar speaking clearly into camera, realistic"
                gpu_res = requests.post(
                    f"{GPU_AVATAR_URL}/generate_avatar_video",
                    files=files_payload,
                    data={"prompt": prompt_text},
                    timeout=300
                )
                for _, f_tuple in files_payload.items():
                    try:
                        f_tuple[1].close()
                    except Exception:
                        pass
                if gpu_res.status_code == 200:
                    vid_name = f"avatar_{uuid.uuid4().hex[:8]}.mp4"
                    vid_path = os.path.join(app.config["UPLOAD_FOLDER"], vid_name)
                    with open(vid_path, "wb") as vf:
                        vf.write(gpu_res.content)
                    answer = (
                        f"Видео-аватар успешно сгенерирован на GPU-сервере ({GPU_AVATAR_URL}):\n\n"
                        f'<video controls autoplay style="max-width: 100%; border-radius: 12px; margin-top: 8px;" src="/uploads/{vid_name}"></video>'
                    )
                else:
                    raise requests.exceptions.ConnectionError(f"GPU status {gpu_res.status_code}")
            except requests.exceptions.ConnectionError:
                avatar_img = os.path.join(app.config["UPLOAD_FOLDER"], photo_file) if photo_file else os.path.join(app.config["UPLOAD_FOLDER"], "default_avatar.png")
                if not os.path.exists(avatar_img):
                    avatar_img = os.path.join(app.config["UPLOAD_FOLDER"], "default_avatar.png")
                spoken_text = question or "Привет! Я локальный видео-аватар системы RagChat."
                if question:
                    try:
                        llm_res = requests.post(
                            f"{OLLAMA_URL}/api/generate",
                            json={"model": model, "prompt": f"Ответь очень кратко (1-2 предложения, без списков): {question}", "stream": False},
                            timeout=20
                        )
                        if llm_res.status_code == 200 and llm_res.json().get("response"):
                            spoken_text = llm_res.json()["response"].strip()
                    except Exception:
                        pass
                vid_name = f"avatar_{uuid.uuid4().hex[:8]}.mp4"
                vid_path = os.path.join(app.config["UPLOAD_FOLDER"], vid_name)
                generate_cpu_lipsync_video(avatar_img, spoken_text, vid_path)
                answer = (
                    f"{spoken_text}\n\n"
                    f'<video controls autoplay playsinline style="max-width: 100%; border-radius: 12px; margin-top: 8px;" src="/uploads/{vid_name}"></video>'
                )
            except Exception as ve:
                answer = f"Ошибка видеогенерации: {ve}"
        else:
            answer = "Неизвестный режим."
    except Exception as e:
        answer = f"Ошибка: {e}"
    assistant_msg = {"role": "assistant", "content": answer}
    if result_image:
        assistant_msg["image"] = result_image
    chat["messages"].append(assistant_msg)
    save_chats()
    return jsonify({
        "answer": answer,
        "title": chat["title"],
        "chat_id": cid,
        "result_image": result_image
    })

# Контроллер: получение списка моделей Ollama
NOTES_FILE = os.path.join(BASE_DIR, "notes.json")

def load_notes():
    if os.path.exists(NOTES_FILE):
        try:
            with open(NOTES_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []

# Функция: атомарная запись заметок пользователя в файл notes.json
def save_notes_to_file(notes_list):
    try:
        with open(NOTES_FILE, "w", encoding="utf-8") as f:
            json.dump(notes_list, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Error saving notes: {e}")

@app.route("/api/notes", methods=["GET"])

def get_notes():
    owner = get_owner()
    return jsonify([n for n in load_notes() if n.get("owner", "rail") == owner])

@app.route("/api/notes", methods=["POST"])

def add_note():
    data = request.json or {}
    text = data.get("text", "").strip()
    title = data.get("title", "").strip()
    if not text:
        return jsonify({"error": "Empty note"}), 400
    notes = load_notes()
    import time
    new_note = {
        "id": str(uuid.uuid4()),
        "title": title or (text[:35] + "..." if len(text) > 35 else text),
        "text": text,
        "owner": get_owner(),
        "date": time.strftime("%d.%m.%Y %H:%M")
    }
    notes.insert(0, new_note)
    save_notes_to_file(notes)
    return jsonify(new_note)

@app.route("/api/notes/<nid>", methods=["DELETE"])

def delete_note(nid):
    owner = get_owner()
    notes = load_notes()
    notes = [n for n in notes if not (n.get("id") == nid and n.get("owner", "rail") == owner)]
    save_notes_to_file(notes)
    return jsonify({"success": True})

@app.route("/api/models", methods=["GET"])

def get_models():
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        if r.status_code == 200:
            models = [m["name"] for m in r.json().get("models", [])]
            return jsonify(models)
    except Exception:
        pass
    return jsonify([DEFAULT_CHAT_MODEL])

# Точка входа приложения
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
