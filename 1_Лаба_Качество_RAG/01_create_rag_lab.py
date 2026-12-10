# Лабораторная работа №2: Индексация с настраиваемыми chunk_size и overlap
# Индексация текстовых файлов в векторную базу данных PostgreSQL (pgvector)
import os
import sys
import psycopg2
import requests

# Параметры подключения к Ollama и модели эмбеддингов
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "qwen3-embedding:0.6b"  # Модель вычисления смысловых векторов

# Параметры подключения к базе данных PostgreSQL
DB_CONFIG = dict(
    host="localhost",
    port=5433,
    dbname="ragdb",
    user="raguser",
    password="password",
)

# Вычисление вектора эмбеддинга для фрагмента текста через Ollama
def get_embedding(text: str):
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={
            "model": EMBED_MODEL,
            "prompt": text,
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["embedding"]  # Возвращает список чисел

# Разбиение текста на перекрывающиеся кусочки (чанки) по словам
def chunk_text(text: str, chunk_size=800, overlap=200):
    words = text.replace("\n", " ").split()  # Текст в список слов

    if overlap >= chunk_size:
        raise ValueError("overlap должен быть меньше chunk_size")

    start = 0
    chunk_number = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))  # Граница конца чанка
        chunk = " ".join(words[start:end])        # Сборка слов обратно в текст

        if chunk.strip():
            yield chunk_number, chunk  # Отдаем номер и текст чанка
            chunk_number += 1

        if end == len(words):
            break

        start = end - overlap  # Сдвигаем окно с учетом перекрытия

# Удаление старых записей документа из БД перед повторной индексацией
def clear_document(title: str):
    with psycopg2.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE title = %s", (title,))

# Полный процесс индексации документа: чанкинг, эмбеддинги, запись в SQL
def index_document(title: str, content: str, chunk_size=800, overlap=200):
    clear_document(title)  # Очищаем старые версии этого файла

    chunks = list(chunk_text(content, chunk_size, overlap))  # Нарезаем на чанки

    with psycopg2.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            for chunk_number, chunk in chunks:
                embedding = get_embedding(chunk)  # Считаем вектор через Ollama
                embedding_str = "[" + ",".join(map(str, embedding)) + "]"  # Формат вектора SQL

                # Вставляем фрагмент и его вектор в таблицу documents
                cur.execute(
                    """
                    INSERT INTO documents
                        (title, content, chunk_number, embedding)
                    VALUES (%s, %s, %s, %s::vector)
                    """,
                    (title, chunk, chunk_number, embedding_str),
                )

    print(f"Документ: {title}")
    print(f"Количество чанков: {len(chunks)}")
    print(f"chunk_size={chunk_size}, overlap={overlap}")

# Чтение содержимого файла с диска в кодировке UTF-8
def read_text_file(filename: str):
    with open(filename, "r", encoding="utf-8") as f:
        return f.read()

# Запуск скрипта из командной строки
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(
            "Использование:\n"
            "python create_rag_lab.py document.txt [chunk_size] [overlap]\n\n"
            "Пример:\n"
            "python create_rag_lab.py lecture.txt 800 200"
        )
        sys.exit(1)

    filename = sys.argv[1]
    chunk_size = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    overlap = int(sys.argv[3]) if len(sys.argv) > 3 else 200

    if not os.path.exists(filename):
        raise FileNotFoundError(filename)

    text = read_text_file(filename)  # Читаем файл
    index_document(                  # Запускаем индексацию в PostgreSQL
        title=os.path.basename(filename),
        content=text,
        chunk_size=chunk_size,
        overlap=overlap,
    )
