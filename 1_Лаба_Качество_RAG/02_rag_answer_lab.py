# Лабораторная работа №2: Поиск с настраиваемым top_k и параметрами контекста
# Вспомогательный модуль RAG-ответов с замером времени выполнения (для лабораторных тестов)
import time
import psycopg2
import requests

# Настройки подключения к Ollama
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "qwen3-embedding:0.6b"  # Модель вычисления смысловых векторов
CHAT_MODEL = "qwen2.5:1.5b"          # Модель генерации текста

# Параметры подключения к PostgreSQL
DB_CONFIG = dict(
    host="localhost",
    port=5433,
    dbname="ragdb",
    user="raguser",
    password="password",
)

# Вычисление вектора эмбеддинга для строки через Ollama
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
    return response.json()["embedding"]

# Векторный поиск ближайших k чанков по косинусному расстоянию (<=>)
def retrieve_context(question: str, k=5):
    embedding = get_embedding(question)  # Получаем вектор вопроса
    embedding_str = "[" + ",".join(map(str, embedding)) + "]"

    with psycopg2.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    title,
                    chunk_number,
                    content,
                    embedding <=> %s::vector AS distance
                FROM documents
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (embedding_str, embedding_str, k),
            )
            return cur.fetchall()  # Возвращает список кортежей с чанками и расстоянием

# Сборка системной инструкции и контекста для передачи в LLM
def build_prompt(question: str, context_rows):
    blocks = []

    # Формируем блоки с указанием источника и расстояния
    for title, chunk_number, content, distance in context_rows:
        blocks.append(
            f"[Источник: {title}, chunk={chunk_number}, distance={distance:.4f}]\n"
            f"{content[:500]}"
        )

    context = "\n\n".join(blocks)

    # Запрет на выдумку фактов
    system = (
        "Ты RAG-ассистент. "
        "Отвечай только на основании предоставленного контекста. "
        "Если ответа в контексте нет, ответь: "
        "'В предоставленном контексте ответа нет.' "
        "Не придумывай факты."
    )

    user = f"""Вопрос:
{question}

Контекст:
{context}
"""
    return system, user

# Отправка запроса в языковую модель Ollama
def ask_ollama(system: str, user: str):
    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
        },
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]  # Текст ответа

# Полный RAG-пайплайн с замером точного времени работы (в секундах)
def rag_answer(question: str, k=5):
    started = time.perf_counter()  # Старт таймера

    context_rows = retrieve_context(question, k=k)      # 1. Поиск чанков
    system, user = build_prompt(question, context_rows) # 2. Сборка промпта
    answer = ask_ollama(system, user)                   # 3. Генерация ответа

    elapsed = time.perf_counter() - started  # Замер затраченного времени

    return {
        "question": question,
        "answer": answer,
        "context": context_rows,
        "time": elapsed,
    }

# Точка входа для быстрого теста из консоли
if __name__ == "__main__":
    test_question = "Что такое градиентный спуск?"
    res = rag_answer(test_question, k=5)
    print("Вопрос:", res["question"])
    print("Ответ:", res["answer"])
    print(f"Время: {res['time']:.2f} сек")
