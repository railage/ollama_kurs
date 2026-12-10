-- Инициализация векторной базы данных PostgreSQL с расширением pgvector
CREATE EXTENSION IF NOT EXISTS vector; -- Подключение модуля векторных операций

DROP TABLE IF EXISTS documents;        -- Сброс старой таблицы

-- Таблица хранения чанков документов и их эмбеддингов
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,             -- Уникальный идентификатор чанка
    title TEXT NOT NULL,               -- Имя исходного файла документа
    content TEXT NOT NULL,             -- Текст фрагмента (чанка)
    chunk_number INTEGER NOT NULL,     -- Порядковый номер чанка в документе
    embedding VECTOR(1024)             -- Вектор смысла размерности 1024 (qwen3-embedding)
);

-- Индекс IVFFlat для ускорения косинусного поиска по векторам
CREATE INDEX IF NOT EXISTS documents_embedding_idx
ON documents
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);
