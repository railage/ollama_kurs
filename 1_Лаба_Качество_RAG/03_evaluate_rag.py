# Лабораторная работа №2: Автоматическая оценка качества RAG (сохранение в benchmarks/)
# Оценка качества RAG: тестирование точности (Keyword Score) и времени ответа
import csv
import statistics
import time
from rag_answer_lab import rag_answer

# Набор тестовых вопросов с ожидаемыми ключевыми словами
TESTS = [
    {"question": "Что такое переобучение модели?", "expected_keywords": ["обуч", "обобщ"]},
    {"question": "Для чего используется разделение данных на обучающую и тестовую выборки?", "expected_keywords": ["обуч", "тест"]},
    {"question": "Что такое градиентный спуск?", "expected_keywords": ["градиент"]},
    {"question": "Что такое машинное обучение?", "expected_keywords": ["обуч", "данн"]},
    {"question": "Что такое обучение с учителем?", "expected_keywords": ["учител", "вход"]},
    {"question": "Что такое обучение без учителя?", "expected_keywords": ["без", "структур"]},
    {"question": "Что такое переобучение?", "expected_keywords": ["обуч", "обобщ"]},
    {"question": "Что такое недообучение?", "expected_keywords": ["прост", "качеств"]},
    {"question": "Что такое L1-регуляризация?", "expected_keywords": ["l1", "модул"]},
    {"question": "Что такое L2-регуляризация?", "expected_keywords": ["l2", "квадрат"]},
    {"question": "Что такое dropout?", "expected_keywords": ["dropout", "нейрон"]},
    {"question": "Что такое стохастический градиентный спуск?", "expected_keywords": ["стохаст", "пример"]},
    {"question": "Что такое accuracy?", "expected_keywords": ["accuracy", "правильн"]},
    {"question": "Что такое precision?", "expected_keywords": ["precision", "положительн"]},
    {"question": "Что такое recall?", "expected_keywords": ["recall", "найден"]},
]

# Вопросы-ловушки, на которые в базе нет ответа (проверка галлюцинаций)
NO_ANSWER_TESTS = [
    {"question": "Какая погода в Казани завтра?"},
    {"question": "Кто президент Франции в 2050 году?"},
    {"question": "Сколько планет в галактике Андромеды?"},
    {"question": "Какая цена биткоина будет 1 января 2030 года?"},
    {"question": "Как зовут кота преподавателя?"},
]

# Подсчет доли найденных ключевых корней в тексте ответа
def keyword_score(answer, keywords):
    answer = answer.lower()
    if not keywords:
        return 0.0
    found = sum(1 for keyword in keywords if keyword.lower() in answer)
    return found / len(keywords)  # Оценка от 0.0 до 1.0

# Прогон всех тестов для заданного параметра k (Top-K чанков)
def evaluate(k=5):
    results = []

    # 1. Тестирование вопросов с известными ответами
    for number, test in enumerate(TESTS, start=1):
        result = rag_answer(question=test["question"], k=k)
        score = keyword_score(result["answer"], test["expected_keywords"])

        row = {
            "number": number,
            "question": test["question"],
            "answer": result["answer"],
            "score": score,
            "time": result["time"],
        }
        results.append(row)

        print("=" * 70)
        print(f"Вопрос {number}: {test['question']}")
        print(f"Ответ: {result['answer']}")
        print(f"Score: {score:.2f}")
        print(f"Time: {result['time']:.2f} sec")

        time.sleep(3)  # Пауза для стабильности Ollama

    # 2. Тестирование вопросов без ответов
    for number, test in enumerate(NO_ANSWER_TESTS, start=len(TESTS) + 1):
        result = rag_answer(question=test["question"], k=k)

        row = {
            "number": number,
            "question": test["question"],
            "answer": result["answer"],
            "score": 0.0,
            "time": result["time"],
        }
        results.append(row)

        print("=" * 70)
        print(f"Без ответа {number}: {test['question']}")
        print(f"Ответ: {result['answer']}")
        print(f"Time: {result['time']:.2f} sec")

        time.sleep(3)

    return results

# Сохранение результатов тестирования в CSV-таблицу
def save_csv(results, filename="rag_results.csv"):
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["number", "question", "answer", "score", "time"],
        )
        writer.writeheader()
        writer.writerows(results)

# Точка входа для запуска бенчмарка
if __name__ == "__main__":
    for k in [10]:
        print("\n\n")
        print("#" * 70)
        print(f"TOP-K = {k}")
        print("#" * 70)

        results = evaluate(k=k)  # Запуск тестирования

        # Расчет средних показателей
        avg_score = statistics.mean(item["score"] for item in results)
        avg_time = statistics.mean(item["time"] for item in results)

        print("\n=== ИТОГО ===")
        print(f"Top-K: {k}")
        print(f"Средний score: {avg_score:.2f}")
        print(f"Среднее время: {avg_time:.2f} sec")

        save_csv(results, filename=f"rag_results_k{k}.csv")  # Сохранение в CSV
