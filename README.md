# Day 1 — базовый LLM pipeline

Небольшой CLI-сервис принимает произвольный текст и возвращает JSON с кратким
summary, тремя ключевыми мыслями и полезным ответом. Вызов модели, промпт и
сборка пайплайна разделены по модулям.

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Заполните `OPENAI_API_KEY` в `.env`. Для OpenAI-совместимого API можно также
изменить `OPENAI_BASE_URL` и `OPENAI_MODEL`.

## Запуск

Один текст:

```bash
python main.py --text "Нужна помощь с планом изучения Python" --verbose
```

Текст из файла:

```bash
python main.py --file sample_inputs/01_delivery_issue.txt
```

Все три демонстрационных сценария и сохранение результата:

```bash
python main.py --demo --output outputs/demo.json --verbose
```

## Структура

- `llm_client.py` — единственное место с вызовом LLM API и обработкой ошибок API.
- `prompts.py` — системный промпт и шаблон пользовательского сообщения.
- `main.py` — CLI, JSON-разбор и базовая проверка результата.
- `sample_inputs/` — три готовых текста для демонстрации.

Результат имеет формат:

```json
{
  "summary": "...",
  "key_points": ["...", "...", "..."],
  "helpful_response": "..."
}
```
