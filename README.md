# content-id

CLI проверки уникальности видео: сравнивает оригинал и кандидата и возвращает
схожесть контента. Сейчас это минимальный stub без движка.

## О проекте

`content-id` принимает пути к оригинальному и проверяемому видео и возвращает
результат сравнения в JSON или одной человекочитаемой строкой. Движок
сравнения ещё не подключён, поэтому CLI честно возвращает stub-ответ:
`available=false`, `checked=false`, `similarity=null`.

Файлы только проверяются на существование, тип и читаемость; содержимое не
читается и не декодируется. Медиа-зависимостей и реального сравнения пока нет.

## Запуск

```bash
uv sync --all-groups
uv run python -m content_id check --original /tmp/a.mp4 --candidate /tmp/b.mp4 --json
uv run content-id check --original /tmp/a.mp4 --candidate /tmp/b.mp4
```

После установки проекта доступен console script `content-id` с тем же
контрактом; `uv run python -m content_id` и `uv run python main.py` запускают
тот же CLI.

## Конфигурация

У заглушки нет настроек и переменных окружения: параметры задаются только
аргументами `--original`, `--candidate` и `--json`. `.env` не требуется.
Подключение движка и его конфигурация появятся отдельной задачей.

## Контракт CLI

```bash
content-id check --original <path> --candidate <path> [--json]
```

- оба пути обязательны; CLI проверяет, что пути существуют, являются файлами и
  читаемы, но не читает содержимое и не декодирует видео;
- `--json` печатает в stdout ровно один JSON-объект и завершается с кодом `0`;
- без `--json` печатает одну человекочитаемую строку с тем же смыслом;
- ошибка аргументов или отсутствующего/нечитаемого файла — сообщение в stderr
  и ненулевой код выхода, JSON в stdout не печатается и трейсбека нет.

### JSON-ответ (`schema_version=1`)

```json
{"schema_version":1,"available":false,"checked":false,"similarity":null,"reason":"content_id_engine_not_connected"}
```

Поля: `schema_version` (int, `1`), `available` (bool), `checked` (bool),
`similarity` (число `0..1` или `null`), `reason` (строка или `null`).

### Stub-ответ

```json
{"schema_version":1,"available":false,"checked":false,"similarity":null,"reason":"content_id_engine_not_connected"}
```

`available=false`, `checked=false`, `similarity=null`,
`reason="content_id_engine_not_connected"`. Заглушка остаётся рабочим режимом
после подключения движка и не меняет набор полей.

## Тесты

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src
./gate.sh
```

`./gate.sh` повторяет CI: линтер, формат, типы, тесты с покрытием ≥ 90% и
audit-gate движком v0.6.0 по `audit-baseline.json`.
