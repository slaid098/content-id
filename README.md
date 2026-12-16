# content-id

CLI проверки уникальности видео: сравнивает оригинал и кандидата и возвращает
схожесть контента. Сейчас это минимальный stub без движка.

## Контракт CLI

```bash
content-id check --original <path> --candidate <path> --json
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

## Запуск

```bash
python -m content_id check --original /tmp/a.mp4 --candidate /tmp/b.mp4 --json
```

После установки проекта (`pip install .`) доступен console script `content-id`
с тем же контрактом.

## Тесты

```bash
python -m pytest -q
```
