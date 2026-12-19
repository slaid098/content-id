# content-id

Профиль проекта к глобальному `AGENTS.md`; нормативный стандарт кода —
скилл `code-standards`. Профиль: `cli/library`.

## Стек

Python 3.12, uv, setuptools. Runtime-зависимости — `imageio-ffmpeg`
(встроенный ffmpeg) и `numpy` для сравнения видео. Dev-группа — pytest,
pytest-cov, ruff, mypy.

## Layout

- `src/content_id/` — пакет: вход `cli/main.py` и дверь `cli/__init__.py`,
  ответ в `schemas/content_id/response.py`, константы в `constants/`,
  ошибки в `exceptions/cli.py`.
- `src/content_id/similarity/` — капсула движка: дверь `__init__.py`,
  декодирование через ffmpeg в `backend.py`, чистые признаки и метрики в
  `features.py`, оркестрация в `service.py`.
- `config/` — зарезервированная сквозная папка; настроек нет.
- `main.py` в корне — запуск CLI из репозитория; console script —
  `content-id`, модульный запуск — `python -m content_id`.
- `tests/unit/cli/`, `tests/unit/similarity/` — тесты контракта CLI и чистых
  функций; `tests/integration/similarity/` — тесты на синтетических роликах;
  `tests/conftest.py` — общий conftest.
- `pyproject.toml` — ruff, mypy strict, pytest с покрытием ≥ 90% и
  маркерами `unit/integration/e2e/live`, конфиг аудита.
- `.github/workflows/ci.yml` — lint, format, mypy, pytest и отдельный
  audit-gate с движком v0.6.0.

## Гейт

```bash
uv sync --all-groups
./gate.sh
```

`gate.sh` запускает `ruff check .`, `ruff format --check .`, `mypy src`,
`pytest` и `audit-gate` по `audit-baseline.json` против `origin/main`
движком v0.6.0. Перед завершением задачи гейт должен быть зелёным.

## Отклонения

Осознанные отклонения от backend-профиля стандарта — все в
`[tool.audit].ignore` с причиной:

- `config_composition` — движку не нужны `pydantic-settings` и `loguru`:
  настроек и логов нет, чтобы не тащить неиспользуемые зависимости.
- `logging_style` — `print` в CLI пишет контрактный JSON/строку в stdout и
  ошибки в stderr, это не логи.
- `docker_layout` — CLI-библиотека не публикует сервис и не собирается в
  контейнер.
