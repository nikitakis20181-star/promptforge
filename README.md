# PromptForge — AI Prompt Optimizer

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Status: MVP](https://img.shields.io/badge/status-MVP-orange)

**Русский** · [English](README.en.md)

Опишите задачу. PromptForge сгенерирует до 100 вариантов промпта, протестирует их,
улучшит генетическим алгоритмом и вернёт топ-3 с метриками.

![Веб-интерфейс PromptForge в демо-режиме](docs/screenshot.png)

*Скриншот сделан в демо-режиме: оценки на нём имитированы.*

**Содержание:** [Как это работает](#как-это-работает) · [Быстрый старт](#быстрый-старт) ·
[Настоящие модели](#настоящие-модели) · [API](#api) · [Тарифы](#тарифы) ·
[Ограничения](#ограничения-mvp) · [Разработка](#разработка)

## Как это работает

```mermaid
flowchart TD
    A["Задача и примеры"] --> B["Генерация до 100 вариантов"]
    B --> C["Отсев слабых"]
    C --> D["Скрещивание и мутации"]
    D -->|"следующее поколение"| D
    D --> E["A/B-тест на отложенных примерах"]
    E --> F["Топ-3 с метриками"]
```

1. **Генерация** — варианты с разными стратегиями (роль, формат, примеры и т. д.).
2. **Отсев** — все проверяются на 2 примерах, лучшие 25 на большем числе, остаются 10.
3. **Эволюция** — турнирный отбор, скрещивание и мутации силами LLM.
4. **A/B-тест** — финалисты сравниваются с базовым промптом на отложенных примерах
   (парный бутстрэп, 95% интервал).

Эволюция останавливается раньше, если `patience` поколений подряд не дают улучшения.
Если ответ дословно совпал с эталоном, судья не вызывается.

Победители выбираются по обучающим примерам, а отложенные служат только для измерения.

## Быстрый старт

Нужен Python 3.11+.

```bash
git clone https://github.com/YOUR_USERNAME/promptforge.git
cd promptforge
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
promptforge create-key --email you@example.com --plan team
uvicorn promptforge.api:app
```

Откройте http://localhost:8000 и вставьте ключ. Документация API: `/docs`.

> По умолчанию включён **демо-режим** (`mock`): ответы и оценки имитируются,
> чтобы проверить интерфейс без затрат. Качество промптов он не измеряет.

## Настоящие модели

Приложение читает переменные окружения (`.env` сам по себе не загружается):

```bash
cp .env.example .env      # впишите PROMPTFORGE_PROVIDER и ключ
set -a; source .env; set +a
promptforge optimize examples/sentiment.json
```

Или через Docker (сначала создайте `.env`): `docker compose up --build`, затем
`docker compose exec app promptforge create-key --email you@example.com`.

**Расходы.** Один запуск делает до `max_calls` платных запросов (по умолчанию 1500).
С LLM-судьёй один тест стоит два запроса. Начните с `population: 20, max_calls: 200`.

## API

```bash
curl -X POST http://localhost:8000/v1/optimizations \
  -H "Authorization: Bearer $PF_KEY" -H "Content-Type: application/json" \
  -d @examples/sentiment.json
# {"id": "...", "status": "running"}
curl http://localhost:8000/v1/optimizations/ID -H "Authorization: Bearer $PF_KEY"
```

| Метод | Путь | Назначение |
|---|---|---|
| POST | `/v1/optimizations` | запустить оптимизацию |
| GET | `/v1/optimizations/{id}` | статус и результат |
| GET | `/v1/optimizations` | история запусков |
| POST | `/v1/optimizations/{id}/cancel` | отменить запуск |
| DELETE | `/v1/optimizations/{id}` | стереть данные запуска |
| POST | `/v1/keys/rotate` | заменить свой ключ |
| GET | `/v1/audit` | журнал действий |
| GET | `/v1/me` | тариф и расход квоты |
| POST | `/v1/team/keys` | ключ для участника команды |
| POST | `/billing/checkout` | подписка через Stripe |
| POST | `/billing/webhook` | события Stripe |

## Тарифы

| | Freelancer | Team |
|---|---|---|
| Цена в месяц | $29 | $99 |
| Запусков | 30 | 150 |
| Вариантов | до 100 | до 200 |
| Вызовов LLM на запуск | 1500 | 4000 |
| Ключей | 1 | 10 |

Лимиты лежат в `promptforge/config.py`. **Перед продажей посчитайте себестоимость**
на выбранной модели: лимиты взяты как отправная точка и по ценам моделей не проверялись.

### Stripe

Создайте две месячные цены, заполните `STRIPE_*`, направьте webhook на
`/billing/webhook` с событиями `checkout.session.completed`,
`checkout.session.async_payment_succeeded`, `customer.subscription.deleted`.

## Ограничения MVP

- Один процесс: задачи выполняются внутри веб-сервера и прерываются при перезапуске.
- SQLite; для нагрузки нужны PostgreSQL и очередь задач.
- Нет rate limiting, подтверждения email и восстановления ключа; ключи можно только заменить.
- Неудачные платежи по подписке отключают доступ только после её отмены в Stripe.
- LLM-судья может ошибаться; где есть точный ответ, используйте `contains` или `exact`.

## Структура

```text
promptforge/
  engine.py     генерация, отсев, эволюция, A/B-тест
  llm.py        Anthropic, OpenAI-совместимые API, демо-режим
  scoring.py    оценка ответов
  stats.py      парный бутстрэп
  api.py        HTTP API
  billing.py    Stripe
  db.py         SQLite
  cli.py        команды терминала
  static/       веб-интерфейс
tests/          тесты
examples/       пример задачи
```

## Разработка

```bash
ruff check . && pytest -q
```

Как предложить изменение: [CONTRIBUTING.md](CONTRIBUTING.md). Об уязвимостях: [SECURITY.md](SECURITY.md).
История версий: [CHANGELOG.md](CHANGELOG.md).

## Лицензия

[MIT](LICENSE)
