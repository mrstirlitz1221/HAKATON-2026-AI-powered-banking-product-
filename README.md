# Credit AI — Flask + SQLite + Telegram Bot

Готовый MVP хакатон-проекта по кредитному скорингу.

В проекте есть:

- веб-интерфейс на Flask + HTML/CSS/JS;
- backend API на Flask;
- локальная SQLite-база для истории заявок;
- ML-модель `trained_credit_model.pkl`;
- Telegram-бот на aiogram;
- Excel-выгрузка отчётов;
- файл обучения `backend/train_final_credit_model.py` для демонстрации ML-кода.

## Структура

```text
credit_scoring_flask_sqlite/
├── backend/
│   ├── app.py                  # Flask-сайт и API
│   ├── bot.py                  # Telegram-бот
│   ├── db.py                   # SQLite-слой
│   ├── ml/predictor.py         # инференс модели + бизнес-правила
│   ├── saved_models/trained_credit_model.pkl
│   └── train_final_credit_model.py
├── frontend/
│   ├── templates/index.html
│   └── static/app.js, styles.css
├── requirements.txt
├── run.bat
├── run_bot.bat
└── README.md
```

## Быстрый запуск сайта на Windows

```bat
run.bat
```

После запуска открыть:

```text
http://127.0.0.1:5000
```

База SQLite создаётся автоматически:

```text
backend/instance/credit_scoring.db
```

## Запуск Telegram-бота

1. Получи токен у BotFather.
2. В PowerShell в папке проекта выполни:

```powershell
$env:TELEGRAM_BOT_TOKEN="PASTE_YOUR_BOT_TOKEN_HERE"
.\run_bot.bat
```

В обычном cmd:

```bat
set TELEGRAM_BOT_TOKEN=PASTE_YOUR_BOT_TOKEN_HERE
run_bot.bat
```

На Linux/Mac:

```bash
export TELEGRAM_BOT_TOKEN=PASTE_YOUR_BOT_TOKEN_HERE
./run_bot.sh
```

## Команды Telegram-бота

```text
/start   — меню с inline-кнопками
/report  — краткий текстовый отчёт
/export  — Excel-отчёт по заявкам
/score   — скоринг клиента через диалог
/find ID_или_ПИН — найти заявку по ID или персональному номеру
```

Также в меню есть demo-кнопки: approve / review / reject.

## Поля заявки

Сайт и бот запрашивают:

```text
personal_number — ПИН клиента / персональный номер, обязательное поле, на модель не влияет
age
monthly_income
employment_years
loan_amount
loan_term_months
interest_rate
past_due_30d
inquiries_6m
```

ML-модель использует только числовые признаки:

```text
age, monthly_income, employment_years, loan_amount, loan_term_months,
interest_rate, past_due_30d, inquiries_6m
```

`personal_number` сохраняется в базе для истории, поиска и отчётов.

## Что делает система

1. Принимает данные клиента.
2. Проверяет бизнес-правила: возраст, доход, кредитная нагрузка, некорректные значения.
3. Считает вероятность дефолта через ML-модель.
4. Возвращает решение:
   - `APPROVE` — можно одобрить;
   - `MANUAL_REVIEW` — нужна ручная проверка;
   - `REJECT` — отказ / высокий риск.
5. Сохраняет заявку в SQLite.
6. Позволяет смотреть историю и экспортировать Excel.

## API

```text
GET  /api/health
GET  /api/dashboard
GET  /api/report
GET  /api/export
GET  /api/applications
GET  /api/applications/find/<id_or_pin>
POST /api/score
DELETE /api/applications
```

Пример `POST /api/score`:

```json
{
  "applicant_name": "Demo client",
  "personal_number": "20501200123456",
  "age": 35,
  "monthly_income": 60000,
  "employment_years": 7,
  "loan_amount": 500000,
  "loan_term_months": 24,
  "interest_rate": 25,
  "past_due_30d": 0,
  "inquiries_6m": 1
}
```

## Для защиты

Формулировка:

> Мы разработали мультиканальную систему кредитного скоринга: веб-интерфейс для сотрудников банка, ML-backend, SQLite-базу для истории заявок и Telegram-бота для быстрых отчётов, Excel-выгрузки, поиска заявок и скоринга клиента прямо из мессенджера.

