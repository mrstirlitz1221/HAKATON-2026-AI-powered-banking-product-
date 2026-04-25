from __future__ import annotations

import asyncio
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import pandas as pd
from aiogram import Bot, Dispatcher, F
from aiogram.client.default import DefaultBotProperties
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import CallbackQuery, FSInputFile, InlineKeyboardButton, InlineKeyboardMarkup, Message

from db import create_application, find_application, init_db, list_applications, report_summary
from ml.predictor import BASE_FEATURE_COLUMNS, FEATURE_LABELS, get_predictor

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()

FEATURE_STEPS = [
    ("personal_number", "ПИН клиента / персональный номер"),
    ("applicant_name", "Имя клиента / заявки"),
    ("age", "Возраст клиента"),
    ("monthly_income", "Месячный доход"),
    ("employment_years", "Стаж работы, лет"),
    ("loan_amount", "Сумма кредита"),
    ("loan_term_months", "Срок кредита, месяцев"),
    ("interest_rate", "Процентная ставка, %"),
    ("past_due_30d", "Просрочки 30+ дней"),
    ("inquiries_6m", "Кредитные запросы за 6 месяцев"),
]

DEMO_CLIENTS = {
    "good": {
        "personal_number": "20501200123456",
        "applicant_name": "Demo low risk",
        "age": 45,
        "monthly_income": 120000,
        "employment_years": 20,
        "loan_amount": 150000,
        "loan_term_months": 24,
        "interest_rate": 15,
        "past_due_30d": 0,
        "inquiries_6m": 0,
    },
    "manual": {
        "personal_number": "10506200123457",
        "applicant_name": "Demo manual review",
        "age": 51,
        "monthly_income": 60000,
        "employment_years": 20,
        "loan_amount": 500000,
        "loan_term_months": 12,
        "interest_rate": 25,
        "past_due_30d": 0,
        "inquiries_6m": 0,
    },
    "reject": {
        "personal_number": "20101200123458",
        "applicant_name": "Demo reject",
        "age": 12,
        "monthly_income": 0,
        "employment_years": 0,
        "loan_amount": 123123123,
        "loan_term_months": 123,
        "interest_rate": 1,
        "past_due_30d": 0,
        "inquiries_6m": 0,
    },
}


class ScoreFlow(StatesGroup):
    waiting_value = State()


def main_menu() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="📊 Краткий отчёт", callback_data="report")],
            [InlineKeyboardButton(text="📥 Excel-выгрузка", callback_data="export")],
            [InlineKeyboardButton(text="🧠 Новый скоринг", callback_data="score_start")],
            [InlineKeyboardButton(text="🔎 Найти заявку", callback_data="find_help")],
            [
                InlineKeyboardButton(text="✅ Demo approve", callback_data="demo_good"),
                InlineKeyboardButton(text="🕘 Demo review", callback_data="demo_manual"),
                InlineKeyboardButton(text="⛔ Demo reject", callback_data="demo_reject"),
            ],
        ]
    )


def fmt_money(value: Any) -> str:
    try:
        return f"{float(value):,.0f}".replace(",", " ")
    except (TypeError, ValueError):
        return "—"


def decision_emoji(code: str) -> str:
    if code == "APPROVE":
        return "✅"
    if code == "REJECT":
        return "⛔"
    return "🕘"


def format_report() -> str:
    data = report_summary()
    return (
        "📊 <b>Отчёт по кредитным заявкам</b>\n\n"
        f"Всего заявок: <b>{data['total_applications']}</b>\n"
        f"✅ Одобрено: <b>{data['approved']}</b>\n"
        f"🕘 Ручная проверка: <b>{data['manual_review']}</b>\n"
        f"⛔ Отказано: <b>{data['rejected']}</b>\n\n"
        f"Средний P(default): <b>{data['avg_default_probability'] * 100:.2f}%</b>\n"
        f"Средний возраст: <b>{data['avg_age']}</b>\n"
        f"Средний доход: <b>{fmt_money(data['avg_income'])}</b>\n"
        f"Средняя сумма кредита: <b>{fmt_money(data['avg_loan_amount'])}</b>\n"
        f"Общая сумма заявок: <b>{fmt_money(data['total_loan_amount'])}</b>"
    )


def applications_to_excel() -> str:
    rows = list_applications(limit=100000)
    columns = [
        "id", "created_at", "applicant_name", "personal_number", "age", "monthly_income",
        "employment_years", "loan_amount", "loan_term_months", "interest_rate", "past_due_30d",
        "inquiries_6m", "probability_default", "probability_non_default", "prediction_label",
        "risk_level", "decision", "decision_code", "status_reason",
    ]
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=columns)
    else:
        df = df[[c for c in columns if c in df.columns]]

    temp = NamedTemporaryFile(delete=False, suffix=".xlsx")
    temp.close()
    with pd.ExcelWriter(temp.name, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="applications")
        pd.DataFrame([report_summary()]).to_excel(writer, index=False, sheet_name="summary")
    return temp.name


def format_application(item: dict) -> str:
    code = item.get("decision_code", "")
    return (
        f"{decision_emoji(code)} <b>Заявка</b> <code>{str(item.get('id', ''))[:8]}</code>\n\n"
        f"Клиент: <b>{item.get('applicant_name') or 'Без имени'}</b>\n"
        f"ПИН: <code>{item.get('personal_number') or '—'}</code>\n"
        f"Доход: <b>{fmt_money(item.get('monthly_income'))}</b>\n"
        f"Сумма кредита: <b>{fmt_money(item.get('loan_amount'))}</b>\n"
        f"P(default): <b>{float(item.get('probability_default', 0)) * 100:.2f}%</b>\n"
        f"Риск: <b>{item.get('risk_level')}</b>\n"
        f"Решение: <b>{item.get('decision')}</b>\n"
        f"Дата: {item.get('created_at')}"
    )


def run_scoring_and_save(data: dict) -> dict:
    personal_number = str(data.get("personal_number", "")).strip()
    applicant_name = str(data.get("applicant_name", "")).strip() or None
    client_data = {col: float(data[col]) for col in BASE_FEATURE_COLUMNS}
    result = get_predictor().predict(client_data)
    record = create_application(applicant_name, personal_number, result["input_data"], result)
    result["application_id"] = record["id"]
    result["created_at"] = record["created_at"]
    result["personal_number"] = personal_number
    return result


def format_score_result(result: dict) -> str:
    warnings = result.get("warnings") or []
    errors = result.get("validation_errors") or []
    details = ""
    if errors:
        details += "\n\n<b>Ошибки:</b>\n" + "\n".join(f"• {x}" for x in errors)
    if warnings:
        details += "\n\n<b>Предупреждения:</b>\n" + "\n".join(f"• {x}" for x in warnings)

    return (
        f"{decision_emoji(result['decision_code'])} <b>Результат скоринга</b>\n\n"
        f"ID заявки: <code>{str(result.get('application_id', ''))[:8]}</code>\n"
        f"ПИН: <code>{result.get('personal_number', '—')}</code>\n"
        f"P(default): <b>{result['probability_default_percent']}%</b>\n"
        f"Класс: <b>{result['prediction_label']}</b>\n"
        f"Уровень риска: <b>{result['risk_level']}</b>\n"
        f"Решение: <b>{result['decision']}</b>\n"
        f"Порог модели: <b>{result['threshold_percent']}%</b>"
        f"{details}"
    )


async def send_start(message: Message) -> None:
    await message.answer(
        "🏦 <b>Credit AI Bot</b>\n\n"
        "Я помогаю сотруднику банка быстро работать со скорингом:\n"
        "• /report — краткий отчёт\n"
        "• /export — Excel-выгрузка\n"
        "• /score — проверить клиента\n"
        "• /find ID_или_ПИН — найти заявку\n\n"
        "Выберите действие ниже:",
        reply_markup=main_menu(),
    )


def next_step_text(index: int) -> str:
    key, label = FEATURE_STEPS[index]
    if key == "personal_number":
        return f"Введите {label}. Например: <code>20501200123456</code>"
    if key == "applicant_name":
        return f"Введите {label}. Например: <code>Иванов И.И.</code>"
    return f"Введите {label}."


def parse_step_value(key: str, text: str) -> str | float:
    text = text.strip().replace(",", ".")
    if key in {"personal_number", "applicant_name"}:
        if not text:
            raise ValueError("Поле не может быть пустым.")
        return text
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError("Нужно ввести число. Например: 60000 или 25.5") from exc


async def start_score_flow(message: Message, state: FSMContext) -> None:
    await state.clear()
    await state.set_state(ScoreFlow.waiting_value)
    await state.update_data(step=0, values={})
    await message.answer("🧠 <b>Новый скоринг клиента</b>\n\n" + next_step_text(0))


async def handle_step(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    step = int(data.get("step", 0))
    values = data.get("values", {})
    key, _ = FEATURE_STEPS[step]

    try:
        values[key] = parse_step_value(key, message.text or "")
    except ValueError as error:
        await message.answer(f"⚠️ {error}\n\n{next_step_text(step)}")
        return

    step += 1
    if step < len(FEATURE_STEPS):
        await state.update_data(step=step, values=values)
        await message.answer(next_step_text(step))
        return

    await state.clear()
    result = run_scoring_and_save(values)
    await message.answer(format_score_result(result), reply_markup=main_menu())


async def send_export(message: Message) -> None:
    path = applications_to_excel()
    await message.answer_document(FSInputFile(path), caption="📥 Excel-отчёт по кредитным заявкам")


async def send_find(message: Message, query: str) -> None:
    item = find_application(query)
    if item is None:
        await message.answer("Заявка не найдена. Используйте полный/короткий ID или ПИН клиента.")
        return
    await message.answer(format_application(item))


async def main() -> None:
    if not TOKEN:
        raise RuntimeError(
            "Не найден TELEGRAM_BOT_TOKEN. Укажите токен перед запуском: set TELEGRAM_BOT_TOKEN=..."
        )

    init_db()
    bot = Bot(TOKEN, default=DefaultBotProperties(parse_mode="HTML"))
    dp = Dispatcher(storage=MemoryStorage())

    @dp.message(Command("start"))
    async def cmd_start(message: Message) -> None:
        await send_start(message)

    @dp.message(Command("report"))
    async def cmd_report(message: Message) -> None:
        await message.answer(format_report())

    @dp.message(Command("export"))
    async def cmd_export(message: Message) -> None:
        await send_export(message)

    @dp.message(Command("score"))
    async def cmd_score(message: Message, state: FSMContext) -> None:
        await start_score_flow(message, state)

    @dp.message(Command("find"))
    async def cmd_find(message: Message) -> None:
        parts = (message.text or "").split(maxsplit=1)
        if len(parts) < 2:
            await message.answer("Напишите так: <code>/find ID_или_ПИН</code>")
            return
        await send_find(message, parts[1])

    @dp.callback_query(F.data == "report")
    async def cb_report(callback: CallbackQuery) -> None:
        await callback.answer()
        await callback.message.answer(format_report())

    @dp.callback_query(F.data == "export")
    async def cb_export(callback: CallbackQuery) -> None:
        await callback.answer()
        await send_export(callback.message)

    @dp.callback_query(F.data == "score_start")
    async def cb_score(callback: CallbackQuery, state: FSMContext) -> None:
        await callback.answer()
        await start_score_flow(callback.message, state)

    @dp.callback_query(F.data == "find_help")
    async def cb_find_help(callback: CallbackQuery) -> None:
        await callback.answer()
        await callback.message.answer("🔎 Найти заявку можно командой:\n<code>/find ID_или_ПИН</code>")

    @dp.callback_query(F.data.startswith("demo_"))
    async def cb_demo(callback: CallbackQuery) -> None:
        await callback.answer()
        kind = callback.data.replace("demo_", "")
        result = run_scoring_and_save(DEMO_CLIENTS[kind])
        await callback.message.answer(format_score_result(result), reply_markup=main_menu())

    @dp.message(ScoreFlow.waiting_value)
    async def msg_score_step(message: Message, state: FSMContext) -> None:
        await handle_step(message, state)

    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
