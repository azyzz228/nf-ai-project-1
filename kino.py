import json
import argparse
import sys

import os
import time
from typing import Literal

import keyword_search
from openai import OpenAI

from pydantic import BaseModel

from dotenv import load_dotenv
load_dotenv()

MODEL=""
LIMIT=2000
BASICS= []
PRICE = {"gpt-6-luna": (0.10, 0.50), "gpt-6-astra": (10.00, 50.00)}
INSTRUCTIONS = """
PROMPT
"""

class Recipe(BaseModel):
    status: Literal["ok", "too_little", "not_food"]
    reason: str
    title: str
    minutes: int
    steps: list[str]
    ingredients: list[str]

def log(model, request, outcome, started, completion=None):
    row = {
        "time": time.strftime("%H:%M:%S"),
        "model": model,
        "request": request,
        "outcome": outcome,
        "seconds": round(time.time() - started, 1),
    }
    if completion:
        usage = completion.usage
        price_in, price_out = PRICE.get(model, (0, 0))
        row["id"] = completion.id
        row["usage"] = usage.model_dump()
        row["usd"] = (usage.prompt_tokens * price_in
                      + usage.completion_tokens * price_out) / 1_000_000
    with open("calls.jsonl", "a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row

def recomment(client, model, fridge, wish, effort="none", instructions=INSTRUCTIONS):
    started = time.time()
    # TODO: check_input guardrail + log

    data = (f"<холодильник>{', '.join(fridge)}</холодильник>\n"
            f"<пожелание>{wish}</пожелание>")

    try:
        completion = client.chat.completions.parse(
            model=model,
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": data},
            ],
            response_format=Recipe,
            max_completion_tokens=LIMIT,
            reasoning_effort=effort,
        )
    except openai.APIConnectionError:
        print("Нет связи с сервером")
        return log(model, data, "no_connection", started)
    except openai.APIStatusError as error:
        print("Ошибка API:", error.message)
        return log(model, data, f"error_{error.status_code}", started)
    except openai.LengthFinishReasonError as error:
        print("Ответ обрезан на лимите токенов")
        return log(model, data, "length", started, error.completion)
    message = completion.choices[0].message
    if message.refusal:
        print("Модель отказалась:", message.refusal)
        return log(model, data, "refusal", started, completion)
    recipe = message.parsed
    if recipe.status != "ok":
        print("Готовить не из чего:", recipe.reason)
        return log(model, data, recipe.status, started, completion)

    # TODO задача 2: guardrail на выходе.
    # problem = check_output(recipe); если не пустой: напечатать "Проверка ответа:" и причину,
    # вернуть log(model, data, "invalid", started, completion).

    return log(model, data, "ok", started, completion)

if __name__ == "__main__":
    client = OpenAI()

    query = sys.argv[1]

    result = keyword_search.search(query)


    # TODO: build the keyword search
    # TODO: parse query with argparse
    # recommend(client, MODEL, query)
