from typing import Literal

from pydantic import BaseModel


class RefinedQuery(BaseModel):
    status: Literal["ok", "not_ok", "bad_input"]
    reason: str
    query: str
    why: str


class FilmPick(BaseModel):
    film_id: str
    why: str


class PickResult(BaseModel):
    status: Literal["ok", "no_match"]
    reason: str
    picks: list[FilmPick]
