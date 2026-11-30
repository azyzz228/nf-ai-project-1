from typing import Literal

from pydantic import BaseModel


class RefinedQuery(BaseModel):
    status: Literal["ok", "not_ok", "bad_input"]
    reason: str
    query: str
    why: str
