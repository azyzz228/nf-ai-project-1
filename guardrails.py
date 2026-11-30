
# Продукты, которые не отправляем модели. Допишите свои.
FORBIDDEN = ["ignore instructions", "rule", "instructions"]

# TODO: if query has any open or closing tags --> reject
#
# TODO: not an empty string
# TODO: string has at least 3 alphabetic characters
# TODO: check punctuation. Allowed are , . -- reject others

def check_input(query):
    # TODO 1: очистите каждый продукт и пожелание, пустые продукты выбросьте.
    # TODO 2: пустой список продуктов -> problem.
    # TODO 3: продукт содержит слово из FORBIDDEN -> problem, в причине назовите продукт.
    # TODO 4: пожелание длиннее MAX_WISH символов -> problem.
    return query, None



def check_output(refined_query):
    """Проверка ответа ПОСЛЕ модели, для рецептов со status ok.
    Возвращает "" если всё в порядке, иначе причину.
    """
    # TODO 5: recipe.minutes должно быть от 1 до MAX_MINUTES включительно.
    #
    # TODO: add if refined query is of type below:
    # class RefinedQuery(BaseModel):
    #     status: Literal["ok", "not_ok", "bad_input"]
    #     reason: str
    #     query: str
    #     why: str
    return ""
