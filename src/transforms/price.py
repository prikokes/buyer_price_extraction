import re
from .candidates import price_spans


PREFIX = re.compile(r"^(?:(?:ну|за|до|максимум)(?:\s+|(?=\d)))+",re.I)


def clean_price(text):
    return PREFIX.sub("",text.strip()).rstrip("?").rstrip()


def ground_price(answer, messages):
    answer = clean_price(answer.strip().strip('"`«»'))
    if not answer or answer.upper() == 'NONE' or not any(c.isalnum() for c in answer):
        return 'NONE'
    pattern = re.escape(answer)
    if answer[0].isdigit():
        pattern = r"(?<!\d)(?<!\d[ \u00a0.,’'])" + pattern
    if answer[-1].isdigit():
        pattern += r"(?!\d|[.,]\d|[ \u00a0’']\d{3})"
    if any(re.search(pattern, m['text']) for m in messages):
        return answer
    key = ''.join(answer.split()).casefold()
    matches = {m['text'][a:b] for m in messages for a, b in price_spans(m['text'])
               if ''.join(m['text'][a:b].split()).casefold() == key}
    return matches.pop() if len(matches) == 1 else 'NONE'
