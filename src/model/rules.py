import json
import re

PATTERN = re.compile('(?<![\\w#])\\d+(?:[ .,]\\d+)*(?:\\s*(?:тыс(?:яч[аиу]?)?\\.?|[кk]|руб(?:лей|ля)?\\.?|₽|т\\.р\\.))?', re.I)

OFFER = re.compile('забер|куплю|бюджет|предлага|готов|возьму|отдад|устроит|за\\s+\\d|максимум', re.I)

def extract_price(payload):
    candidates = []
    for m in json.loads(payload):
        if m['side'] or not OFFER.search(m['text']):
            continue
        for match in PATTERN.finditer(m['text']):
            text = match.group().strip()
            number = re.search('\\d+(?:[.,]\\d+)?', text).group().replace(',', '.')
            value = float(number) * (1000 if re.search('тыс|[кk]|т\\.р', text, re.I) else 1)
            candidates.append((value, text))
    return max(candidates, default=(0, 'NONE'))[1]
