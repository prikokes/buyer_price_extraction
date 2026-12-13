import re


NUMBER = re.compile(r"(?<!\d)(?:\d{1,3}(?:[ \u00a0.,’']\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d+)?)")
UNIT = re.compile(
    r'\s*(?:тысяч[аиу]?|тыс\.?|тыщ[аиу]?|т\.?\s*р\.?|тр\.?|т\.?|'
    r'миллион[а-я]*|млн\.?|мил\.?|мл\.?|лям[а-я]*|[кk]|руб(?:лей|ля)?\.?|'
    r'р\.?|₽|\$|€|доллар[а-я]*|евро)', re.I)
WORDS = re.compile(
    r'(?<![а-яё])(?:полмиллиона|полляма|полторы|полтора|тысяч[аиу]?|миллион[а-я]*|лям[а-я]*|'
    r'од(?:ин|на|ну|ного)|дв(?:а|е|ух|ести|ести)|тр(?:и|ех|ёх|иста|ехсот|ёхсот)|'
    r'четыр(?:е|еста|ех|ёх)|пят(?:ь|ьдесят|ьсот|надцать)|шест(?:ь|ьдесят|ьсот|надцать)|'
    r'сем(?:ь|ьдесят|ьсот|надцать)|восем(?:ь|ьдесят|ьсот|надцать)|'
    r'девят(?:ь|ьсот|надцать)|девяносто|десять|одиннадцать|двенадцать|'
    r'тринадцать|четырнадцать|двадцать|тридцать|сорок|сто|сот[а-я]*)(?![а-яё])', re.I)


def price_spans(text):
    spans = set()
    for match in NUMBER.finditer(text):
        numbers = [(match.start(), match.end())]
        for start, end in numbers:
            spans.add((start, end))
            for _ in range(2):
                unit = UNIT.match(text, end)
                if not unit:
                    break
                end = unit.end()
                spans.add((start, end))
                if text[end - 1:end] == '.':
                    spans.add((start, end - 1))
                number = NUMBER.match(text, end + len(text[end:]) - len(text[end:].lstrip()))
                if number:
                    end = number.end()
                    spans.add((start, end))
    words = list(WORDS.finditer(text))
    for i, match in enumerate(words):
        spans.add(match.span())
        end = match.end()
        for following in words[i + 1:i + 5]:
            if text[end:following.start()].strip():
                break
            end = following.end()
            spans.add((match.start(), end))
        unit = UNIT.match(text, end)
        if unit:
            spans.add((match.start(), unit.end()))
    return sorted((a, b) for a, b in spans if a < b and text[a:b].strip() == text[a:b])
