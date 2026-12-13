import json


def dialogue(payload, vertical):
    messages = json.loads(payload)
    return vertical + "\n" + "\n".join(
        ("Покупатель: " if not m["side"] else "Продавец: ") + m["text"]
        for m in messages
    )
