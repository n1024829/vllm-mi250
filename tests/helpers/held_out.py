



import json
import re


def correct(text, expected):
    if isinstance(expected, str):
        return bool(re.search(rf"\b{re.escape(expected)}\b", text))
    try:
        return json.loads(text) == expected
    except ValueError:
        return False
