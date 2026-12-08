from .projection import encode_token


def extend(model, tail, history):
    last_query = None
    for token in tail:
        last_query, entry = encode_token(model, token, len(history))
        history.append(entry)
    return last_query
