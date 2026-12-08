def validate_tokens(tokens, vocabulary):
    result = tuple(tokens)
    if not result or any(type(token) is not int or not 0 <= token < vocabulary for token in result):
        raise ValueError('expected a nonempty sequence of vocabulary token IDs')
    return result
