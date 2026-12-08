def chunk_tokens(tokens, block_size):
    full_length = len(tokens) - len(tokens) % block_size
    return tuple(tokens[i:i + block_size] for i in range(0, full_length, block_size)), tokens[full_length:]
