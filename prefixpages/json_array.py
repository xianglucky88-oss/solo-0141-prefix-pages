import json
from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Record:
    """One completed top-level element of the generated JSON array."""
    index: int
    raw: bytes
    value: Any


_WS = frozenset(b' \t\n\r')
_DIGIT = frozenset(b'0123456789')
_NUMBER = _DIGIT | frozenset(b'+-.eE')
_ALPHA = frozenset(b'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ')
_HEX = frozenset(b'0123456789abcdefABCDEF')
_ESCAPES = frozenset(b'"\\/bfnrt')
_OPENERS = {ord('{'): ord('}'), ord('['): ord(']')}
_ARRAY_OPEN = ord('[')
_ARRAY_CLOSE = ord(']')
_OBJECT_CLOSE = ord('}')
_QUOTE = ord('"')
_BACKSLASH = ord('\\')
_COMMA = ord(',')
_MINUS = ord('-')
_UNICODE = ord('u')
_TERMINAL = ('overflow', 'invalid')


class ArrayExtractor:
    """Lift completed records out of one JSON array as its bytes arrive.

    Bytes may arrive in any chunking: splits inside a UTF-8 character, a
    string escape, or a record deliver the same records in the same order
    and reach the same final state as feeding the whole text at once.
    """

    def __init__(self, max_record_bytes=None):
        if max_record_bytes is not None and (type(max_record_bytes) is not int or max_record_bytes < 1):
            raise ValueError('record byte limit must be a positive integer')
        self._max_record_bytes = max_record_bytes
        self._state = 'start'
        self._stack = []
        self._buffer = bytearray()
        self._hex_left = 0
        self.records = deque()
        self.extracted = 0

    @property
    def state(self):
        return self._state

    def feed(self, chunk):
        for byte in bytes(chunk):
            if self._state in _TERMINAL:
                break
            self._step(byte)

    def _step(self, byte):
        if self._state in _TERMINAL:
            return
        self._dispatch(byte)
        if (self._max_record_bytes is not None and self._state not in _TERMINAL
                and len(self._buffer) > self._max_record_bytes):
            self._fail('overflow')

    def _dispatch(self, byte):
        state = self._state
        if state == 'start':
            if byte in _WS:
                return
            self._state = 'head' if byte == _ARRAY_OPEN else 'invalid'
        elif state in ('head', 'element'):
            self._start_value(byte, allow_close=state == 'head')
        elif state == 'after_value':
            if byte in _WS:
                return
            if byte == _COMMA:
                self._state = 'element'
            elif byte == _ARRAY_CLOSE:
                self._state = 'end'
            else:
                self._state = 'invalid'
        elif state == 'container':
            self._container(byte)
        elif state == 'string':
            self._string(byte)
        elif state == 'escape':
            if byte in _ESCAPES:
                self._buffer.append(byte)
                self._state = 'string'
            elif byte == _UNICODE:
                self._buffer.append(byte)
                self._hex_left = 4
                self._state = 'unicode'
            else:
                self._state = 'invalid'
        elif state == 'unicode':
            if byte not in _HEX:
                self._state = 'invalid'
                return
            self._buffer.append(byte)
            self._hex_left -= 1
            if not self._hex_left:
                self._state = 'string'
        elif state in ('number', 'literal'):
            alphabet = _NUMBER if state == 'number' else _ALPHA
            if byte in alphabet:
                self._buffer.append(byte)
                return
            self._complete()
            self._step(byte)
        elif state == 'end':
            if byte not in _WS:
                self._state = 'invalid'

    def _start_value(self, byte, allow_close):
        if byte in _WS:
            return
        if allow_close and byte == _ARRAY_CLOSE:
            self._state = 'end'
            return
        if byte == _QUOTE:
            self._state = 'string'
        elif byte in _OPENERS:
            self._stack.append(_OPENERS[byte])
            self._state = 'container'
        elif byte == _MINUS or byte in _DIGIT:
            self._state = 'number'
        elif byte in _ALPHA:
            self._state = 'literal'
        else:
            self._state = 'invalid'
            return
        self._buffer.append(byte)

    def _container(self, byte):
        if byte == _QUOTE:
            self._buffer.append(byte)
            self._state = 'string'
        elif byte in _OPENERS:
            self._stack.append(_OPENERS[byte])
            self._buffer.append(byte)
        elif byte in (_OBJECT_CLOSE, _ARRAY_CLOSE):
            if not self._stack or byte != self._stack[-1]:
                self._state = 'invalid'
                return
            self._stack.pop()
            self._buffer.append(byte)
            if not self._stack:
                self._complete()
        else:
            self._buffer.append(byte)

    def _string(self, byte):
        if byte == _BACKSLASH:
            self._buffer.append(byte)
            self._state = 'escape'
        elif byte == _QUOTE:
            self._buffer.append(byte)
            if self._stack:
                self._state = 'container'
            else:
                self._complete()
        else:
            self._buffer.append(byte)

    def _complete(self):
        if self._max_record_bytes is not None and len(self._buffer) > self._max_record_bytes:
            self._fail('overflow')
            return
        raw = bytes(self._buffer)
        try:
            value = json.loads(raw)
        except (ValueError, RecursionError):
            self._fail('invalid')
            return
        self.records.append(Record(self.extracted, raw, value))
        self.extracted += 1
        self._buffer.clear()
        self._state = 'after_value'

    def _fail(self, state):
        self._buffer.clear()
        self._stack.clear()
        self._state = state
