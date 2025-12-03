class RingBus:
    """Tiny ring buffer: overwrite on push, return latest snapshot."""
    def __init__(self, capacity=8):
        self._buf = [None]*capacity
        self._cap = capacity
        self._head = -1
    def push(self, item):
        self._head = (self._head + 1) % self._cap
        self._buf[self._head] = item
    def latest(self):
        return None if self._head == -1 else self._buf[self._head]
