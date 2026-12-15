"""Position arithmetic shared by the MLX runner and host-only tests."""

MAX_BLOCK = 256


def ring_capacity(window: int, max_ctx: int) -> int:
    if window <= 0 or max_ctx <= 0:
        raise ValueError("window and max_ctx must be positive")
    # A block writes every key before its first query is evaluated. Keep the
    # preceding window - 1 keys live, including across speculative rollback.
    return min(max_ctx, window - 1 + MAX_BLOCK)


def prefill_keys(offset: int, length: int, window: int, capacity: int) -> slice | range:
    """Return a contiguous slice or the absolute positions for a wrapped gather."""
    start = max(0, offset - window + 1)
    count = offset + length - start
    if count > capacity:
        raise ValueError("prefill block would overwrite live keys")
    first = start % capacity
    if first + count <= capacity:
        return slice(first, first + count)
    return range(start, offset + length)
