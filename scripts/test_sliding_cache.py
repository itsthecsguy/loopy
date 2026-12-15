"""Check the MLX cache mapping against a scalar, unbounded KV history."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "inkling2_base_mlx"))
from sliding_cache import MAX_BLOCK, prefill_keys, ring_capacity  # noqa: E402


class SlidingCacheTest(unittest.TestCase):
    def test_prefill_before_during_and_after_wrap(self):
        for window, context in [(1024, 4096), (1024, 1100), (1024, 80), (7, 1200)]:
            cap = ring_capacity(window, context)
            for step in (1, 4, 127, MAX_BLOCK):
                ring = [None] * cap
                for offset in range(0, context, step):
                    end = min(offset + step, context)
                    for p in range(offset, end):
                        ring[p % cap] = p
                    keys = prefill_keys(offset, end - offset, window, cap)
                    view = ring[keys] if isinstance(keys, slice) else [ring[p % cap] for p in keys]
                    self.assertEqual(view, list(range(max(0, offset - window + 1), end)))

    def test_verify_then_partial_commit(self):
        window = 1024
        cap = ring_capacity(window, 8192)
        for offset in (900, 1024, cap - 2, 2 * cap, 3 * cap + 9):
            for length in (1, 4, 16, MAX_BLOCK):
                ring = [None] * cap
                for p in range(offset + length):
                    ring[p % cap] = p
                for p in range(offset, offset + length):
                    expected = range(max(0, p - window + 1), p + 1)
                    self.assertEqual([ring[i % cap] for i in expected], list(expected))
                for accepted in (0, 1, length // 2, length):
                    # The correction overwrites the first uncommitted key.
                    p = offset + accepted
                    updated = ring.copy()
                    updated[p % cap] = -1
                    past = list(range(max(0, p - window + 1), p))
                    self.assertEqual([updated[i % cap] for i in past + [p]], past + [-1])

    def test_reject_insufficient_capacity(self):
        with self.assertRaises(ValueError):
            prefill_keys(1024, 4, 1024, 1024)
        with self.assertRaises(ValueError):
            ring_capacity(1024, 0)


if __name__ == "__main__":
    unittest.main()
