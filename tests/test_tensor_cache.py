# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
import random
import sys
import threading

import pytest

from flash_qla.utils import tensor_cache

NUM_THREADS = 8
CALLS_PER_THREAD = 5000


@pytest.mark.gpu
def test_tensor_cache_survives_concurrent_callers():
    """Threads sharing one cached function leave its bookkeeping consistent: the
    cache holds as many entries as it counts, and no more than its size."""

    @tensor_cache
    def square(x):
        return x * x

    errors = []

    def worker(seed):
        rng = random.Random(seed)
        try:
            for _ in range(CALLS_PER_THREAD):
                x = rng.randrange(16)
                assert square(x) == x * x
        except BaseException as error:  # noqa: BLE001 - reported by the main thread
            errors.append(error)

    switch_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(NUM_THREADS)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(switch_interval)

    assert not errors, errors
    state = dict(zip(
        square.__code__.co_freevars,
        (cell.cell_contents for cell in square.__closure__),
    ))
    assert len(state["cache_entries"]) == state["dynamic_cache_size"]
    assert state["dynamic_cache_size"] <= state["cache_size"]
