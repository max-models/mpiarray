"""Move a block-split array from one layout to another, again and again.

`DistributedArray.redistribute` finds the parts every rank sends and receives at
each call. A `RedistributePlan` finds them once, keeps its send and receive buffers,
and then moves an array between the same two layouts with one pack, one
``Alltoallv`` and one unpack: what the transposes of a distributed FFT need, which
move a block to a pencil and back at every solve.

```python
plan = mpa.RedistributePlan(blocks, pencils, dtype=complex)
pencil = plan.execute(block)          # this rank's block in ``pencils``
back = plan.reverse().execute(pencil)
```

The arrays are the ranks' own blocks without halos, as NumPy or CuPy arrays (a
`DistributedArray`'s ``local``); the layouts' halos are ignored.
"""

from __future__ import annotations

import math
from typing import Any

import cunumpy as xp
import numpy as np
import scope_profiler as sp

from mpiarray._exchange import overlap, target_ranks
from mpiarray._mpi import check_collective
from mpiarray._profiling import PROFILE_TAGS
from mpiarray.layout import Layout


def _slices(part: tuple, box: tuple) -> tuple[slice, ...]:
    """The slices of ``part`` (global indices) in an array covering ``box``."""
    return tuple(
        slice(p0 - b0, p1 - b0) for (p0, p1), (b0, _) in zip(part, box, strict=True)
    )


def _shape(box: tuple) -> tuple[int, ...]:
    """The extents of a box."""
    return tuple(end - start for start, end in box)


class RedistributePlan:
    """Move a rank's block from ``source`` to ``target``, with buffers kept between calls.

    Collective over ``source.comm`` at construction and at every `execute`. The two
    layouts have the same shape and processes (a renumbered communicator, such as a
    Cartesian one, is fine); ``dtype`` is the type of the arrays it moves. A rank's
    part of its own block stays on it without a message.

    Args:
        source: The layout of the arrays given to `execute`.
        target: The layout of the arrays it returns.
        dtype: The element type.

    Raises:
        ValueError: If the layouts have different shapes or processes.
    """

    def __init__(self, source: Layout, target: Layout, dtype: Any = float) -> None:
        """Find the parts every rank sends and receives, and allocate the buffers."""
        if tuple(source.shape) != tuple(target.shape):
            raise ValueError(
                f"cannot redistribute shape {source.shape} to {target.shape}"
            )
        try:
            ranks = target_ranks(source.comm, target.comm)
        except ValueError:
            raise ValueError("cannot redistribute to another communicator") from None
        self.source = source
        self.target = target
        self.dtype = np.dtype(dtype)
        self._comm = source.comm
        size = source.comm.Get_size()
        self._size = size
        rank = source.comm.Get_rank()
        mine = source.index_bounds
        own = target.index_bounds_of(ranks[rank])
        self._source_shape = tuple(end - start for start, end in mine)
        self._target_shape = tuple(end - start for start, end in own)
        # per peer (in source.comm's numbering): what goes out and what comes in
        self._sends: list[tuple[int, tuple[slice, ...], tuple[int, ...]]] = []
        self._receives: list[tuple[int, tuple[slice, ...], tuple[int, ...]]] = []
        self._own: tuple[tuple[slice, ...], tuple[slice, ...]] | None = None
        send_counts, receive_counts = [0] * size, [0] * size
        for peer in range(size):
            out = overlap(mine, target.index_bounds_of(ranks[peer]))
            into = overlap(source.index_bounds_of(peer), own)
            if peer == rank:
                if out is not None:
                    self._own = (_slices(out, mine), _slices(out, own))
                continue
            if out is not None:
                send_counts[peer] = math.prod(e - s for s, e in out)
                self._sends.append((peer, _slices(out, mine), _shape(out)))
            if into is not None:
                receive_counts[peer] = math.prod(e - s for s, e in into)
                self._receives.append((peer, _slices(into, own), _shape(into)))
        self._send_counts = send_counts
        self._receive_counts = receive_counts
        self._send_offsets = [sum(send_counts[:r]) for r in range(size)]
        self._receive_offsets = [sum(receive_counts[:r]) for r in range(size)]
        self._send = xp.empty(sum(send_counts), dtype=self.dtype)
        self._receive = xp.empty(sum(receive_counts), dtype=self.dtype)
        # one collective: does any rank send to another?
        self._messages = bool(
            source.comm.allreduce(int(bool(self._sends or self._receives)))
            if size > 1
            else 0
        )

    @property
    def target_shape(self) -> tuple[int, ...]:
        """The shape of this rank's block in the target layout."""
        return self._target_shape

    def reverse(self) -> RedistributePlan:
        """The plan that moves the target layout's blocks back. Collective."""
        return RedistributePlan(self.target, self.source, self.dtype)

    @sp.profile("mpiarray.redistribute_plan", tags=PROFILE_TAGS)
    def execute(self, block: Any, out: Any | None = None) -> Any:
        """This rank's block in the target layout, from its ``block`` in the source. Collective.

        Args:
            block: This rank's block in the source layout, without halos.
            out: Where to write the result (this rank's target block); default: a
                new array.

        Returns:
            ``out``, or a new array without it.

        Raises:
            ValueError: If ``block`` or ``out`` has the wrong shape.
        """
        if tuple(block.shape) != self._source_shape:
            raise ValueError(
                f"expected a block of shape {self._source_shape}, got {block.shape}"
            )
        module = xp.get_array_module(block)
        result: Any = (
            module.empty(self._target_shape, dtype=self.dtype) if out is None else out
        )
        if tuple(result.shape) != self._target_shape:
            raise ValueError(
                f"expected out of shape {self._target_shape}, got {result.shape}"
            )
        if self._messages:
            send = self._send
            for peer, where, shape in self._sends:
                offset = self._send_offsets[peer]
                count = self._send_counts[peer]
                send[offset : offset + count].reshape(shape)[...] = block[where]
            check_collective(self._comm, "RedistributePlan.execute")
            receiving = xp.mpi.mpi_buffer(self._receive, send=False, recv=True)
            with xp.mpi.mpi_buffer(send) as sendbuf, receiving as recvbuf:
                self._comm.Alltoallv(
                    [sendbuf, (self._send_counts, self._send_offsets)],
                    [recvbuf, (self._receive_counts, self._receive_offsets)],
                )
        if self._own is not None:
            source_part, target_part = self._own
            result[target_part] = block[source_part]
        if self._messages:
            receive = self._receive
            for peer, where, shape in self._receives:
                offset = self._receive_offsets[peer]
                count = self._receive_counts[peer]
                result[where] = receive[offset : offset + count].reshape(shape)
        return result
