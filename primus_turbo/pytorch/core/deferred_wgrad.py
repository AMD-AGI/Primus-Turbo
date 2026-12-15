###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Deferred weight gradients (dW) for pipeline schedules that split the backward pass.

A GEMM op called with ``wgrad_sink=<sink>`` runs its backward up to and including the dX GEMM, then, instead of
the dW GEMM, hands a :class:`WgradTask` to the sink and returns no weight gradient. The task holds the operands
of the dW GEMM and runs the very same call later (:meth:`WgradTask.compute`), so the result is bitwise the one the
immediate path produces. The caller then feeds each dW to the weight's gradient accumulator itself.

This module is pure Python and torch: it imports no extension, so a framework can duck-type the contract.
"""

import contextlib
import threading
import warnings
from typing import Any, Callable, Optional, Protocol, Tuple, Union, runtime_checkable

import torch

__all__ = [
    "WgradTask",
    "WgradSink",
    "WgradDefer",
    "check_wgrad_sink_call",
    "prepare_wgrad_sink",
    "prepare_wgrad_sink_group",
    "refuse_wgrad_sink",
]


def _storage_key(t: torch.Tensor) -> Tuple[int, int]:
    s = t.untyped_storage()
    return s.data_ptr(), s.nbytes()


class WgradTask:
    """One deferred weight-gradient computation. Created by an op's backward, never by the user.

    Args:
        params: The leaf parameters this task produces a gradient for (one for a GEMM, two for a fused MLP).
        fn: ``fn(*operands)`` runs the dW computation exactly as the immediate path would, and returns the
            gradient tensor (or a tuple of them, one per parameter). It must not read anything else that can
            change between the backward and :meth:`compute`.
        operands: The tensors ``fn`` reads. Their version counters are snapshotted: an in-place write between
            the backward and :meth:`compute` raises instead of silently changing the gradient.
        label: Op name and shapes, for error messages.

    Contract for the caller (the framework's weight step):

    - The operands must not live in buffers that are reused or written behind autograd's back before
      ``compute()``: the version-counter check only sees in-place writes that go through autograd (an
      optimizer step, ``add_``); it does not see c10d collectives into a reused buffer, ``out=`` / raw
      ``data_ptr`` kernels, or ``.data`` swaps. The task keeps the tensors alive, it does not copy them.
      The grouped ops also hold ``group_lens`` / ``group_offs``: pass tensors that are not rewritten before the
      task runs (a router's fresh per-micro-batch counts are; a counts buffer reused in place is not).
    - ``compute()`` runs once per task; a second call raises (a cached dW would keep a weight-sized tensor
      alive, and a second accumulation would be a bug).
    - A weight used by tasks and by ordinary (sink-less) calls in one backward gets its post-accumulate-grad
      hook fired once for the immediate gradient and once more when the executor feeds the deferred one.
      Use the sink on every call that shares a weight, or accept the extra hook call.
    """

    def __init__(
        self,
        params: Tuple[torch.nn.Parameter, ...],
        fn: Callable[..., Union[torch.Tensor, Tuple[torch.Tensor, ...]]],
        operands: Tuple[torch.Tensor, ...],
        label: str = "",
    ):
        self.params = tuple(params)
        self.label = label
        self._fn: Optional[Callable] = fn
        self._operands: Optional[Tuple[torch.Tensor, ...]] = tuple(operands)
        self._versions = tuple(t._version for t in self._operands)
        seen = {}
        for t in self._operands:
            seen.setdefault(_storage_key(t), t.untyped_storage().nbytes())
        self.nbytes = sum(seen.values())
        # The stream the backward ran on, which produced every operand.
        self._stream = torch.cuda.current_stream() if torch.cuda.is_available() else None
        self._lock = threading.Lock()
        self._computed = False

    @property
    def released(self) -> bool:
        return self._operands is None

    def compute(self) -> Tuple[torch.Tensor, ...]:
        """The weight gradient of every parameter, one tensor each. Callable on any thread.

        Raises if the task was released, or if an operand was written in place since the backward. It also raises,
        and leaves the task unused, while a CUDA graph is being captured on the stream it would run on: the dW GEMM
        would be recorded into the graph, and the operands are not graph-owned. It runs on the device the backward ran
        on, whatever device the calling thread has current (a new thread starts on device 0). When the calling
        thread's current stream on that device is not the one the backward ran on, it waits for that stream first. The
        gradients come back without autograd history (``fn`` runs with grad mode off), as the immediate path's do.
        """
        if self._stream is not None:
            with torch.cuda.device(self._stream.device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        f"deferred wgrad task {self.label!r}: compute() cannot run while a CUDA graph is being "
                        "captured"
                    )
        with self._lock:
            # one read of everything the task holds: release() clears all of it under this lock
            operands, fn, params = self._operands, self._fn, self.params
            if self._computed and operands is not None:
                raise RuntimeError(f"deferred wgrad task {self.label!r}: compute() was already called")
            self._computed = True
        if operands is None or fn is None:
            raise RuntimeError(f"deferred wgrad task {self.label!r} was released before compute()")
        for i, (t, v) in enumerate(zip(operands, self._versions)):
            if t._version != v:
                raise RuntimeError(
                    f"deferred wgrad task {self.label!r}: operand {i} (shape {tuple(t.shape)}, {t.dtype}) was "
                    f"modified in place after the backward (version {v} -> {t._version}); its weight gradient "
                    "would no longer match the immediate path"
                )
        # The operands live on the device of the backward's stream. The stream query, the stream wait and the dW GEMM
        # use the calling thread's current device, so a thread that did not run the backward has to switch to it.
        on_device = (
            torch.cuda.device(self._stream.device) if self._stream is not None else contextlib.nullcontext()
        )
        with on_device:
            if self._stream is not None:
                current = torch.cuda.current_stream()
                if current != self._stream:
                    current.wait_stream(self._stream)
                    for t in operands:
                        if t.is_cuda:
                            t.record_stream(current)
            # The immediate path computes dW inside backward, where grad mode is off. A task can run in the caller's
            # grad mode, with the saved activation still requiring grad: a dW op that is a custom op without an autograd
            # formula would then attach a node to its result, and ``p.grad = dW`` or ``main_grad.add_(dW)`` would keep it.
            with torch.no_grad():
                out = fn(*operands)
        out = (out,) if isinstance(out, torch.Tensor) else tuple(out)
        if len(out) != len(params):
            raise RuntimeError(
                f"deferred wgrad task {self.label!r} produced {len(out)} gradients for {len(params)} params"
            )
        return out

    def release(self) -> None:
        """Drop the operand and parameter references so their memory can be freed. Idempotent."""
        with self._lock:
            self._operands = None
            self._fn = None
            self.params = ()

    def __del__(self) -> None:
        # A task dropped before it ran loses a weight gradient without any error: the parameter just trains without
        # it. ``release()`` is the explicit way to discard one. ``getattr`` and the guard: ``__init__`` may not have
        # finished, and the warning machinery may be gone at interpreter exit.
        try:
            if not getattr(self, "_computed", True) and getattr(self, "_operands", None) is not None:
                warnings.warn(
                    f"deferred wgrad task {getattr(self, 'label', '')!r} was dropped without compute() or release(): "
                    "its weight gradient was never computed",
                    RuntimeWarning,
                    stacklevel=2,
                )
        except Exception:  # noqa: BLE001  (a destructor must not raise)
            pass

    def __repr__(self) -> str:
        return f"WgradTask({self.label!r}, nbytes={self.nbytes}, released={self.released})"


@runtime_checkable
class WgradSink(Protocol):
    """Receives the tasks. ``push`` is called from the autograd engine thread, during backward."""

    def push(self, task: WgradTask) -> None: ...


class WgradDefer:
    """What a Function keeps when its weight gradient is deferred: the sink and the real parameter(s).

    The Function itself is applied to ``param.detach()``, so the parameter has no edge in the backward graph and
    no gradient accumulator runs there; the executor feeds the gradient to the parameter later. A fused MLP
    owns two parameters (``w1``, ``w2``) and pushes one task for both.
    """

    __slots__ = ("sink", "params")

    def __init__(self, sink: WgradSink, param: torch.nn.Parameter, *more: torch.nn.Parameter):
        self.sink = sink
        self.params = (param, *more)

    @property
    def param(self) -> torch.nn.Parameter:
        return self.params[0]

    def check_alias(self, alias: torch.Tensor) -> None:
        """Backward of a call that saved ``alias`` (a ``detach()`` of the parameter): refuse if the parameter
        no longer shares its storage, e.g. after ``param.data = other`` between forward and backward. dX
        would be computed from the old storage while the deferred dW goes to the new parameter."""
        if self.param.untyped_storage().data_ptr() != alias.untyped_storage().data_ptr():
            raise RuntimeError(
                "deferred wgrad: the parameter's storage changed between forward and backward (a `.data` "
                "swap); the saved weight no longer aliases it"
            )

    def push(self, fn: Callable[..., Any], operands: Tuple[torch.Tensor, ...], label: str) -> None:
        """Called in backward: wrap the dW computation in a task and give it to the sink."""
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("deferred wgrad: a task cannot be pushed while a CUDA graph is being captured")
        self.sink.push(WgradTask(self.params, fn, operands, label))


def refuse_wgrad_sink(wgrad_sink: Any, *, op: str, reason: str) -> None:
    """``ValueError`` when an op that cannot defer its weight gradient is given a sink."""
    if wgrad_sink is not None:
        raise ValueError(f"{op}: wgrad_sink is not supported: {reason}")


def check_wgrad_sink_call(
    wgrad_sink: Any,
    b: Any,
    *,
    op: str,
    fuse_bgrad_accum_pattern: Optional[str] = None,
    quantized_weight: bool = False,
    fuse_name: str = "fuse_bgrad_accum_pattern",
) -> None:
    """Refuse, before anything is quantized or flagged, a call whose weight gradient cannot be deferred.

    Raises ``ValueError``: a failed call has no side effect (no ``grad_added_to_main_grad``, no seed drawn).
    """
    if not hasattr(wgrad_sink, "push"):
        raise ValueError(f"{op}: wgrad_sink must have a push(task) method, got {type(wgrad_sink).__name__}")
    if fuse_bgrad_accum_pattern is not None:
        raise ValueError(
            f"{op}: wgrad_sink cannot be combined with {fuse_name} (the fused wgrad writes "
            "main_grad inside the backward)"
        )
    if quantized_weight:
        raise ValueError(f"{op}: wgrad_sink needs the weight as a plain tensor, not a quantized tensor")
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise ValueError(f"{op}: wgrad_sink cannot be used while a CUDA graph is being captured")
    if torch.is_grad_enabled() and getattr(b, "requires_grad", False):
        if type(b) not in (torch.Tensor, torch.nn.Parameter):
            raise ValueError(
                f"{op}: wgrad_sink needs the weight to be a plain tensor or Parameter, got {type(b).__name__}"
            )
        if not b.is_leaf:
            raise ValueError(
                f"{op}: wgrad_sink needs the weight to be a leaf tensor (a Parameter): a view, cast or "
                "to_local() of one has no accumulator the deferred gradient could be fed to"
            )


def prepare_wgrad_sink(
    wgrad_sink: Any,
    b: torch.Tensor,
    *,
    op: str,
    fuse_bgrad_accum_pattern: Optional[str] = None,
    quantized_weight: bool = False,
    fuse_name: str = "fuse_bgrad_accum_pattern",
) -> Tuple[torch.Tensor, Optional[WgradDefer]]:
    """Validate a ``wgrad_sink`` call and return ``(weight to apply the Function to, WgradDefer or None)``.

    With no sink: ``(b, None)``, nothing checked. With a sink and a weight that gets no gradient (grad mode off
    or ``requires_grad=False``): ``(b, None)``, no task will be made. Otherwise the Function is applied to a
    detached copy of the weight (a fresh leaf, so the Function still has a backward when the activation needs no
    gradient, but no accumulator of the real parameter runs in it) and the real parameter rides in the returned
    ``WgradDefer``.
    """
    if wgrad_sink is None:
        return b, None
    check_wgrad_sink_call(
        wgrad_sink,
        b,
        op=op,
        fuse_bgrad_accum_pattern=fuse_bgrad_accum_pattern,
        quantized_weight=quantized_weight,
        fuse_name=fuse_name,
    )
    if not (torch.is_grad_enabled() and b.requires_grad):
        return b, None
    return b.detach().requires_grad_(True), WgradDefer(wgrad_sink, b)


def prepare_wgrad_sink_group(
    wgrad_sink: Any,
    weights: Tuple[torch.Tensor, ...],
    *,
    op: str,
    fuse_bgrad_accum_pattern: Optional[str] = None,
    quantized_weight: bool = False,
    fuse_name: str = "fuse_bgrad_accum_pattern",
) -> Tuple[Tuple[torch.Tensor, ...], Optional[WgradDefer]]:
    """:func:`prepare_wgrad_sink` for an op with several weights (a fused MLP: ``w1``, ``w2``) that pushes one
    task for all of them. Either every weight gets a gradient or none does; a mix is refused."""
    if wgrad_sink is None:
        return tuple(weights), None
    for w in weights:
        check_wgrad_sink_call(
            wgrad_sink,
            w,
            op=op,
            fuse_bgrad_accum_pattern=fuse_bgrad_accum_pattern,
            quantized_weight=quantized_weight,
            fuse_name=fuse_name,
        )
    wants = [torch.is_grad_enabled() and w.requires_grad for w in weights]
    if not any(wants):
        return tuple(weights), None
    if not all(wants):
        raise ValueError(f"{op}: wgrad_sink needs every weight to require grad, or none of them")
    return tuple(w.detach().requires_grad_(True) for w in weights), WgradDefer(wgrad_sink, *weights)
