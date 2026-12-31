###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``WgradTask.compute()`` runs on the device of the stream the backward ran on, whatever device the calling thread
has current. CPU only: ``torch.cuda`` is replaced by a small model of per-thread current devices and per-device
streams, so the check does not need two GPUs (the 2-GPU test in ``test_deferred_wgrad.py`` does the real thing).
"""

import threading

import pytest
import torch

from primus_turbo.pytorch.core.deferred_wgrad import WgradTask


class _Stream:
    def __init__(self, device, log):
        self.device = device
        self._log = log

    def wait_stream(self, other):
        self._log.append(("wait_stream", self.device.index, other.device.index))


class _FakeCuda:
    """Current device per thread (a new thread starts on device 0, as in CUDA) and one fresh stream per query."""

    def __init__(self):
        self._local = threading.local()
        self.log = []

    @property
    def current(self):
        return getattr(self._local, "index", 0)

    def current_device(self):
        return self.current

    def current_stream(self, device=None):
        index = self.current if device is None else torch.device(device).index
        return _Stream(torch.device("cuda", index), self.log)

    def device(self, device):
        fake = self

        class _Guard:
            def __enter__(self):
                self.prev = fake.current
                fake._local.index = device if isinstance(device, int) else torch.device(device).index

            def __exit__(self, *exc):
                fake._local.index = self.prev

        return _Guard()


@pytest.fixture
def fake_cuda(monkeypatch):
    fake = _FakeCuda()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", fake.current_stream)
    monkeypatch.setattr(torch.cuda, "current_device", fake.current_device)
    monkeypatch.setattr(torch.cuda, "device", fake.device)
    return fake


def _task(fake, backward_device):
    """A task made on a thread whose current device is ``backward_device``; ``fn`` records where it runs."""
    seen = []
    fake._local.index = backward_device
    param = torch.nn.Parameter(torch.zeros(2, 2))
    task = WgradTask((param,), lambda x: seen.append(fake.current) or x * 2, (torch.ones(2, 2),), "t")
    fake._local.index = 0
    return task, seen


@pytest.mark.parametrize("backward_device", [0, 1])
def test_compute_from_a_fresh_thread_runs_on_the_backward_device(fake_cuda, backward_device):
    task, seen = _task(fake_cuda, backward_device)
    out = []
    thread = threading.Thread(target=lambda: out.append(task.compute()))  # a new thread starts on device 0
    thread.start()
    thread.join()
    assert seen == [backward_device]
    assert fake_cuda.log == [("wait_stream", backward_device, backward_device)]  # both streams on one device
    assert torch.equal(out[0][0], torch.full((2, 2), 2.0))


def test_compute_leaves_the_callers_current_device_as_it_was(fake_cuda):
    task, seen = _task(fake_cuda, 1)
    task.compute()
    assert seen == [1] and fake_cuda.current == 0


def test_compute_without_cuda_does_not_touch_it(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: pytest.fail("torch.cuda.device used without CUDA"))
    task = WgradTask((torch.nn.Parameter(torch.zeros(1)),), lambda x: x + 1, (torch.zeros(1),), "t")
    assert task.compute()[0].item() == 1.0


def test_compute_refuses_while_a_graph_is_captured_on_the_backward_device(fake_cuda, monkeypatch):
    capturing = {1}  # a capture runs on device 1, where the backward ran
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: fake_cuda.current in capturing)
    task, seen = _task(fake_cuda, 1)
    with pytest.raises(RuntimeError, match="CUDA graph"):
        task.compute()  # from device 0: the stream the dW would run on is the one on device 1
    assert seen == [] and fake_cuda.current == 0, "a refused compute ran the GEMM or left the device switched"
    capturing.clear()
    assert torch.equal(task.compute()[0], torch.full((2, 2), 2.0)), "the refusal used the task up"
    assert seen == [1]


def test_a_capture_on_another_device_does_not_stop_compute(fake_cuda, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: fake_cuda.current == 0)
    task, seen = _task(fake_cuda, 1)  # the calling thread is on device 0, which is capturing; the task is not
    assert torch.equal(task.compute()[0], torch.full((2, 2), 2.0))
    assert seen == [1]
