###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Configurable MI455X V2 BF16 forward benchmark."""

import hashlib
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Literal

import torch
import torch.distributed as dist
from build import CASES, EXPERIMENTS

import primus_turbo.common.envs as envs
import primus_turbo.pytorch as pt
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.deep_ep import Buffer, V2SdmaConfig
from primus_turbo.pytorch.kernels.moe.moe_dispatch_combine_impl import TurboEPBackend

Engine = Literal["tdm", "sdma"]


@dataclass(frozen=True)
class V2Config:
    dispatch_fused: bool = False
    dispatch_transport: Engine = "tdm"
    combine_fused: bool = False
    combine_transport: Engine = "tdm"
    num_cu: int = 64
    return_tuning: Literal["normal", "tile1", "tile4", "routed"] = "normal"

    schedule: str | None = None

    def __post_init__(self):
        if self.schedule is not None:
            if self.schedule not in EXPERIMENTS:
                raise ValueError("Unknown benchmark schedule")
            expected = "tdm" if EXPERIMENTS[self.schedule].get("PEER_TDM") else "sdma"
            if (
                not self.dispatch_fused
                or not self.combine_fused
                or self.combine_transport != "tdm"
                or self.dispatch_transport != expected
                or self.return_tuning != "tile4"
            ):
                raise ValueError("Incompatible fused schedule")
        if self.return_tuning not in ("normal", "tile1", "tile4", "routed"):
            raise ValueError("Unknown return kernel")
        if (
            self.schedule is None
            and self.return_tuning != "normal"
            and (not self.combine_fused or (self.dispatch_fused and self.dispatch_transport != "sdma"))
        ):
            raise ValueError("The tuned kernels need fused combine and a compatible sender")
        for flag in (self.dispatch_fused, self.combine_fused):
            if type(flag) is not bool:
                raise TypeError("Fusion switches must be bool")
        for engine in (self.dispatch_transport, self.combine_transport):
            if engine not in ("tdm", "sdma"):
                raise ValueError("Transport must be tdm or sdma")
        if self.num_cu not in (32, 64, 96, 128, 160, 192, 224, 256):
            raise ValueError("Use a supported CU budget")


def default_config(world, tokens, hidden, experts=256, topk=8, *, concurrent=False):
    """Return the measured preset when available, else the ordinary V2 baseline."""
    import json
    from pathlib import Path

    path = Path(__file__).resolve().with_name("profiles.json")
    if path.is_file():
        key = f"{world}/{tokens}/{hidden}/{experts}/{topk}"
        entry = json.loads(path.read_text())["profiles"].get(key)
        if entry:
            return V2Config(**entry["joint" if concurrent else "solo"])
    return V2Config()


class _NativeV2(Buffer):
    """Instance-specific launch budget. Do not change Buffer.num_sms process-wide."""

    def __init__(self, group, size, sel, num_cu):
        self._dispatch_cfg = Buffer.get_dispatch_config(group.size(), "v2")
        self._combine_cfg = Buffer.get_combine_config(group.size(), "v2")
        self._dispatch_cfg.num_sms = self._combine_cfg.num_sms = num_cu
        super().__init__(group, size, intranode_backend="v2", v2_sdma=sel)

    def get_dispatch_config(self, *args):
        return self._dispatch_cfg

    def get_combine_config(self, *args):
        return self._combine_cfg


class Dispatcher:
    """One outstanding route; all ranks must use equal shapes and call order.
    The native CU budget only applies to non-fused directions.
    Pass legal in-range distinct top-8 indices on every rank; the call assumes
    valid routing input. Do not submit malformed indices to the native kernels.

    Inputs: contiguous BF16 [T,H], dense FP32 [T,E], unique int64 indices [T,8].
    token_dispatch returns expert rows, CPU counts and FP32 route weights.
    Apply the weights once in the experts before token_combine. Forward only.
    """

    def __init__(self, group, tokens, hidden=7168, config=None, *, concurrent=False, variant=None):
        # Resolve local prerequisites before opening any IPC memory. A rank
        # with a missing profile or binary still takes part in the agreement.
        n = group.size()
        self.closed = False
        self.module = None
        try:
            cfg = config if config is not None else default_config(n, tokens, hidden, concurrent=concurrent)
            self.module, fingerprint = self._resolve(cfg, variant)
            status = (None, tokens, hidden, cfg, variant, fingerprint)
        except Exception as exc:
            status = (f"{type(exc).__name__}: {exc}",)
        settings = [None] * n
        dist.all_gather_object(settings, status, group=group)
        errors = [(r, item[0]) for r, item in enumerate(settings) if item[0]]
        if errors:
            raise RuntimeError(f"V2 setup failed on ranks {errors}")
        if len(set(settings)) != 1:
            raise ValueError("Ranks disagree on shape, configuration or V2 binary")
        if n not in (2, 4) or type(tokens) is not int or not 1 <= tokens <= 8192 or hidden != 7168:
            raise ValueError("This experiment supports EP2/4, 1..8192 equal tokens and hidden=7168")
        self.cfg, self.group, self.tokens, self.hidden = cfg, group, tokens, hidden
        self.stream = torch.cuda.current_stream()
        self.device = self.stream.device
        self.n = n
        self.experts = 256
        self.local = self.experts // n
        self.layout = self.backend = None
        self.busy = False
        self.shape = None
        if not (cfg.dispatch_fused and cfg.combine_fused):
            sel = V2SdmaConfig(
                1024 if not cfg.combine_fused and cfg.combine_transport == "sdma" else 0,
                512 if not cfg.dispatch_fused and cfg.dispatch_transport == "sdma" else 0,
            )
            size = Buffer.get_token_buffer_size_hint(tokens, hidden * 2, n, 8, backend="v2")
            self.backend = TurboEPBackend()
            self.backend._buffer = _NativeV2(group, size, sel, cfg.num_cu)
            rt = self.backend._buffer.intranode_runtime
            if tuple(rt.sdma_config) != tuple(sel) or not rt.force_current_stream:
                raise RuntimeError("Native V2 path or stream did not match the request")
        if cfg.dispatch_fused or cfg.combine_fused:
            from primus_turbo.pytorch.deep_ep.v2_expert import _ExpertLayout

            class Layout(_ExpertLayout):
                def _native_module(self, x):
                    return self.native

            z = self.layout = Layout(group, self.experts, tokens)
            z.native = self.module
            z.training = False
            z._open(torch.empty((0, hidden), device=self.device, dtype=torch.bfloat16))
            z.dims = torch.Size((tokens, hidden))
        if cfg.dispatch_fused and not cfg.combine_fused:

            def alloc(*shape):
                return torch.empty(shape, dtype=torch.int32, device=self.device)

            self.tile = alloc(n, n, (tokens + 255) // 256)
            self.slot = alloc(n, tokens)
            self.head = alloc(tokens, n)
            self.prefix = alloc(n, n)
            self.recv_src = alloc(n * tokens)
            self.channel = alloc(n, cfg.num_cu)
            self.mapping = alloc(n * tokens, 2 * self.local + 1)

    @staticmethod
    def _resolve(cfg, variant):
        if not envs.PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM:
            raise RuntimeError("Set PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM=1 before starting Python")
        if not torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.startswith(
            "gfx1250"
        ):
            raise RuntimeError("MI455X only")
        if cfg.dispatch_fused or cfg.combine_fused:
            prefix = "t" if cfg.dispatch_fused and cfg.dispatch_transport == "tdm" else "s"
            suffix = "f" if cfg.combine_fused and cfg.combine_transport == "tdm" else "s"

            if cfg.return_tuning != "normal":
                ret = "14e" if cfg.combine_transport == "tdm" else "abc"
                suffix = ret[("tile1", "tile4", "routed").index(cfg.return_tuning)]
            key = prefix + suffix
            if variant is not None and variant not in CASES:
                raise ValueError("Unknown benchmark control")
            module_name = "v2_" + (variant or cfg.schedule or key)
            module = import_module(module_name)
            binary = Path(module.__file__)
            if binary.resolve().parent != Path(__file__).resolve().parent:
                raise RuntimeError("Unexpected V2 module location")
            fingerprint = hashlib.sha256(binary.read_bytes()).hexdigest()
            if module.tdm != (prefix == "t") or module.return_tdm != bool(
                cfg.combine_fused and cfg.combine_transport == "tdm"
            ):
                raise RuntimeError(f"Incorrect binary for {cfg}")
            return module, (module_name, fingerprint)
        return None, None

    def close(self):
        """Collectively close peer mappings before any rank reallocates its heap."""
        if self.closed:
            return
        self._check()
        if self.busy:
            raise RuntimeError("Complete combine before closing the dispatcher")
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        if self.layout is not None:
            self.layout.pipe = None
            self.layout.control.destroy(barrier=True)
            self.layout.rt.symm.destroy(barrier=True)
            self.layout = None
        if self.backend is not None:
            self.backend._buffer.intranode_runtime.symm.destroy(barrier=True)
            self.backend = None
        self.closed = True

    def _check(self):
        if self.closed:
            raise RuntimeError("Dispatcher already closed")
        if torch.cuda.current_stream() != self.stream or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Single current stream only, no graph capture")

    def token_dispatch(self, x, probs, *, indices):
        self._check()
        if self.busy:
            raise RuntimeError("Finish combine before dispatch")
        if torch.is_grad_enabled() or x.requires_grad or probs.requires_grad:
            raise RuntimeError("Forward only; call under torch.no_grad() with detached inputs")
        if (
            x.shape != (self.tokens, self.hidden)
            or x.dtype != torch.bfloat16
            or probs.shape != (self.tokens, self.experts)
            or probs.dtype != torch.float32
            or indices.shape != (self.tokens, 8)
            or indices.dtype != torch.int64
            or any(a.device != self.device for a in (x, probs, indices))
        ):
            raise ValueError("Invalid V2 input")
        x = x.contiguous()
        idx = indices.contiguous()
        weights = probs.gather(1, idx)
        if self.cfg.dispatch_fused:
            z = self.layout
            y, p = z.dispatch(x, idx, weights)
            counts = z.counts
        else:
            rows, idx_local, pp, c, self.handle = self.backend.dispatch(
                x, topk_idx=idx, token_weights=weights, num_experts=self.experts
            )
            self.restore = rows.shape
            counts = torch.as_tensor(c, device="cpu", dtype=torch.int64)
            y, self.mapping, _, _, _, p = pt.ops.moe_permute(
                rows,
                topk_indices=idx_local,
                num_local_experts=self.local,
                num_topk=8,
                pad_multiple=0,
                num_permuted_tokens=int(counts.sum()),
                probs=pp,
                probs_layout="topk",
                backend=BackendType.TURBO,
            )
        self.busy = True
        self.shape = y.shape
        return y, counts, p

    def token_combine(self, y):
        self._check()
        if (
            not self.busy
            or torch.is_grad_enabled()
            or y.requires_grad
            or y.shape != self.shape
            or y.dtype != torch.bfloat16
            or y.device != self.device
        ):
            raise ValueError("Expected this dispatcher's active BF16 expert rows")
        y = y.contiguous()
        cfg = self.cfg
        z = self.layout
        if cfg.combine_fused:
            if not cfg.dispatch_fused:
                ranks, _, _, src, _, head = self.handle
                if self.mapping.dtype != torch.int32 or self.mapping.shape != (len(src), 2 * self.local + 1):
                    raise RuntimeError("Unsupported native row mapping")
                self.module.from_compact(
                    z.pipe,
                    z.order(),
                    self.tokens,
                    len(src),
                    ranks.data_ptr(),
                    src.data_ptr(),
                    head.data_ptr(),
                    self.mapping.data_ptr(),
                )
                z.expert_shape = y.shape
                z.phase = "combine"
            out = z.combine(y)
        else:
            if cfg.dispatch_fused:
                self.module.to_compact(
                    z.pipe,
                    z.order(),
                    self.tile.data_ptr(),
                    self.head.data_ptr(),
                    self.slot.data_ptr(),
                    self.mapping.data_ptr(),
                    self.recv_src.data_ptr(),
                    self.prefix.data_ptr(),
                )
                self.handle = (self.prefix, None, self.channel, self.recv_src, None, self.head)
                self.restore = torch.Size((self.tokens * self.n, self.hidden))
            # The destination column's last entry is the live packed length.
            bound = self.prefix[-1, self.group.rank()].reshape(1) if cfg.dispatch_fused else None
            packed, _ = pt.ops.moe_unpermute(
                y,
                self.mapping,
                bound,
                restore_shape=self.restore,
                num_local_experts=self.local,
                pad_multiple=0,
                backend=BackendType.TURBO,
            )
            out, _ = self.backend.combine(packed, self.handle)
            if cfg.dispatch_fused:
                self.module.release(z.pipe, z.order())
                z.phase = "idle"
        if not cfg.dispatch_fused:
            self.mapping = None
        self.handle = None
        self.busy = False
        return out
