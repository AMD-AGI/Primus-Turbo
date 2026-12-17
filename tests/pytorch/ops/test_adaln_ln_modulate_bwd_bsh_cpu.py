###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU-only checks of the Wan AdaLN LayerNorm-family ops: input guards and the registered fake (meta) implementations."""

import pytest
import torch

pytest.importorskip("triton")
from primus_turbo.pytorch.ops import adaln_bsh as M  # noqa: E402

B, S, H = 2, 4, 64


def _t(dtype=torch.bfloat16, shape=(B, S, H)):
    return torch.zeros(*shape, dtype=dtype)


def test_modulate_guards_raise_value_error():
    x, sc, sh = _t(), _t(torch.float32, (B, 1, H)), _t(torch.float32, (B, 1, H))
    with pytest.raises(ValueError):
        M.adaln_modulate_bsh(x.float(), sc, sh)  # activations must be bf16
    with pytest.raises(ValueError):
        M.adaln_modulate_bsh(x, sc.bfloat16(), sh)  # modulation must be fp32
    with pytest.raises(ValueError):
        M.adaln_modulate_bsh(x.transpose(0, 1), sc, sh)  # activations must be a contiguous [B, S, H]


def test_modulate_rejects_wide_rows_bad_modulation_shapes_and_ns():
    sc, sh = _t(torch.float32, (B, 1, H)), _t(torch.float32, (B, 1, H))
    wide = _t(shape=(B, S, 8192 + 64))
    wide_mod = _t(torch.float32, (B, 1, 8192 + 64))
    with pytest.raises(ValueError, match="exceeds"):
        M.adaln_modulate_bsh(wide, wide_mod, wide_mod)
    with pytest.raises(ValueError, match="modulation"):
        M.adaln_modulate_bsh(_t(), _t(torch.float32, (B, S, H)), sh)
    with pytest.raises(ValueError, match="modulation"):
        M.adaln_modulate_bsh(_t(), _t(torch.float32, (1, 1, H)), sh)
    for ns in (0, -1, 2.0, True):
        with pytest.raises(ValueError, match="ns"):
            M.adaln_modulate_bsh(_t(), sc, sh, ns=ns)


def test_ln_gated_residual_guards_raise_value_error():
    x, gate = _t(), _t(torch.float32, (B, 1, H))
    gamma, beta = _t(torch.float32, (H,)), _t(torch.float32, (H,))
    with pytest.raises(ValueError, match="attn"):
        M.ln_gated_residual_bsh(x, _t(shape=(B, S, H // 2)), gate, gamma, beta)
    with pytest.raises(ValueError, match="gamma"):
        M.ln_gated_residual_bsh(x, _t(), gate, gamma[:-1], beta)
    with pytest.raises(ValueError, match="gamma"):
        M.ln_gated_residual_bsh(x, _t(), gate, None, beta)
    with pytest.raises(ValueError, match="beta"):
        M.ln_gated_residual_bsh(x, _t(), gate, gamma, _t(torch.float32, (1, H)))
    with pytest.raises(ValueError, match="modulation"):
        M.ln_gated_residual_bsh(x, _t(), _t(torch.float32, (B, S, H)), gamma, beta)
    with pytest.raises(ValueError, match="ns"):
        M.ln_gated_residual_bsh(x, _t(), gate, gamma, beta, ns=0)


def test_cpu_tensors_are_rejected():
    sc = _t(torch.float32, (B, 1, H))
    with pytest.raises(ValueError, match="CUDA"):
        M.adaln_modulate_bsh(_t(), sc, sc)
    with pytest.raises(ValueError, match="CUDA"):
        M.adaln_modulate_bsh_alias(
            _t(), sc[:, 0], sc[:, 0]
        )  # [B, H] modulation is accepted, then rejected for CPU
    with pytest.raises(ValueError, match="CUDA"):
        M.ln_gated_residual_bsh(_t(), _t(), sc, _t(torch.float32, (H,)), None)


def test_fake_implementations_have_the_registered_shapes():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        g, x = _t(), _t()
        mean, rstd = torch.empty(B, S, 1), torch.empty(B, S, 1)
        scale = torch.empty(B, 1, H)
        dx, dscale, dshift = torch.ops.primus_turbo.adaln_ln_bwd_bsh(g, x, None, mean, rstd, scale, 4)
        assert dx.shape == x.shape and dscale.shape == dshift.shape == (B, 1, H)
        a, gamma, gate = _t(), torch.empty(H), torch.empty(B, 1, H)
        dh, da, dgate, dgamma, dbeta = torch.ops.primus_turbo.ln2_gate_bwd_bsh(
            g, None, x, a, mean, rstd, gamma, gate, 4
        )
        assert (
            dh.shape == da.shape == x.shape
            and dgate.shape == (B, 1, H)
            and dgamma.shape == dbeta.shape == (H,)
        )
