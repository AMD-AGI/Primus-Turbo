###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU contract tests: run directly without importing the GPU extension package."""

import gc
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

# Host-only: the same on every GPU, gfx1250 included.
pytestmark = pytest.mark.gfx1250

_RELPATH = Path("pytorch/ops/moe_gather.py")


def _moe_gather_path():
    source = Path(__file__).resolve().parents[3] / "primus_turbo" / _RELPATH
    if source.is_file():
        return source
    # Locating the top-level package does not execute its __init__ (which loads the extension).
    spec = importlib.util.find_spec("primus_turbo")
    for location in (spec.submodule_search_locations or []) if spec else []:
        installed = Path(location) / _RELPATH
        if installed.is_file():
            return installed
    raise FileNotFoundError(f"primus_turbo/{_RELPATH} is neither in the source tree nor installed")


_PATH = _moe_gather_path()
_SPEC = importlib.util.spec_from_file_location("moe_gather_under_test", _PATH)
gather = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gather)


class TestGatherHandoff(unittest.TestCase):
    def setUp(self):
        gather._PERMUTED_ACTIVATION_SEAM_TABLE.clear()
        gather._BACKWARD_GATHER_OUTPUTS.clear()
        self.source = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        self.indices = torch.tensor([2, 0, 2, 1], dtype=torch.int32)
        self.rowmap = torch.zeros((3, 65), dtype=torch.int32)
        self.plan = gather._BackwardGatherPlan(self.source, self.indices, self.rowmap)

    def tearDown(self):
        gather._PERMUTED_ACTIVATION_SEAM_TABLE.clear()
        gather._BACKWARD_GATHER_OUTPUTS.clear()

    def wrapper(self):
        state = gather._BackwardGatherState(self.source, self.plan)
        return gather._BackwardGatherTensor(state)

    def materialize(self, source, *_args):
        return source.index_select(0, self.indices.long())

    def test_forward_handoff_is_single_consumer(self):
        placeholder = torch.empty(1, 4).expand(4, 4)
        probs = torch.ones(4)
        gather.register_permuted_activation_seam(placeholder, self.source, self.indices, probs)
        payload = gather.lookup_permuted_activation_seam(placeholder.detach())
        self.assertIs(payload[0], self.source)
        self.assertIs(payload[1], self.indices)
        self.assertIs(payload[2], probs)
        with self.assertRaisesRegex(RuntimeError, "no gather metadata"):
            gather.lookup_permuted_activation_seam(placeholder)

    def test_duplicate_registration_and_layout_mismatch_are_rejected(self):
        placeholder = torch.empty(1, 4).expand(4, 4)
        gather.register_permuted_activation_seam(placeholder, self.source, self.indices, None)
        with self.assertRaisesRegex(RuntimeError, "Unconsumed"):
            gather.register_permuted_activation_seam(placeholder, self.source, self.indices, None)
        with self.assertRaisesRegex(RuntimeError, "layout mismatch"):
            gather.lookup_permuted_activation_seam(placeholder.t())

    def test_ordinary_dense_tensor_has_no_handoff(self):
        self.assertIsNone(gather.lookup_permuted_activation_seam(self.source))

    def test_storage_less_tensor_subclass_is_not_a_forward_placeholder(self):
        self.assertIsNone(gather.lookup_permuted_activation_seam(self.wrapper()))

    def test_forward_plan_is_disabled_on_cpu(self):
        with patch.dict(
            "os.environ",
            GPTOSS_FUSED_BACKWARD_PERMUTE_QUANT="1",
            PRIMUS_TP="1",
            PRIMUS_EP="1",
            MOE_SKIP_IDENTITY_SORT="1",
        ):
            self.assertIsNone(
                gather._new_backward_gather_plan(self.source, self.indices, self.rowmap, enabled=True)
            )

    def test_backward_plan_routing_gate(self):
        def routing(tokens, hidden, experts, topk):
            return (
                torch.empty(tokens, hidden),
                torch.empty(tokens * topk, dtype=torch.int32),
                torch.empty(tokens, 2 * experts + 1, dtype=torch.int32),
            )

        gptoss, dsv3 = routing(3, 2880, 32, 4), routing(3, 7168, 256, 8)
        # Off gfx1250 (e.g. gfx950's MXFP4 consumer): only the GPT-OSS routing, as before the MXFP8 consumer.
        with patch.object(gather, "_any_routing", return_value=False):
            self.assertTrue(gather._routing_ok(*gptoss))
            for other in (dsv3, routing(3, 2880, 32, 8), routing(3, 2880, 64, 4), routing(3, 4096, 32, 4)):
                self.assertFalse(gather._routing_ok(*other))
        # gfx1250 (the MXFP8 quantizer gathers): any top-k routing.
        with patch.object(gather, "_any_routing", return_value=True):
            for ok in (gptoss, dsv3, routing(5, 4096, 128, 1)):
                self.assertTrue(gather._routing_ok(*ok))
            src, d2s, rowmap = dsv3
            self.assertFalse(gather._routing_ok(*routing(3, 7168, 4, 8)))  # top-k > experts
            self.assertFalse(gather._routing_ok(src, d2s[:-1], rowmap))  # not k rows per token
            self.assertFalse(gather._routing_ok(src, d2s, rowmap[:, :-1]))  # not 2 * experts + 1 columns
            self.assertFalse(gather._routing_ok(src, d2s, rowmap[:-1]))  # another token count

    def test_forward_payload_mutation_is_rejected(self):
        for index in range(4):
            with self.subTest(index=index):
                placeholder = torch.empty(1, 4).expand(4, 4)
                payload = [self.source.clone(), self.indices.clone(), torch.ones(4), self.rowmap.clone()]
                gather.register_permuted_activation_seam(placeholder, *payload)
                payload[index].view(-1)[0] += 1
                with self.assertRaisesRegex(RuntimeError, "payload was mutated"):
                    gather.lookup_permuted_activation_seam(placeholder)
                self.assertFalse(gather._PERMUTED_ACTIVATION_SEAM_TABLE)

    def test_backward_opt_in_is_an_explicit_argument(self):
        with patch.object(gather, "_new_backward_gather_plan", return_value=None) as factory:
            for enabled in (False, True):
                placeholder = torch.empty(1, 4).expand(4, 4)
                gather.register_permuted_activation_seam(
                    placeholder,
                    self.source,
                    self.indices,
                    None,
                    self.rowmap,
                    fuse_backward_permute_quant=enabled,
                )
                self.assertEqual(factory.call_args.kwargs, {"enabled": enabled})
                gather.lookup_permuted_activation_seam(placeholder)

    def test_routing_mutation_is_rejected(self):
        self.indices[0] = 0
        with self.assertRaisesRegex(RuntimeError, "routing metadata was mutated"):
            self.plan.validate()

    def test_source_mutation_is_rejected_before_materialization(self):
        wrapper = self.wrapper()
        self.source.add_(1)
        with self.assertRaisesRegex(RuntimeError, "source gradient was mutated"):
            wrapper._gather_state.validate_source()

    def test_detach_alias_and_identity_view_stay_lazy(self):
        wrapper = self.wrapper()
        aliases = [wrapper.detach(), torch.ops.aten.alias.default(wrapper), wrapper.view(4, 4)]
        self.assertTrue(all(alias._gather_state is wrapper._gather_state for alias in aliases))
        self.assertIsNone(wrapper._gather_state.materialized)

    def test_dense_fallback_preserves_shared_alias_mutations(self):
        with patch.object(
            torch.ops.te_moe, "unpermute_mask_map_bwd_no_probs", side_effect=self.materialize, create=True
        ) as op:
            wrapper = self.wrapper()
            alias = wrapper.detach()
            expected = self.materialize(self.source)
            self.assertIs(wrapper.add_(2), wrapper)
            expected.add_(2)
            torch.testing.assert_close(alias.clone(), expected, rtol=0, atol=0)
            flat = alias.view(-1)
            flat[::3].zero_()
            expected.view(-1)[::3].zero_()
            torch.testing.assert_close(wrapper.clone(), expected, rtol=0, atol=0)
            self.assertEqual(op.call_count, 1)
            self.assertIs(torch.add(wrapper, 1, out=alias), alias)
            torch.testing.assert_close(wrapper.clone(), expected + 1, rtol=0, atol=0)

    def test_copy_returns_original_wrapper_and_updates_alias(self):
        with patch.object(
            torch.ops.te_moe, "unpermute_mask_map_bwd_no_probs", side_effect=self.materialize, create=True
        ):
            wrapper = self.wrapper()
            alias = wrapper.detach()
            self.assertIs(wrapper.copy_(torch.full((4, 4), 7.0)), wrapper)
            torch.testing.assert_close(alias.clone(), torch.full((4, 4), 7.0))

    def test_metadata_mutation_fails_explicitly(self):
        with self.assertRaisesRegex(RuntimeError, "Metadata mutation"):
            self.wrapper().transpose_(0, 1)

    def test_materialized_or_mismatched_plan_cannot_bypass_changes(self):
        with patch.object(
            torch.ops.te_moe, "unpermute_mask_map_bwd_no_probs", side_effect=self.materialize, create=True
        ):
            wrapper = self.wrapper()
            with torch.no_grad():
                actual, kwargs = gather.resolve_backward_gather(wrapper, None)
            self.assertEqual(kwargs, {})
            actual.add_(5)
            with torch.no_grad():
                resolved, kwargs = gather.resolve_backward_gather(wrapper, self.plan)
            self.assertIs(resolved, actual)
            self.assertEqual(kwargs, {})
            torch.testing.assert_close(resolved, self.materialize(self.source) + 5)

    def test_output_registration_does_not_retain_autograd_owner(self):
        # Ownership behavior is shape-independent.
        owner = type("Owner", (), {})()
        out = torch.empty(self.plan.shape)
        gather.enroll_backward_gather_output(out, self.plan, owner)
        self.assertIn(out.data_ptr(), gather._BACKWARD_GATHER_OUTPUTS)
        del owner
        gc.collect()
        self.assertNotIn(out.data_ptr(), gather._BACKWARD_GATHER_OUTPUTS)

    def test_ineligible_unpermute_consumes_registration_without_fusing(self):
        owner = type("Owner", (), {})()
        out = torch.empty(self.plan.shape)
        gather.enroll_backward_gather_output(out, self.plan, owner)
        plan = gather.claim_backward_gather_output(out, self.rowmap, torch.ones(4), None, 3, 32, 4)
        self.assertIsNone(plan)
        self.assertNotIn(out.data_ptr(), gather._BACKWARD_GATHER_OUTPUTS)

    def test_higher_order_backward_uses_dense_fallback(self):
        self.assertIsNone(gather.make_backward_gather(self.source, self.plan))


if __name__ == "__main__":
    unittest.main()
