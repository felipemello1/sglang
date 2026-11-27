"""ReplaySSM ring per-slot byte accounting (BaseLinearStateParams.replayssm_ring_bytes_per_req).

The memory solver charges this on top of mamba_cache_per_req so num_slots is not
over-provisioned (the ring is allocated per slot but is NOT part of the state
cache cost). Pins the arithmetic against hand-computed byte counts for the
fold window (raw v / pre-norm k / g / beta) across both gate layouts: GDN
per-head scalar g vs KDA per-K vector g (KDA also keeps the chunked d/k rings
under spec, see MambaPool). If the MambaPool allocation changes shape, update
both the allocation and this expectation together.
"""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import sglang.srt.configs
from sglang.srt.configs.linear_attn_model_registry import LinearAttnModelSpec
from sglang.srt.configs.mamba_utils import (
    KimiLinearCacheParams,
    KimiLinearStateShape,
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.mem_cache import kv_cache_configurator
from sglang.srt.mem_cache.kv_cache_configurator import (  # noqa: F401
    KVCacheConfigurator,
    _pp_local_per_request_bytes,
    _validate_linear_attn_kind,
    replayssm_ring_memory_charge,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

# temporal = (hv=4, v_dim=8, k_dim=8), num_k_heads_per_tp = 4, record_len = 8,
# 2 layers. conv bf16 (2B), fp32 gate/beta (4B). Ring tensors (per slot, per
# layer):
# GDN stores compact d/k plus scalar g. KDA stores raw v/k, vector g, beta,
# and its existing d/k rings.
DTYPE = Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32)
RL = 8
LAYERS = [0, 1]


def _kda_params():
    shape = KimiLinearStateShape.create(
        tp_world_size=1, num_heads=4, head_dim=8, num_k_heads=4, head_k_dim=8
    )
    return KimiLinearCacheParams(shape=shape, dtype=DTYPE, layers=LAYERS)


def _gdn_params(temporal_dtype=torch.float32):
    # Only shape.temporal and shape.num_k_heads_per_tp are read here; the rest
    # are dummy (the accounting does not depend on them).
    shape = Mamba2StateShape(
        conv=[(4, 3)],
        temporal=(4, 8, 8),
        intermediate_size=0,
        conv_dim=0,
        ssm_state_size=0,
        num_heads=0,
        head_dim=0,
        state_size=0,
        conv_kernel=0,
        num_k_heads_per_tp=4,
    )
    dtype = Mamba2StateDType(conv=torch.bfloat16, temporal=temporal_dtype)
    return Mamba2CacheParams(shape=shape, dtype=dtype, layers=LAYERS)


class TestReplaySSMRingAccounting(CustomTestCase):
    def test_gdn_fold(self):
        # d 512 + normalized k 512 + scalar g 128 + d/k low parts 1024 = 2176
        self.assertEqual(
            _gdn_params().replayssm_ring_bytes_per_req(record_len=RL),
            2176 * len(LAYERS),
        )
        self.assertEqual(
            _gdn_params(torch.bfloat16).replayssm_ring_bytes_per_req(record_len=RL),
            2176 * len(LAYERS),
        )

    def test_kda_fold(self):
        # rawv 512 + rawk 512 + g(per-K, 4*8*8*4) 1024 + beta 128
        # + d 512 + k 512 (KDA keeps the chunked rings under spec) = 3200
        self.assertEqual(
            _kda_params().replayssm_ring_bytes_per_req(record_len=RL),
            3200 * len(LAYERS),
        )

    def test_kda_host_only_ring_follows_requests(self):
        per_req = _kda_params().replayssm_ring_bytes_per_req(record_len=RL)
        # A slot-scoped ring charges every mamba slot.
        self.assertEqual(
            replayssm_ring_memory_charge(
                per_req,
                request_scoped=False,
                max_running_requests=96,
                attn_dp_size=1,
            ),
            (0, per_req),
        )
        # Host-only: 96 live requests plus the pool padding slot.
        self.assertEqual(
            replayssm_ring_memory_charge(
                per_req,
                request_scoped=True,
                max_running_requests=96,
                attn_dp_size=1,
            ),
            (per_req * 97, 0),
        )

    def test_zero_len_ring(self):
        self.assertEqual(_gdn_params().replayssm_ring_bytes_per_req(record_len=0), 0)
        self.assertEqual(_kda_params().replayssm_ring_bytes_per_req(record_len=0), 0)


class TestReplaySSMSpecGate(CustomTestCase):
    """--enable-linear-replayssm-spec turns ReplaySSM on by the linear attention kind,
    so a registered GDN model gets it, and a registered model must declare a kind."""

    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(enable_linear_replayssm_spec=True)
        override.install()
        self.addCleanup(override.restore)

    def test_hybrid_req_pool_turns_replayssm_on_by_kind(self):
        for kind, replayssm_on in (("gdn", True), ("kda", True), ("mamba2", False)):
            with self.subTest(kind=kind):
                configurator = KVCacheConfigurator.__new__(KVCacheConfigurator)
                # A registered model: SGLang's config-class checks find nothing.
                configurator.hybrid_gdn_config = None
                configurator.linear_attn_kind = kind
                configurator.mambaish_config = SimpleNamespace(
                    mamba2_cache_params=_gdn_params()
                )
                configurator.layer_info = SimpleNamespace(start_layer=0, end_layer=2)
                configurator.device = "cpu"
                configurator.allocate_intermediate_ssm = True
                with patch.object(
                    kv_cache_configurator, "HybridReqToTokenPool"
                ) as hybrid_req_pool:
                    configurator._build_hybrid_req_pool(
                        max_num_reqs=4, req_to_token_row_width=16
                    )
                self.assertEqual(
                    hybrid_req_pool.call_args.kwargs["enable_linear_replayssm_spec"],
                    replayssm_on,
                )

    def test_registered_model_without_a_kind_raises(self):
        for kind in (None, "mamba2"):
            with self.subTest(kind=kind):
                spec = LinearAttnModelSpec(
                    config_class=object,
                    backend_class_name="plugin.GDNBackend",
                    linear_attn_kind=kind,
                )
                model_config = SimpleNamespace(
                    linear_attn_registry_result=(spec, None),
                    hf_config=SimpleNamespace(architectures=["PluginForCausalLM"]),
                )
                if kind is None:
                    with self.assertRaisesRegex(ValueError, "linear_attn_kind"):
                        _validate_linear_attn_kind(model_config)
                else:
                    _validate_linear_attn_kind(model_config)

    def test_every_builtin_spec_declares_its_kind(self):
        """Every LinearAttnModelSpec in sglang/srt/configs sets linear_attn_kind,
        so the flag never raises for SGLang's own registered models."""
        declared_kinds = []
        for path in sorted(Path(sglang.srt.configs.__file__).parent.glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "LinearAttnModelSpec"
                ):
                    kind_values = [
                        keyword.value
                        for keyword in node.keywords
                        if keyword.arg == "linear_attn_kind"
                    ]
                    kind = ast.literal_eval(kind_values[0]) if kind_values else None
                    declared_kinds.append((path.name, kind))
        self.assertTrue(declared_kinds)
        for file_name, kind in declared_kinds:
            with self.subTest(file=file_name):
                self.assertIn(kind, ("gdn", "kda", "mamba2"))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
