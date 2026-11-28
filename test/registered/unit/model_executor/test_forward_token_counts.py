import unittest
from types import SimpleNamespace

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner.base_runner import ForwardTokenCounts
from sglang.srt.runtime_context import get_context, get_model
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _runner_reporting(forward_token_counts: ForwardTokenCounts) -> SimpleNamespace:
    return SimpleNamespace(
        can_run_graph=lambda batch: True,
        execute=lambda batch, **kwargs: "logits",
        last_token_counts=forward_token_counts,
    )


class TestForwardTokenCounts(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def test_output_carries_the_counts_of_the_runner_that_ran(self):
        decode_counts = ForwardTokenCounts(raw_num_tokens=3, padded_num_tokens=4)
        prefill_counts = ForwardTokenCounts(raw_num_tokens=5, padded_num_tokens=8)
        eager_counts = ForwardTokenCounts(raw_num_tokens=0, padded_num_tokens=0)
        model_runner = ModelRunner.__new__(ModelRunner)
        model_runner.model = SimpleNamespace(
            shared_experts_config=get_model().shared_experts
        )
        model_runner.device = "cpu"
        model_runner.device_timer = None
        model_runner.attn_backend = None
        model_runner.hisparse_coordinator = None
        model_runner.decode_cuda_graph_runner = _runner_reporting(decode_counts)
        model_runner.prefill_cuda_graph_runner = _runner_reporting(prefill_counts)
        model_runner.eager_runner = _runner_reporting(eager_counts)
        model_runner._prepare_eager_forward_batch = lambda batch: None
        model_runner._maybe_execute_deferred_mamba_cow_and_clear = lambda batch: None
        model_runner._extend_forward_kwargs = lambda batch, pp_proxy_tensors: {}

        # Decode replays the decode graph, extend the prefill graph; idle runs eager.
        for forward_mode, expected in (
            (ForwardMode.DECODE, decode_counts),
            (ForwardMode.EXTEND, prefill_counts),
            (ForwardMode.IDLE, eager_counts),
        ):
            with self.subTest(forward_mode=forward_mode):
                batch = SimpleNamespace(
                    forward_mode=forward_mode,
                    token_indices_to_pool=None,
                    moe_num_token_non_padded=None,
                    global_num_tokens_cpu=None,
                )

                output = model_runner._forward_raw(batch, None)

                self.assertIs(output.forward_token_counts, expected)


if __name__ == "__main__":
    unittest.main()
