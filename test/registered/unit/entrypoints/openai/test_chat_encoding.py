"""Chat-encoding spec dispatch, including the SGLANG_FORCE_HF_CHAT_TEMPLATE
override that routes DeepSeek-V4 / V4.1 to the HF apply_chat_template path."""

import unittest
from types import SimpleNamespace

from sglang.srt.entrypoints.openai import chat_encoding
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _hf(arch="DeepseekV4ForCausalLM", model_type="deepseek_v4"):
    return SimpleNamespace(architectures=[arch], model_type=model_type)


def _tok(chat_template):
    return SimpleNamespace(chat_template=chat_template)


class TestResolveChatEncodingSpec(CustomTestCase):
    def test_deepseek_v4_defaults_to_recipe(self):
        self.assertEqual(
            chat_encoding.resolve_chat_encoding_spec(
                hf_config=_hf(), tokenizer=_tok(None)
            ),
            "dsv4",
        )
        self.assertEqual(
            chat_encoding.resolve_chat_encoding_spec(
                hf_config=_hf("Other"),
                tokenizer=_tok(None),
                tool_call_parser="deepseekv4",
            ),
            "dsv4",
        )

    def test_force_hf_with_template_disables_recipe(self):
        with envs.SGLANG_FORCE_HF_CHAT_TEMPLATE.override(True):
            for hf_config in (
                _hf(),
                _hf("DeepseekV41ForCausalLM", "deepseek_v41"),
            ):
                self.assertIsNone(
                    chat_encoding.resolve_chat_encoding_spec(
                        hf_config=hf_config, tokenizer=_tok("{{ jinja }}")
                    )
                )
            self.assertIsNone(
                chat_encoding.resolve_chat_encoding_spec(
                    hf_config=_hf("Other"),
                    tokenizer=_tok("{{ jinja }}"),
                    tool_call_parser="deepseekv4",
                )
            )

    def test_force_hf_without_template_raises(self):
        with envs.SGLANG_FORCE_HF_CHAT_TEMPLATE.override(True):
            with self.assertRaisesRegex(ValueError, "SGLANG_FORCE_HF_CHAT_TEMPLATE"):
                chat_encoding.resolve_chat_encoding_spec(
                    hf_config=_hf(), tokenizer=_tok(None)
                )

    def test_force_hf_leaves_non_forceable_specs(self):
        with envs.SGLANG_FORCE_HF_CHAT_TEMPLATE.override(True):
            self.assertEqual(
                chat_encoding.resolve_chat_encoding_spec(
                    hf_config=_hf("KimiK3ForCausalLM", "kimi_k3"), tokenizer=_tok(None)
                ),
                "kimi_k3",
            )
            self.assertIsNone(
                chat_encoding.resolve_chat_encoding_spec(
                    hf_config=_hf("LlamaForCausalLM", "llama"),
                    tokenizer=_tok("{{ jinja }}"),
                )
            )


if __name__ == "__main__":
    unittest.main()
