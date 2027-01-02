# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Regression tests for GitHub issue #2351 (DeepSeek-V4.1 tokenizer parity on v2.0.4+).

Verifies:
- `deepseek3` and `deepseek-v3` GGUF pre-tokenizer profiles use the 3-stage Isolated
  `JOYAI_LLM_PATTERNS` split (1-3 digit runs, CJK/kana runs, main pattern), matching
  v1.2.48 `DEEPSEEK3_PATTERNS` and official DeepSeek-V4.1 `tokenizer.json`.
- Related 3-stage profiles (`joyai-llm`, `hy_v4`, `hy4`, `hunyuan-dense`) share exact
  piece and token-ID parity with `deepseek3` and `deepseek-v3`.
- No regression to `deepseek-llm` (individual digits) or `deepseek-r1-qwen` (Qwen2 split)
  or `gguf_loader._GGUF_PRE_PROFILES` membership/lazy compilation.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maya_app.tok import (  # noqa: E402
    ByteLevelBPETokenizer,
    GGUFValueType,
    TokenType,
    bytes_to_unicode,
    from_gguf,
    from_hf_json,
    gguf_loader,
    write_gguf_metadata,
)


def _make_bpe_gguf(
    pre_profile: str,
    *,
    extra_tokens: list[str] | None = None,
    merges: list[str] | None = None,
) -> bytes:
    """Build a minimal valid GGUF v3 byte-level BPE tokenizer blob."""
    b2u = bytes_to_unicode()
    tokens: list[str] = [b2u[b] for b in range(256)]
    ttypes: list[int] = [int(TokenType.NORMAL)] * 256
    for tok in extra_tokens or ():
        if tok not in tokens:
            tokens.append(tok)
            ttypes.append(int(TokenType.NORMAL))
    for sp in ("<|begin_of_sentence|>", "<|end_of_sentence|>"):
        if sp not in tokens:
            tokens.append(sp)
            ttypes.append(int(TokenType.CONTROL))

    kv: dict[str, object] = {
        "general.architecture": "deepseek41",
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": pre_profile,
        "tokenizer.ggml.tokens": (GGUFValueType.ARRAY, (GGUFValueType.STRING, tokens)),
        "tokenizer.ggml.token_type": (GGUFValueType.ARRAY, (GGUFValueType.INT32, ttypes)),
        "tokenizer.ggml.merges": (GGUFValueType.ARRAY, (GGUFValueType.STRING, list(merges or ()))),
        "tokenizer.ggml.bos_token_id": tokens.index("<|begin_of_sentence|>"),
        "tokenizer.ggml.eos_token_id": tokens.index("<|end_of_sentence|>"),
    }
    return write_gguf_metadata(kv)


def _make_ds4_hf_json(
    *,
    extra_tokens: list[str] | None = None,
    merges: list[str] | None = None,
) -> dict[str, object]:
    """Build a HuggingFace tokenizer.json matching DeepSeek-V3/V4.1 3-stage Isolated Split."""
    b2u = bytes_to_unicode()
    vocab: dict[str, int] = {b2u[b]: b for b in range(256)}
    next_id = 256
    for tok in extra_tokens or ():
        if tok not in vocab:
            vocab[tok] = next_id
            next_id += 1
    added = []
    for sp in ("<|begin_of_sentence|>", "<|end_of_sentence|>"):
        added.append({"id": next_id, "content": sp, "special": True})
        next_id += 1

    return {
        "version": "1.0",
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": pat},
                    "behavior": "Isolated",
                    "invert": False,
                }
                for pat in gguf_loader.JOYAI_LLM_PATTERNS
            ]
            + [
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                }
            ],
        },
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": list(merges or ()),
        },
    }


class TestIssue2351DeepSeekV41TokenizerParity(unittest.TestCase):
    THREE_STAGE_PROFILES = ("deepseek3", "deepseek-v3", "joyai-llm", "hy_v4", "hy4", "hunyuan-dense")

    def test_profile_rules_use_three_stage_joyai_llm_patterns(self) -> None:
        expected = gguf_loader._joyai_llm_rules()
        self.assertEqual(len(expected), 3)
        for rule in expected:
            self.assertEqual(rule.kind, "split")
            self.assertEqual(rule.behavior, "Isolated")
            self.assertIsNotNone(rule.pattern)

        for prof in self.THREE_STAGE_PROFILES:
            with self.subTest(profile=prof):
                self.assertIn(prof, gguf_loader._GGUF_PRE_PROFILES)
                self.assertEqual(gguf_loader._GGUF_PRE_PROFILES[prof], expected)
                tok = from_gguf(_make_bpe_gguf(prof))
                self.assertIsInstance(tok, ByteLevelBPETokenizer)
                assert isinstance(tok, ByteLevelBPETokenizer)
                self.assertFalse(tok.ignore_merges)
                self.assertEqual(tok._pre_rules, expected)

    def test_issue_2351_reported_samples_piece_splits(self) -> None:
        expected_pieces = {
            "Record 00007": ["Record", " ", "000", "07"],
            "ALPHA-7942": ["ALPHA", "-", "794", "2"],
            "#include <vector>": ["#include", " <", "vector", ">"],
            "东京2027年": ["东京", "202", "7", "年"],
            "1234567890": ["123", "456", "789", "0"],
            "41": ["41"],
            "你好世界1234テスト": ["你好世界", "123", "4", "テスト"],
            "foo.bar+baz": ["foo", ".bar", "+baz"],
            "a   b\n\n  c\r\n": ["a", "  ", " b", "\n\n", " ", " c", "\r\n"],
        }
        for prof in ("deepseek3", "deepseek-v3", "joyai-llm", "hy_v4", "hy4", "hunyuan-dense"):
            tok = from_gguf(_make_bpe_gguf(prof))
            assert isinstance(tok, ByteLevelBPETokenizer)
            for text, want in expected_pieces.items():
                with self.subTest(profile=prof, text=text):
                    self.assertEqual(tok._split_pre_pieces(text), want)

    def test_gguf_matches_hf_tokenizer_json_exact_ids_and_merges(self) -> None:
        # Vocabulary + merges covering multi-digit groups, #include prefix, and CJK runs.
        merges = [
            "0 0",
            "00 0",
            "0 7",
            "7 9",
            "79 4",
            "2 0",
            "20 2",
            "# i",
            "#i n",
            "#in c",
            "#inc l",
            "#incl u",
            "#inclu d",
            "#includ e",
            "i n",
            "in c",
            "inc l",
            "incl u",
            "inclu d",
            "includ e",
            "R e",
            "Re c",
            "Rec o",
            "Reco r",
            "Recor d",
        ]
        extra_tokens = [m.replace(" ", "") for m in merges]
        hf_tok = from_hf_json(_make_ds4_hf_json(extra_tokens=extra_tokens, merges=merges))
        ds3_tok = from_gguf(_make_bpe_gguf("deepseek3", extra_tokens=extra_tokens, merges=merges))
        dsv3_tok = from_gguf(_make_bpe_gguf("deepseek-v3", extra_tokens=extra_tokens, merges=merges))
        joy_tok = from_gguf(_make_bpe_gguf("joyai-llm", extra_tokens=extra_tokens, merges=merges))
        hy_tok = from_gguf(_make_bpe_gguf("hy_v4", extra_tokens=extra_tokens, merges=merges))

        samples = [
            "Record 00007",
            "ALPHA-7942",
            "#include <vector>",
            "东京2027年",
            "DeepSeek-V4.1-Flash 1234567890",
            "def f(x): return x + 1  # ok\n",
            "你好世界，テスト 12345! Café naïve 🚀",
            "   \t\n\r\n  leading & trailing   ",
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                ref_ids = hf_tok.encode(sample)
                self.assertEqual(ds3_tok.encode(sample), ref_ids)
                self.assertEqual(dsv3_tok.encode(sample), ref_ids)
                self.assertEqual(joy_tok.encode(sample), ref_ids)
                self.assertEqual(hy_tok.encode(sample), ref_ids)
                self.assertEqual(ds3_tok.decode(ref_ids), sample)

        # Explicitly verify "Record 00007" uses merged "000" and "07" tokens (NOT five "0"/"7" tokens).
        rec_ids = ds3_tok.encode("Record 00007")
        self.assertEqual(
            rec_ids,
            [
                ds3_tok.vocab["Record"],
                ds3_tok.vocab[bytes_to_unicode()[ord(" ")]],
                ds3_tok.vocab["000"],
                ds3_tok.vocab["07"],
            ],
        )

        # Explicitly verify "#include" merges into a single token (NOT "#" + "include").
        inc_ids = ds3_tok.encode("#include")
        self.assertEqual(inc_ids, [ds3_tok.vocab["#include"]])

    def test_deepseek_llm_and_r1_qwen_no_regression(self) -> None:
        # deepseek-llm MUST retain individual-digit splitting.
        ds_llm = from_gguf(_make_bpe_gguf("deepseek-llm"))
        assert isinstance(ds_llm, ByteLevelBPETokenizer)
        self.assertEqual(
            ds_llm._split_pre_pieces("Record 00007"),
            ["Record", " ", "0", "0", "0", "0", "7"],
        )
        self.assertEqual(
            ds_llm._split_pre_pieces("#include"),
            ["#", "include"],
        )

        # deepseek-r1-qwen MUST retain Qwen2 single-digit splitting.
        ds_r1 = from_gguf(_make_bpe_gguf("deepseek-r1-qwen"))
        assert isinstance(ds_r1, ByteLevelBPETokenizer)
        self.assertEqual(
            ds_r1._split_pre_pieces("Record 00007"),
            ["Record", " ", "0", "0", "0", "0", "7"],
        )

    def test_lazy_profile_map_dict_semantics(self) -> None:
        profiles = gguf_loader._GGUF_PRE_PROFILES
        self.assertIsInstance(profiles, dict)
        for key in self.THREE_STAGE_PROFILES:
            self.assertIn(key, profiles)
            self.assertIn(key, profiles.keys())
            self.assertIsNotNone(profiles.get(key))
        self.assertIsNone(profiles.get("nonexistent-profile-xyz"))
        with self.assertRaises(KeyError):
            _ = profiles["nonexistent-profile-xyz"]
        self.assertEqual(len(profiles), len(list(profiles)))
        self.assertEqual(len(profiles), len(profiles.keys()))


if __name__ == "__main__":
    unittest.main()
