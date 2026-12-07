import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer
from tokenizers.models import BPE

from conversion.base import TextModel, gguf
from conversion.qwen import DFlashModel


class TestDFlashQwen4Vocab(unittest.TestCase):
    def test_reads_qwen4_target_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "target"
            compat = target / "tokenizer-compat"
            compat.mkdir(parents=True)
            (target / "config.json").write_text(json.dumps({
                "model_type": "qwen4exp", "architectures": ["Qwen4ExpForCausalLM"], "bos_token_id": 1,
            }), encoding="utf-8")
            tokenizer = Tokenizer(BPE(vocab={"a": 0, "b": 1, "ab": 2}, merges=[("a", "b")], ignore_merges=True))
            tokenizer.save(str(compat / "tokenizer.json"))
            (compat / "tokenizer_config.json").write_text('{"tokenizer_class":"TokenizersBackend"}', encoding="utf-8")

            draft = Path(tmp) / "draft"
            draft.mkdir()
            (draft / "config.json").write_text(json.dumps({
                "model_type": "qwen3", "architectures": ["DFlash2DraftModel"], "num_hidden_layers": 1, "vocab_size": 3,
            }), encoding="utf-8")
            model = DFlashModel(draft, gguf.LlamaFileType.MOSTLY_F16, Path(tmp) / "draft.gguf", target_model_dir=target)
            # Only the full Qwen vocabulary has the qwen35 pre-tokenizer fingerprint.
            with patch.object(TextModel, "get_vocab_base_pre", return_value="qwen35"):
                model.set_vocab()
            fields = model.gguf_writer.kv_data[0]
            self.assertEqual(fields["tokenizer.ggml.pre"].value, "qwen4")
            self.assertEqual(fields["tokenizer.ggml.tokens"].value, ["a", "b", "ab"])
            self.assertEqual(fields["tokenizer.ggml.bos_token_id"].value, 1)
