"""
GPT-2 tokenizer using the tokenizers library.
"""

import os
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


class GPT2Tokenizer:
    def __init__(self, tokenizer_file_path):
        tok_file = Path(tokenizer_file_path)
        self._tok = Tokenizer.from_file(str(tok_file))
        self.eos_token_id = self._tok.token_to_id("")
        self.pad_token_id = self.eos_token_id

    def encode(self, text):
        return self._tok.encode(text).ids

    def decode(self, ids, skip_special_tokens=False):
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)


def load_gpt2_tokenizer(repo_id="openai-community/gpt2", local_dir=None):
    if local_dir is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        local_dir = os.path.join(repo_root, "models", repo_id)

    tokenizer_path = os.path.join(local_dir, "tokenizer.json")
    if not os.path.exists(tokenizer_path):
        tokenizer_file = hf_hub_download(
            repo_id=repo_id,
            filename="tokenizer.json",
            local_dir=local_dir,
        )
    else:
        tokenizer_file = tokenizer_path

    return GPT2Tokenizer(tokenizer_file)
