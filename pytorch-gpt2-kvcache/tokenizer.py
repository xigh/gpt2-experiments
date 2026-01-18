"""
GPT-2 Tokenizer - PyTorch Implementation
-----------------------------------------
Lightweight tokenizer using the tokenizers library.
"""

import os
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


class GPT2Tokenizer:
    """GPT-2 tokenizer using the tokenizers library."""

    def __init__(self, tokenizer_file_path: str):
        tok_file = Path(tokenizer_file_path)
        self._tok = Tokenizer.from_file(str(tok_file))
        self.eos_token_id = self._tok.token_to_id("")
        self.pad_token_id = self.eos_token_id

    def encode(self, text: str) -> list:
        """Encode text into token IDs."""
        return self._tok.encode(text).ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        """Decode token IDs into text."""
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)


def load_gpt2_tokenizer(
    repo_id: str = "openai-community/gpt2",
    local_dir: str = None,
) -> GPT2Tokenizer:
    """Load a GPT-2 tokenizer from HuggingFace Hub."""
    if local_dir is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        local_dir = os.path.join(repo_root, "models", repo_id)

    tokenizer_path = os.path.join(local_dir, "tokenizer.json")
    if not os.path.exists(tokenizer_path):
        os.makedirs(local_dir, exist_ok=True)
        hf_hub_download(
            repo_id=repo_id,
            filename="tokenizer.json",
            local_dir=local_dir,
        )

    return GPT2Tokenizer(tokenizer_path)
