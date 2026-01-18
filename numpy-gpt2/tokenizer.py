"""
GPT-2 Tokenizer - NumPy Implementation
--------------------------------------
GPT-2 tokenizer implementation using the tokenizers library
instead of transformers to stay lightweight and educational.
"""

import os
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from debug import debug_log


class GPT2Tokenizer:
    """
    GPT-2 tokenizer using the tokenizers library instead of transformers.

    This tokenizer uses the official HuggingFace implementation
    but without the heavy transformers dependency.
    """

    def __init__(self, tokenizer_file_path):
        """
        Initialize the tokenizer from a tokenizer.json file.

        Args:
            tokenizer_file_path: Path to the tokenizer.json file
        """
        debug_log("tokenizer.init")
        tok_file = Path(tokenizer_file_path)
        debug_log(f"loading {tok_file}")
        self._tok = Tokenizer.from_file(str(tok_file))
        self.eos_token_id = self._tok.token_to_id("")
        self.pad_token_id = self.eos_token_id

    def encode(self, text):
        """
        Encode text into token IDs.

        Args:
            text: Text to encode

        Returns:
            List of token IDs
        """
        return self._tok.encode(text).ids

    def decode(self, ids, skip_special_tokens=False):
        """
        Decode token IDs into text.

        Args:
            ids: List or array of token IDs
            skip_special_tokens: If True, skip special tokens

        Returns:
            Decoded text
        """
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)


def load_gpt2_tokenizer(repo_id="openai-community/gpt2", local_dir=None):
    """
    Load a GPT-2 tokenizer from HuggingFace Hub.

    This function downloads the tokenizer.json file from the HuggingFace
    repository and initializes the GPT2Tokenizer.

    Args:
        repo_id: HuggingFace repository identifier (e.g., "openai-community/gpt2")
        local_dir: Local directory to cache files

    Returns:
        GPT2Tokenizer: Initialized tokenizer instance
    """
    debug_log(f"fetching tokenizer from repo {repo_id}")
    if local_dir is None:
        local_dir = f"models/{repo_id}"

    # Check if the file already exists
    tokenizer_path = os.path.join(local_dir, "tokenizer.json")
    if not os.path.exists(tokenizer_path):
        # Download the tokenizer
        tokenizer_file = hf_hub_download(
            repo_id=repo_id,
            filename="tokenizer.json",
            local_dir=local_dir,
        )
    else:
        tokenizer_file = tokenizer_path

    return GPT2Tokenizer(tokenizer_file)
