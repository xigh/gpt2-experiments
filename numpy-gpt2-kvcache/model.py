"""
GPT-2 Model with KV Cache - NumPy Implementation
-------------------------------------------------
Complete GPT-2 model architecture with NumPy and KV cache support.
"""

import numpy as np
import time
from typing import List, Optional, Set, Tuple

from attention import KVCache
from config import GPT2Config, load_gpt2_config
from debug import debug_log, trace_log
from layer import GPT2Layer
from load import load_gpt2_weights
from tensor_ops import arange, embedding, layer_norm, linear


class GPT2:
    """
    Complete GPT-2 model with KV Cache - NumPy.

    Architecture:
    1. Token Embedding: Convert tokens to vectors
    2. Position Embedding: Encode position in the sequence
    3. Stack of transformer layers (12 for GPT-2 small)
    4. Final LayerNorm
    5. Projection to vocabulary (LM head)

    GPT-2 uses "weight tying": the token embedding weights
    are shared with the output layer (lm_head).
    """

    def __init__(self, config: GPT2Config):
        debug_log("gpt2.init")
        self.config = config

        # Token embeddings (50257 tokens -> 768-dim vectors)
        self.token_embedding_weight = (
            np.random.randn(config.vocab_size, config.embedding_dimension)
            * np.sqrt(2.0 / config.vocab_size)
        ).astype(config.dtype)

        # Position embeddings (0-1023 -> 768-dim vectors)
        # GPT-2 uses learned position embeddings (not sinusoidal)
        self.positional_embedding_weight = (
            np.random.randn(config.context_window_size, config.embedding_dimension)
            * np.sqrt(2.0 / config.context_window_size)
        ).astype(config.dtype)

        # Buffer for position IDs (not trainable)
        self.positional_ids = arange(config.context_window_size)

        # Stack of 12 transformer layers (with layer indices for caching)
        self.layers = [GPT2Layer(config, layer_idx=i) for i in range(config.num_layers)]

        # Final LayerNorm
        self.layer_norm_weight = np.ones(
            config.embedding_dimension, dtype=config.dtype
        )
        self.layer_norm_bias = np.zeros(
            config.embedding_dimension, dtype=config.dtype
        )

        # Projection to vocabulary (768 -> 50257)
        # Note: no bias in the output layer for GPT-2
        # Weight tying: exact sharing with token_embedding_weight
        self.output_layer_weight = self.token_embedding_weight
        trace_log(f"output_layer_weight={self.output_layer_weight.shape}")

    def forward(
        self,
        input_ids: np.ndarray,
        cache: Optional[KVCache] = None,
        position_offset: int = 0,
    ) -> np.ndarray:
        """
        Model forward pass with optional KV cache.

        Args:
            input_ids: Integer array of shape (sequence_length,)
                      Each integer is a token ID in [0, vocab_size)
            cache: Optional KV cache for generation
            position_offset: Position offset for embeddings (used with cache)

        Returns:
            logits: Array of shape (sequence_length, vocab_size)
                   Raw scores for each token in the vocabulary
        """
        current_sequence_length = input_ids.shape[0]

        # Get positions for the current sequence (with offset for cached tokens)
        positions = self.positional_ids[position_offset:position_offset + current_sequence_length]

        # Embeddings: token + position
        token_embeddings = embedding(input_ids, self.token_embedding_weight)
        position_embeddings = embedding(
            positions.astype(np.int64), self.positional_embedding_weight
        )
        embeddings = token_embeddings + position_embeddings

        # Pass through the 12 transformer layers
        for layer in self.layers:
            embeddings = layer.forward(embeddings, cache)

        # Final LayerNorm
        embeddings = layer_norm(
            embeddings,
            self.layer_norm_weight,
            self.layer_norm_bias,
            self.config.layer_norm_epsilon,
        )

        # Projection to vocabulary
        logits = linear(embeddings, self.output_layer_weight)

        return logits

    def generate(
        self,
        input_ids: np.ndarray,
        max_new_tokens: int = 20,
        temperature: float = 1.0,
        do_sample: bool = False,
        profile: bool = False,
        stop_token_ids: Optional[Set[int]] = None,
    ) -> Tuple[np.ndarray, float, float, List[float]]:
        """
        Generate tokens autoregressively with KV cache.

        Args:
            input_ids: Initial token IDs [prompt_len]
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            do_sample: Whether to sample or use greedy decoding
            profile: Whether to collect per-token timings
            stop_token_ids: Optional token ids that stop generation

        Returns:
            Tuple of:
                - Generated token IDs [prompt_len + generated]
                - Prefill time in seconds
                - Generation time in seconds
                - Per-token generation times in seconds
        """
        # Hard cap: truncate prompt and limit generation to context window.
        if input_ids.shape[0] > self.config.context_window_size:
            input_ids = input_ids[-self.config.context_window_size :]
        remaining = self.config.context_window_size - input_ids.shape[0]
        max_new_tokens = max(0, min(max_new_tokens, remaining))

        # Initialize KV cache
        cache = KVCache(self.config.num_layers)
        generated = list(input_ids)

        # Prefill: process entire prompt
        start_prefill = time.perf_counter()
        logits = self.forward(input_ids, cache, position_offset=0)
        prefill_time = time.perf_counter() - start_prefill

        # Get next token from last position
        next_logits = logits[-1]

        # Generation loop
        token_times = []
        start_gen = time.perf_counter()
        for _ in range(max_new_tokens):
            step_start = time.perf_counter() if profile else None
            # Sample or greedy
            if do_sample and temperature > 0:
                probs = self._softmax_with_temperature(next_logits, temperature)
                next_token = np.random.choice(len(probs), p=probs)
            else:
                next_token = int(np.argmax(next_logits))

            generated.append(next_token)

            # Stop on EOS or explicit stop tokens.
            if next_token == 50256 or (
                stop_token_ids is not None and next_token in stop_token_ids
            ):
                if profile:
                    token_times.append(time.perf_counter() - step_start)
                break

            # Forward single token with cache
            position = len(generated) - 1
            next_logits = self.forward(
                np.array([next_token]),
                cache,
                position_offset=position,
            )[0]
            if profile:
                token_times.append(time.perf_counter() - step_start)

        gen_time = time.perf_counter() - start_gen

        return np.array(generated), prefill_time, gen_time, token_times

    def _softmax_with_temperature(
        self, logits: np.ndarray, temperature: float
    ) -> np.ndarray:
        """Softmax with temperature scaling."""
        scaled = logits / temperature
        shifted = scaled - np.max(scaled)
        exp_x = np.exp(shifted)
        return exp_x / np.sum(exp_x)

    @classmethod
    def from_pretrained(
        cls, repo_id: str = "openai-community/gpt2", dtype: type = np.float16
    ) -> "GPT2":
        """
        Load a pretrained GPT-2 model from HuggingFace Hub.

        Args:
            repo_id: HuggingFace repository identifier

        Returns:
            GPT-2 model with loaded weights
        """
        config = load_gpt2_config(repo_id=repo_id, dtype=dtype)
        model = cls(config)
        model = load_gpt2_weights(model, repo_id=repo_id)
        return model
