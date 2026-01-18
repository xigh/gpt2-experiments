import math
from dataclasses import dataclass
from transformers import GPT2LMHeadModel

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPT2Config:
    vocab_size: int = 50257
    context_window_size: int = 1024
    embedding_dimension: int = 768
    num_layers: int = 12
    num_heads: int = 12
    dropout_embeddings: float = 0.1
    dropout_attention: float = 0.1
    dropout_residual: float = 0.1
    layer_norm_epsilon: float = 1e-5


class GPT2(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size,
                                            config.embedding_dimension)
        self.positional_embedding = nn.Embedding(config.context_window_size,
                                                 config.embedding_dimension)
        positional_ids = torch.arange(config.context_window_size).unsqueeze(0)
        self.register_buffer('positional_ids', positional_ids)
        self.embedding_dropout = nn.Dropout(config.dropout_embeddings)
        self.layers = nn.ModuleList(
            [GPT2Layer(config) for _ in range(config.num_layers)])
        self.layer_norm = nn.LayerNorm(config.embedding_dimension)
        # gpt2 does not use a bias in the output layer
        self.output_layer = nn.Linear(config.embedding_dimension,
                                      config.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor):
        _, current_sequence_length = input_ids.size()
        positions = self.positional_ids[:, :current_sequence_length]
        embeddings = self.token_embedding(
            input_ids) + self.positional_embedding(positions)
        embeddings = self.embedding_dropout(embeddings)
        for layer in self.layers:
            embeddings = layer(embeddings)
        embeddings = self.layer_norm(embeddings)
        return self.output_layer(embeddings)  # returns logits

    @classmethod
    def from_pretrained(cls) -> 'GPT2':
        model_hf = GPT2LMHeadModel.from_pretrained('gpt2-large', resume_download=None)
        config = GPT2Config(
            vocab_size=50257,
            context_window_size=1024,
            embedding_dimension=1280,
            num_layers=36,
            num_heads=20,
            dropout_embeddings=0.1,
            dropout_attention=0.1,
            dropout_residual=0.1,
            layer_norm_epsilon=1e-5
        )
        model = cls(config)
        with torch.no_grad():
            model.token_embedding.weight.copy_(model_hf.transformer.wte.weight)
            model.positional_embedding.weight.copy_(
                model_hf.transformer.wpe.weight)
            for layer_idx in range(len(model.layers)):
                model.layers[layer_idx].layer_norm1.weight.copy_(
                    model_hf.transformer.h[layer_idx].ln_1.weight)
                model.layers[layer_idx].layer_norm1.bias.copy_(
                    model_hf.transformer.h[layer_idx].ln_1.bias)
                # HF model uses Conv1d for qkv projection, we use linear.
                # hence the transpose
                model.layers[layer_idx].attention.qkv.weight.copy_(
                    model_hf.transformer.h[layer_idx].attn.c_attn.weight.t())
                model.layers[layer_idx].attention.qkv.bias.copy_(
                    model_hf.transformer.h[layer_idx].attn.c_attn.bias)
                model.layers[layer_idx].attention.out.weight.copy_(
                    model_hf.transformer.h[layer_idx].attn.c_proj.weight.t())
                model.layers[layer_idx].attention.out.bias.copy_(
                    model_hf.transformer.h[layer_idx].attn.c_proj.bias)
                model.layers[layer_idx].layer_norm2.weight.copy_(
                    model_hf.transformer.h[layer_idx].ln_2.weight)
                model.layers[layer_idx].layer_norm2.bias.copy_(
                    model_hf.transformer.h[layer_idx].ln_2.bias)
                model.layers[layer_idx].mlp.fc1.weight.copy_(
                    model_hf.transformer.h[layer_idx].mlp.c_fc.weight.t())
                model.layers[layer_idx].mlp.fc1.bias.copy_(
                    model_hf.transformer.h[layer_idx].mlp.c_fc.bias)
                model.layers[layer_idx].mlp.fc2.weight.copy_(
                    model_hf.transformer.h[layer_idx].mlp.c_proj.weight.t())
                model.layers[layer_idx].mlp.fc2.bias.copy_(
                    model_hf.transformer.h[layer_idx].mlp.c_proj.bias)
            model.layer_norm.weight.copy_(model_hf.transformer.ln_f.weight)
            model.layer_norm.bias.copy_(model_hf.transformer.ln_f.bias)
            model.output_layer.weight.copy_(model_hf.lm_head.weight)
            # output_layer does not have a bias in gpt2
            return model


class GPT2Layer(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(config.embedding_dimension)
        self.attention = CausalMultiHeadAttention(config)
        self.layer_norm2 = nn.LayerNorm(config.embedding_dimension)
        self.mlp = MLP(config)

    def forward(self, embeddings: torch.Tensor):
        attention_output = embeddings + self.attention(
            self.layer_norm1(embeddings))
        mlp_output = attention_output + self.mlp(
            self.layer_norm2(attention_output))
        return mlp_output


class MLP(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.fc1 = nn.Linear(config.embedding_dimension,
                             4 * config.embedding_dimension)
        # the approximated gelu is only needed to match the outputs
        # perfectly with the huggingface model
        self.activation = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(4 * config.embedding_dimension,
                             config.embedding_dimension)
        self.dropout = nn.Dropout(config.dropout_residual)

    def forward(self, x: torch.Tensor):
        return self.dropout(self.fc2(self.activation(self.fc1(x))))


class CausalMultiHeadAttention(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.num_heads = config.num_heads
        self.embedding_dimension = config.embedding_dimension
        self.head_dim = self.embedding_dimension // self.num_heads
        assert self.head_dim * self.num_heads == self.embedding_dimension, \
            "embedding_dimension must be divisible by num_heads"
        self.qkv = nn.Linear(self.embedding_dimension,
                             3 * self.embedding_dimension)
        self.out = nn.Linear(self.embedding_dimension, self.embedding_dimension)
        self.attention_dropout_p = config.dropout_attention
        self.residual_dropout = nn.Dropout(config.dropout_residual)

    def forward(self, x: torch.Tensor):
        batch_size, sequence_length, _ = x.size()
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.embedding_dimension,
                            dim=2)  # split along the third dimension
        k = k.view(batch_size, sequence_length, self.num_heads,
                   self.head_dim).permute(0, 2, 1, 3)
        v = v.view(batch_size, sequence_length, self.num_heads,
                   self.head_dim).permute(0, 2, 1, 3)
        q = q.view(batch_size, sequence_length, self.num_heads,
                   self.head_dim).permute(0, 2, 1, 3)
        weights = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.attention_dropout_p if self.training else 0.0)
        output = weights.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, self.embedding_dimension)
        output = self.out(output)
        output = self.residual_dropout(output)
        return output


def generate_text(prompt: str, num_tokens: int = 10, temperature: float = 0.7, stop_tokens=None, show_top_k: int = 10):
    """
    Generate text from a prompt using the GPT-2 model.
    
    Args:
        prompt: The input text prompt
        num_tokens: Number of tokens to generate
        temperature: Temperature for sampling (lower = more deterministic)
        stop_tokens: List of tokens that will stop generation if encountered
        show_top_k: Number of top tokens to display at each step
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load model and tokenizer
    from transformers import GPT2Tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2-large')
    
    model = GPT2.from_pretrained()
    model = model.to(device)
    model.eval()  # Set to evaluation mode
    
    # Tokenize the prompt
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    
    # Generate tokens one by one
    generated_tokens = []
    current_input = input_ids.clone()
    
    print(f"\nInitial prompt: '{prompt}'")
    print("-" * 60)
    
    for step in range(num_tokens):
        with torch.no_grad():
            logits = model(current_input)
        
        # Get logits for the last position
        last_logits = logits[0, -1, :]
        
        # Apply temperature
        last_logits = last_logits / temperature
        
        # Get top k tokens
        top_k_tokens = torch.topk(last_logits, show_top_k).indices
        top_k_probs = torch.softmax(last_logits, dim=-1)[top_k_tokens]
        
        # Display top k options
        print(f"\nStep {step + 1}/{num_tokens} - Top {show_top_k} tokens:")
        for rank, (token, prob) in enumerate(zip(top_k_tokens, top_k_probs), 1):
            token_text = tokenizer.decode(token.item())
            print(f"  {rank}. '{token_text}' (prob: {prob.item():.4f})")
        
        # Sample the next token (greedy for simplicity)
        next_token = top_k_tokens[0]  # Take the most probable token
        next_token_text = tokenizer.decode(next_token.item())
        print(f"  -> Selected: '{next_token_text}'")
        
        # Check if we should stop
        if stop_tokens and next_token_text in stop_tokens:
            print(f"\nStop token encountered: '{next_token_text}'")
            break
        
        # Add the token to our sequence
        generated_tokens.append(next_token)
        current_input = torch.cat([current_input, next_token.unsqueeze(0).unsqueeze(0)], dim=1)
    
    # Decode the generated tokens
    generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    
    # Return the complete text
    complete_text = prompt + generated_text
    print("\n" + "=" * 60)
    print(f"Complete text: '{complete_text}'")
    return complete_text


if __name__ == '__main__':
    import sys
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        prompt = " ".join(sys.argv[1:])
    else:
        prompt = "Once upon a time"
    
    num_tokens_to_generate = 15
    
    print(f"Generating {num_tokens_to_generate} tokens from prompt: '{prompt}'")
    print("=" * 60)
    
    result = generate_text(
        prompt, 
        num_tokens=num_tokens_to_generate, 
        temperature=0.7,
        stop_tokens=[".", "!", "?"],
        show_top_k=10
    )