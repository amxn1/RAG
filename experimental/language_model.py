"""
Language Model Definition
=========================
Custom GPT-style decoder-only transformer language model.
Sized for RTX 3050 (4GB VRAM): ~40M parameters.
"""

import math
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from dataclasses import dataclass
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


# ============================================================================
# Model Components
# ============================================================================

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (more efficient than LayerNorm)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) for better position encoding."""

    def __init__(self, dim: int, max_seq_len: int = 2048):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        
        # Concatenate frequencies to double dimension to match full head_dim (dim)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos())
        self.register_buffer("sin_cached", emb.sin())

    def forward(self, x, seq_len: int):
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


def rotate_half(x):
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """Apply rotary position embeddings to query and key tensors."""
    cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, dim]
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with RoPE and causal masking.
    Supports both standard Multi-Head Attention (MHA) and Grouped-Query Attention (GQA).
    """

    def __init__(self, hidden_size: int, num_heads: int, num_key_value_heads: Optional[int] = None, sliding_window: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_key_value_heads = num_key_value_heads if num_key_value_heads is not None else num_heads
        self.head_dim = hidden_size // num_heads
        self.num_key_value_groups = num_heads // self.num_key_value_heads
        self.sliding_window = sliding_window

        assert self.num_heads % self.num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads"

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.rotary = RotaryPositionalEmbedding(self.head_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape

        # Project Q, K, V
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, T, D]
        k = k.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)  # [B, H_KV, T, D]
        v = v.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)  # [B, H_KV, T, D]

        # Apply RoPE
        cos, sin = self.rotary(q, seq_len)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # For GQA, we need to repeat k and v to match the number of q heads
        if self.num_key_value_groups > 1:
            k = k.repeat_interleave(self.num_key_value_groups, dim=1)  # [B, H, T, D]
            v = v.repeat_interleave(self.num_key_value_groups, dim=1)  # [B, H, T, D]

        # Scaled dot-product attention
        scale = math.sqrt(self.head_dim)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / scale  # [B, H, T, T]

        # Create causal mask
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=hidden_states.device),
            diagonal=1,
        )

        # If sliding window is specified, combine it with causal mask
        if self.sliding_window is not None:
            # Create sliding window mask: allow attention to window_size previous tokens
            sliding_mask = torch.tril(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=hidden_states.device),
                diagonal=0
            ) & torch.triu(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=hidden_states.device),
                diagonal=-self.sliding_window
            )
            # Combine causal and sliding window masks: we can only attend to tokens that are
            # both in the causal past AND within the sliding window
            combined_mask = causal_mask & sliding_mask
            attn_weights = attn_weights.masked_fill(~combined_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        else:
            # Standard causal mask (no sliding window)
            attn_weights = attn_weights.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        # Padding mask
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)  # [B, H, T, D]
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)

        return self.o_proj(attn_output)


class FeedForward(nn.Module):
    """Feed-forward network with SwiGLU activation."""

    def __init__(self, hidden_size: int, intermediate_size: int, dropout: float = 0.1):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # SwiGLU: swish(gate) * up
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.dropout(self.down_proj(gate * up))


class TransformerBlock(nn.Module):
    """Single transformer decoder block."""

    def __init__(self, hidden_size: int, num_heads: int, num_key_value_heads: Optional[int], sliding_window: Optional[int], intermediate_size: int, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiHeadAttention(hidden_size, num_heads, num_key_value_heads, sliding_window, dropout)
        self.feed_forward = FeedForward(hidden_size, intermediate_size, dropout)
        self.attention_norm = RMSNorm(hidden_size)
        self.ffn_norm = RMSNorm(hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Pre-norm attention with residual
        residual = hidden_states
        hidden_states = self.attention_norm(hidden_states)
        hidden_states = self.attention(hidden_states, attention_mask)
        hidden_states = residual + hidden_states

        # Pre-norm FFN with residual
        residual = hidden_states
        hidden_states = self.ffn_norm(hidden_states)
        hidden_states = self.feed_forward(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


# ============================================================================
# Main Model
# ============================================================================

class TransformerLM(nn.Module):
    """Custom GPT-style decoder-only transformer language model.
    
    Architecture features:
    - RoPE (Rotary Position Embeddings)
    - RMSNorm (instead of LayerNorm)
    - SwiGLU activation (instead of GELU)
    - Pre-norm architecture
    - Weight tying (optional)
    
    Default config (~40M params): 6 layers, 8 heads, 512 hidden
    """

    def __init__(self, config=None):
        super().__init__()

        if config is None:
            from config import get_config
            model_config = get_config().model
        else:
            model_config = config

        self.config = model_config

        # Token embeddings (no position embeddings - using RoPE)
        self.token_embedding = nn.Embedding(model_config.vocab_size, model_config.hidden_size)
        self.dropout = nn.Dropout(model_config.dropout)

        # Transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(
                hidden_size=model_config.hidden_size,
                num_heads=model_config.num_attention_heads,
                num_key_value_heads=model_config.num_key_value_heads,
                sliding_window=model_config.sliding_window,
                intermediate_size=model_config.intermediate_size,
                dropout=model_config.dropout,
            )
            for _ in range(model_config.num_layers)
        ])

        # Final norm
        self.norm = RMSNorm(model_config.hidden_size)

        # Language model head
        self.lm_head = nn.Linear(model_config.hidden_size, model_config.vocab_size, bias=False)

        # Weight tying
        if model_config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight

        # Initialize weights
        self.apply(self._init_weights)

        # Apply torch.compile if enabled (PyTorch 2.0+)
        if self.config.torch_compile and hasattr(torch, 'compile'):
            self = torch.compile(self)
            logger.info(f"   Using torch.compile: Enabled for faster execution")
        elif self.config.torch_compile:
            logger.warning(f"   WARN: torch.compile requested but not available (requires PyTorch 2.0+)")

        # Print parameter count
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(f"[MODEL] TransformerLM initialized:")
        if self.config.num_key_value_heads != self.config.num_attention_heads:
            logger.info(f"   Using Grouped-Query Attention (GQA): {self.config.num_attention_heads} query heads, {self.config.num_key_value_heads} KV heads")
        if self.config.sliding_window is not None:
            logger.info(f"   Using Sliding Window Attention (SWA): window size = {self.config.sliding_window}")
        if self.config.gradient_checkpointing:
            logger.info(f"   Using Gradient Checkpointing: Enabled (memory efficient training)")
        if self.config.torch_compile and hasattr(torch, 'compile'):
            logger.info(f"   Using torch.compile: Enabled for faster execution")
        logger.info(f"   Total parameters:     {total_params:,}")
        logger.info(f"   Trainable parameters: {trainable_params:,}")
        logger.info(f"   Architecture: {model_config.num_layers}L-{model_config.num_attention_heads}H-{model_config.hidden_size}D")

    def _init_weights(self, module):
        """Initialize weights with small random values."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len] (1 = attend, 0 = ignore)
            labels: [batch_size, seq_len] for computing loss
            
        Returns:
            dict with 'logits' and optionally 'loss'
        """
        # Token embeddings
        hidden_states = self.token_embedding(input_ids)
        hidden_states = self.dropout(hidden_states)

        # Convert attention mask to additive mask
        if attention_mask is not None:
            # [batch, seq_len] -> [batch, 1, 1, seq_len]
            attention_mask = (1.0 - attention_mask.float()) * torch.finfo(hidden_states.dtype).min
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)

        # Apply transformer blocks
        if self.config.gradient_checkpointing and self.training:
            # Use gradient checkpointing to save memory savings during training
            for layer in self.layers:
                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs)
                    return custom_forward

                hidden_states = checkpoint(
                    create_custom_forward(layer),
                    hidden_states,
                    attention_mask,
                    use_reentrant=False
                )
        else:
            # Standard forward pass
            for layer in self.layers:
                hidden_states = layer(hidden_states, attention_mask)

        # Final norm
        hidden_states = self.norm(hidden_states)

        # Language model head
        logits = self.lm_head(hidden_states)

        result = {"logits": logits}

        # Compute loss if labels provided
        if labels is not None:
            # Shift logits and labels for next-token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            result["loss"] = loss

        return result

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.2,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Generate text autoregressively.
        
        Args:
            input_ids: Starting token IDs [batch_size, seq_len]
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: Keep only top-k tokens for sampling
            top_p: Nucleus sampling threshold
            repetition_penalty: Penalize repeated tokens
            eos_token_id: Stop generation at this token
            
        Returns:
            Generated token IDs [batch_size, seq_len + max_new_tokens]
        """
        self.eval()
        generated = input_ids.clone()
        max_pos = self.config.max_position_embeddings

        for _ in range(max_new_tokens):
            # Truncate to max position embeddings
            context = generated[:, -max_pos:]

            # Forward pass
            outputs = self.forward(context)
            next_token_logits = outputs["logits"][:, -1, :]

            # Apply repetition penalty
            if repetition_penalty != 1.0:
                for token_id in set(generated[0].tolist()):
                    next_token_logits[:, token_id] /= repetition_penalty

            # Apply temperature
            next_token_logits = next_token_logits / temperature

            # Top-k filtering
            if top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float("-inf")

            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                next_token_logits[indices_to_remove] = float("-inf")

            # Sample
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_token], dim=-1)

            # Stop at EOS
            if eos_token_id is not None and next_token.item() == eos_token_id:
                break

        return generated

    def count_parameters(self) -> dict:
        """Get parameter count breakdown."""
        total = sum(p.numel() for p in self.parameters())
        embedding = sum(p.numel() for p in self.token_embedding.parameters())
        attention = sum(
            sum(p.numel() for p in layer.attention.parameters())
            for layer in self.layers
        )
        ffn = sum(
            sum(p.numel() for p in layer.feed_forward.parameters())
            for layer in self.layers
        )
        return {
            "total": total,
            "embedding": embedding,
            "attention": attention,
            "feed_forward": ffn,
            "lm_head": sum(p.numel() for p in self.lm_head.parameters()),
            "other": total - embedding - attention - ffn,
        }


# ============================================================================
# CLI Entry Point
# ============================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from config import get_config
    config = get_config()

    model = TransformerLM(config.model)

    # Print parameter breakdown
    params = model.count_parameters()
    logger.info(f"\nParameter breakdown:")
    for k, v in params.items():
        logger.info(f"  {k:15s}: {v:>12,}")

    # Estimate memory usage
    param_bytes = params["total"] * 4  # fp32
    logger.info(f"\nEstimated memory:")
    logger.info(f"  FP32: {param_bytes / 1024**2:.1f} MB")
    logger.info(f"  FP16: {param_bytes / 2 / 1024**2:.1f} MB")

    # Test forward pass
    print(f"\nTest forward pass:")
    dummy_input = torch.randint(0, config.model.vocab_size, (1, 64))
    output = model(dummy_input, labels=dummy_input)
    logger.info(f"  Input shape:  {dummy_input.shape}")
    logger.info(f"  Logits shape: {output['logits'].shape}")
    logger.info(f"  Loss:         {output['loss'].item():.4f}")
