#!/usr/bin/env python3
"""
CUDA graph capture for the talker's single-token decode step,
using transformers StaticCache.

The talker has 28 transformer layers. Instead of reimplementing the
forward pass manually, we use the model's own forward with StaticCache.
The StaticCache provides fixed-size KV tensors compatible with CUDA graphs.

Strategy:
- Use transformers StaticCache for KV cache management
- Use the model's forward method (handles mask, RoPE, attention internally)
- Capture the single-token decode as a CUDA graph
- Update cache_position buffer between replays
"""
import torch
from transformers import StaticCache


class TalkerGraph:
    """
    Captures the talker's single-token decode step as a CUDA graph,
    using the model's own forward with transformers StaticCache.
    """

    def __init__(self, talker_model, talker_config, device='cuda', dtype=torch.bfloat16,
                 max_seq_len=512):
        self.device = device
        device_index = torch.device(device).index
        device_index = device_index if device_index is not None else torch.cuda.current_device()
        self.device_index = device_index

        self.dtype = dtype
        self.max_seq_len = max_seq_len
        self.hidden_size = talker_config.hidden_size
        self.num_layers = talker_config.num_hidden_layers

        # Keep reference to the inner model (transformer backbone)
        self.model = talker_model

        # Transformers StaticCache — handles index_copy_ and fixed-size KV internally
        self.static_cache = StaticCache(config=talker_config, max_cache_len=max_seq_len)

        # Static I/O buffers for CUDA graph
        self.input_buf = torch.zeros(1, 1, self.hidden_size, dtype=dtype, device=device)
        self.output_buf = torch.zeros(1, 1, self.hidden_size, dtype=dtype, device=device)

        # Cache position buffer — updated before each graph replay
        self.cache_position = torch.zeros(1, dtype=torch.long, device=device)
        # Rope deltas from prefill (shape [batch, 1]) and position ids buffer.
        self.rope_deltas = torch.zeros(1, 1, dtype=torch.float32, device=device)
        self.position_ids = torch.zeros(3, 1, 1, dtype=torch.float32, device=device)

        self.graph = None
        self.captured = False
        self.attn_mask = None
        self.attn_mask_table = None
        self._mask_key = None

    def _init_cache_layers(self):
        """Force lazy initialization of StaticCache layers before graph capture."""
        config = self.model.config
        num_kv_heads = getattr(config, 'num_key_value_heads', config.num_attention_heads)
        head_dim = getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads)
        dummy_k = torch.zeros(1, num_kv_heads, 1, head_dim, dtype=self.dtype, device=self.device)
        for layer in self.static_cache.layers:
            if not layer.is_initialized:
                layer.lazy_initialization(dummy_k, dummy_k)

    def _build_attention_masks(self, left_padding: tuple[int, ...] = (0,)):
        max_len = self.max_seq_len
        min_value = torch.finfo(self.dtype).min
        # Only self.attn_mask is captured. Free the old table before allocating
        # another layout, since left-padded rows can require quadratic storage.
        self.attn_mask_table = None
        # A causal mask depends only on key_position - query_position.
        offsets = torch.arange(1 - max_len, max_len, device=self.device)
        blocked = offsets > 0
        if self.model.config.sliding_window is not None:
            blocked |= offsets <= -self.model.config.sliding_window
        bias = torch.zeros_like(offsets, dtype=self.dtype).masked_fill_(blocked, min_value)
        # Each window is a full row. The first starts at offset 1-max_len,
        # which corresponds to the last query position. Unpadded rows share storage.
        rows = bias.unfold(0, max_len, 1)[:, None, :]
        if left_padding != (0,):
            first_key = offsets.new_tensor(left_padding)[:, None]
            key_positions = torch.arange(max_len, device=self.device)
            rows = rows.masked_fill(key_positions < first_key, min_value)
        self.attn_mask_table = rows[:, :, None, None, :].unbind(0)[::-1]
        self._mask_key = left_padding

        if self.attn_mask is None:
            self.attn_mask = self.attn_mask_table[0].clone()
        else:
            self.attn_mask.copy_(self.attn_mask_table[0])

    def _set_attention_mask(self, position: int):
        self.attn_mask.copy_(self.attn_mask_table[position])

    def _decode_step(self):
        """Single-token decode through the model's forward."""
        out = self.model(
            inputs_embeds=self.input_buf,
            attention_mask=self.attn_mask,
            past_key_values=self.static_cache,
            cache_position=self.cache_position,
            position_ids=self.position_ids,
            use_cache=True,
        )
        self.output_buf.copy_(out.last_hidden_state)

    @torch.inference_mode()
    def capture(self, prefill_len=100, num_warmup=3):
        """
        Capture CUDA graph for single-token decode.
        prefill_len: simulated prefill length for warmup (graph is position-independent).
        """
        print(f"Warming up talker graph ({num_warmup} runs)...")

        # Force cache initialization before graph capture
        self._init_cache_layers()
        self._build_attention_masks()

        # Set cache_position for warmup
        self.cache_position[0] = prefill_len
        self._set_attention_mask(prefill_len)

        for _ in range(num_warmup):
            self._decode_step()
        torch.cuda.synchronize()

        print("Capturing CUDA graph for talker decode...")

        with torch.cuda.device(self.device_index):
            self.graph = torch.cuda.CUDAGraph()

            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                # Warmup in capture stream
                self._decode_step()
                torch.cuda.synchronize()

                with torch.cuda.graph(self.graph):
                    self._decode_step()

        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.captured = True
        print("Talker CUDA graph captured!")

    def reset(self, prefill_len: int):
        """Reset cache for new sequence."""
        self.static_cache.reset()

    def prefill_kv(self, past_key_values):
        """
        Copy HF DynamicCache from prefill into our StaticCache.
        past_key_values: DynamicCache with num_layers layers of [1, kv_heads, seq_len, head_dim]
        """
        self.static_cache.reset()
        seq_len = 0
        for li in range(self.num_layers):
            layer = past_key_values.layers[li]
            k, v = layer.keys, layer.values  # each [1, kv_heads, seq_len, head_dim]
            seq_len = k.shape[2]
            if seq_len > self.max_seq_len:
                raise RuntimeError(
                    f"Input is too long: prefill has {seq_len} tokens but max_seq_len={self.max_seq_len}. "
                    "Use shorter text or shorter reference audio."
                )
            cache_pos = torch.arange(seq_len, device=self.device)
            self.static_cache.update(k, v, li, {"cache_position": cache_pos})
        return seq_len

    def set_generation_state(self, attention_mask: torch.Tensor, rope_deltas: torch.Tensor | None):
        """Set padding-aware attention mask and rope deltas for decode parity."""
        left_padding = (0,)
        if attention_mask is not None:
            left_padding = tuple((attention_mask == 0).sum(dim=-1).tolist())
        if self.attn_mask_table is None or left_padding != self._mask_key:
            self._build_attention_masks(left_padding)
        if rope_deltas is None:
            self.rope_deltas.zero_()
        else:
            if rope_deltas.dim() == 1:
                rope_deltas = rope_deltas.unsqueeze(1)
            self.rope_deltas.copy_(rope_deltas.to(self.rope_deltas.device, dtype=self.rope_deltas.dtype))

    @torch.inference_mode()
    def run(self, input_embeds: torch.Tensor, position: int) -> torch.Tensor:
        """
        Run one decode step.
        input_embeds: [1, 1, hidden_size]
        position: current sequence position
        Returns: [1, 1, hidden_size] hidden states
        """
        self.input_buf.copy_(input_embeds)
        self.cache_position[0] = position
        self._set_attention_mask(position)
        # position_ids = arange(seq_len=1) + cache_position + rope_deltas
        delta = self.rope_deltas + self.cache_position[0].to(self.rope_deltas.dtype)
        self.position_ids.copy_(delta.unsqueeze(0).expand(3, -1, -1))
        self.graph.replay()

        return self.output_buf  # static buffer — caller should use immediately or clone
