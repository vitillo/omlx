from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from ..activations import swiglu
from ..base import (
    LanguageModelOutput,
    create_attention_mask,
    scaled_dot_product_attention,
)
from ..cache import KVCache, RotatingKVCache

# oMLX: the pinned mlx-vlm's rope_utils has no initialize_rope (only MRoPE
# machinery); source it from mlx-lm, whose signature matches upstream usage.
from mlx_lm.models.rope_utils import initialize_rope

from .config import TextConfig


def _centered_rms_norm_fast(
    x: mx.array, weight32: mx.array, eps: float
) -> mx.array:
    return mx.fast.rms_norm(x, weight32, eps).astype(x.dtype)


def _centered_rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    return _centered_rms_norm_fast(x, 1.0 + weight.astype(mx.float32), eps)


def _prepare_mlp_input(
    residual: mx.array,
    attention_output: mx.array,
    post_attention_weight32: mx.array,
    pre_feedforward_weight32: mx.array,
    post_attention_eps: float,
    pre_feedforward_eps: float,
) -> tuple[mx.array, mx.array]:
    hidden_states = residual + _centered_rms_norm_fast(
        attention_output,
        post_attention_weight32,
        post_attention_eps,
    )
    mlp_input = _centered_rms_norm_fast(
        hidden_states,
        pre_feedforward_weight32,
        pre_feedforward_eps,
    )
    return hidden_states, mlp_input


def _finish_mlp(
    residual: mx.array,
    mlp_output: mx.array,
    post_feedforward_weight32: mx.array,
    post_feedforward_eps: float,
) -> mx.array:
    return residual + _centered_rms_norm_fast(
        mlp_output,
        post_feedforward_weight32,
        post_feedforward_eps,
    )


def _can_fuse_quantized(linears: tuple[nn.Module, ...]) -> bool:
    first = linears[0]
    if not isinstance(first, nn.QuantizedLinear) or "bias" in first:
        return False
    bits = first.bits
    group_size = first.group_size
    mode = getattr(first, "mode", "affine")
    w_cols = first.weight.shape[1]
    scale_dtype = first.scales.dtype
    has_biases = "biases" in first
    for mod in linears[1:]:
        if not isinstance(mod, nn.QuantizedLinear) or "bias" in mod:
            return False
        if (
            mod.bits != bits
            or mod.group_size != group_size
            or getattr(mod, "mode", "affine") != mode
            or mod.weight.shape[1] != w_cols
            or mod.scales.dtype != scale_dtype
            or ("biases" in mod) != has_biases
        ):
            return False
    return True


def _fuse_quantized_linears(
    linears: tuple[nn.QuantizedLinear, ...],
) -> tuple[mx.array, mx.array, Optional[mx.array], int, int, str, list[int]]:
    """Concatenate quantized projections along axis 0 and rebind inputs as views."""
    first = linears[0]
    sizes = [int(mod.weight.shape[0]) for mod in linears]
    weight = mx.concatenate([mod.weight for mod in linears], axis=0)
    scales = mx.concatenate([mod.scales for mod in linears], axis=0)
    biases = (
        mx.concatenate([mod.biases for mod in linears], axis=0)
        if "biases" in first
        else None
    )
    if biases is not None:
        mx.eval(weight, scales, biases)
    else:
        mx.eval(weight, scales)

    # Rebind each original projection to a zero-copy slice of the fused buffer
    # so memory does not double and per-projection callers stay valid.
    offset = 0
    views: list[mx.array] = []
    for mod, size in zip(linears, sizes):
        end = offset + size
        mod.weight = weight[offset:end]
        mod.scales = scales[offset:end]
        views.extend((mod.weight, mod.scales))
        if biases is not None:
            mod.biases = biases[offset:end]
            views.append(mod.biases)
        offset = end
    # Materialize slice views on the load thread so worker threads never see
    # unevaluated Slice primitives bound to another thread's stream.
    mx.eval(*views)

    return (
        weight,
        scales,
        biases,
        int(first.group_size),
        int(first.bits),
        getattr(first, "mode", "affine"),
        sizes,
    )


class RMSNormNoScale(nn.Module):
    def __init__(self, eps: float):
        super().__init__()
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, None, self.eps)


class CenteredRMSNorm(nn.Module):
    """RMSNorm whose checkpoint scale is centered at zero (effective scale 1+w)."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = mx.zeros((dim,))
        self.eps = eps
        self._weight32_src = None
        self._weight32_cache = None

    def weight32(self) -> mx.array:
        if self._weight32_src is not self.weight or self._weight32_cache is None:
            self._weight32_src = self.weight
            self._weight32_cache = 1.0 + self.weight.astype(mx.float32)
        return self._weight32_cache

    def __call__(self, x: mx.array) -> mx.array:
        # Keep the centered scale in FP32 so mx.fast.rms_norm matches the
        # transformers FP32 scale order before downcasting to activation dtype.
        return _centered_rms_norm_fast(x, self.weight32(), self.eps)


class MLP(nn.Module):
    def __init__(self, args: TextConfig):
        super().__init__()
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)
        self._fused_gate_up = None

    def fuse_projections(self) -> bool:
        if self._fused_gate_up is not None:
            return True
        if not _can_fuse_quantized((self.gate_proj, self.up_proj)):
            return False
        w, s, b, gs, bits, mode, sizes = _fuse_quantized_linears(
            (self.gate_proj, self.up_proj)
        )
        self._fused_gate_up = (w, s, b, gs, bits, mode, sizes[0])
        return True

    def __call__(self, x: mx.array) -> mx.array:
        fused = self._fused_gate_up
        if fused is not None:
            w, s, b, gs, bits, mode, split_at = fused
            gu = mx.quantized_matmul(
                x,
                w,
                scales=s,
                biases=b,
                transpose=True,
                group_size=gs,
                bits=bits,
                mode=mode,
            )
            gate, up = mx.split(gu, [split_at], axis=-1)
            return self.down_proj(swiglu(gate, up))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class Attention(nn.Module):
    def __init__(self, args: TextConfig, layer_idx: int):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.qk_scale_factor = args.qk_scale_factor
        self.use_rope = bool(args.layer_rope_theta[layer_idx])
        self.is_sliding = args.layer_types[layer_idx] == "sliding_attention"

        dim = args.hidden_size
        self.q_proj = nn.Linear(
            dim, self.n_heads * self.head_dim, bias=args.attention_bias
        )
        self.k_proj = nn.Linear(
            dim, self.n_kv_heads * self.head_dim, bias=args.attention_bias
        )
        self.v_proj = nn.Linear(
            dim, self.n_kv_heads * self.head_dim, bias=args.attention_bias
        )
        self.gate_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(
            self.n_heads * self.head_dim, dim, bias=args.attention_bias
        )
        self.qk_norm = RMSNormNoScale(args.rms_norm_eps)
        self._fused_qkvg = None

        theta = (
            float(args.layer_rope_theta[layer_idx])
            if self.use_rope
            else float(args.rope_parameters.get("rope_theta", 500000.0))
        )
        self.rope = initialize_rope(
            self.head_dim,
            base=theta,
            traditional=False,
            scaling_config={"rope_type": "default", "rope_theta": theta},
            max_position_embeddings=args.max_position_embeddings,
        )

    def fuse_projections(self) -> bool:
        if self._fused_qkvg is not None:
            return True
        linears = (self.q_proj, self.k_proj, self.v_proj, self.gate_proj)
        if not _can_fuse_quantized(linears):
            return False
        w, s, b, gs, bits, mode, sizes = _fuse_quantized_linears(linears)
        splits = [sizes[0], sizes[0] + sizes[1], sizes[0] + sizes[1] + sizes[2]]
        self._fused_qkvg = (w, s, b, gs, bits, mode, splits)
        return True

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        batch, length, _ = x.shape
        fused = self._fused_qkvg
        if fused is not None:
            w, s, b, gs, bits, mode, splits = fused
            qkvg = mx.quantized_matmul(
                x,
                w,
                scales=s,
                biases=b,
                transpose=True,
                group_size=gs,
                bits=bits,
                mode=mode,
            )
            q_raw, k_raw, v_raw, gate_raw = mx.split(qkvg, splits, axis=-1)
            queries = q_raw.reshape(batch, length, self.n_heads, self.head_dim)
            keys = k_raw.reshape(batch, length, self.n_kv_heads, self.head_dim)
            values = v_raw.reshape(batch, length, self.n_kv_heads, self.head_dim)
        else:
            queries = self.q_proj(x).reshape(batch, length, self.n_heads, self.head_dim)
            keys = self.k_proj(x).reshape(batch, length, self.n_kv_heads, self.head_dim)
            values = self.v_proj(x).reshape(batch, length, self.n_kv_heads, self.head_dim)
            gate_raw = None

        queries = self.qk_norm(queries)
        queries = (queries.astype(mx.float32) * self.qk_scale_factor).astype(
            queries.dtype
        )
        queries = queries.transpose(0, 2, 1, 3)
        keys = self.qk_norm(keys).transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        if self.use_rope:
            offset = cache.offset if cache is not None else 0
            queries = self.rope(queries, offset=offset)
            keys = self.rope(keys, offset=offset)

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        output = scaled_dot_product_attention(
            queries,
            keys,
            values,
            cache=cache,
            scale=self.scale,
            mask=mask,
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        gate = gate_raw if gate_raw is not None else self.gate_proj(x)
        output = output * mx.sigmoid(gate)
        return self.o_proj(output)


class DecoderLayer(nn.Module):
    def __init__(self, args: TextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(args, layer_idx)
        self.mlp = MLP(args)
        self.input_layernorm = CenteredRMSNorm(args.hidden_size, args.rms_norm_eps)
        self.post_attention_layernorm = CenteredRMSNorm(
            args.hidden_size, args.post_norm_eps
        )
        self.pre_feedforward_layernorm = CenteredRMSNorm(
            args.hidden_size, args.rms_norm_eps
        )
        self.post_feedforward_layernorm = CenteredRMSNorm(
            args.hidden_size, args.post_norm_eps
        )
        self.is_sliding = args.layer_types[layer_idx] == "sliding_attention"

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        residual = x
        x = self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        residual, mlp_input = _prepare_mlp_input(
            residual,
            x,
            self.post_attention_layernorm.weight32(),
            self.pre_feedforward_layernorm.weight32(),
            self.post_attention_layernorm.eps,
            self.pre_feedforward_layernorm.eps,
        )
        return _finish_mlp(
            residual,
            self.mlp(mlp_input),
            self.post_feedforward_layernorm.weight32(),
            self.post_feedforward_layernorm.eps,
        )


class TextModel(nn.Module):
    def __init__(self, args: TextConfig):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.embed_norm = RMSNormNoScale(args.rms_norm_eps)
        self.layers = [DecoderLayer(args, idx) for idx in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.layer_types = args.layer_types
        self.sliding_window = args.sliding_window

        self.full_attention_idx = self.layer_types.index("full_attention")
        self.sliding_attention_idx = (
            self.layer_types.index("sliding_attention")
            if "sliding_attention" in self.layer_types
            else None
        )

    def __call__(
        self,
        inputs: Optional[mx.array],
        cache=None,
        inputs_embeds: Optional[mx.array] = None,
    ) -> mx.array:
        hidden_states = inputs_embeds
        if hidden_states is None:
            hidden_states = self.embed_norm(self.embed_tokens(inputs))
        if cache is None:
            cache = [None] * len(self.layers)

        full_mask = create_attention_mask(hidden_states, cache[self.full_attention_idx])
        sliding_mask = None
        if self.sliding_attention_idx is not None:
            sliding_mask = create_attention_mask(
                hidden_states,
                cache[self.sliding_attention_idx],
                window_size=self.sliding_window,
            )

        for layer, layer_cache in zip(self.layers, cache):
            mask = sliding_mask if layer.is_sliding else full_mask
            hidden_states = layer(hidden_states, mask=mask, cache=layer_cache)
        return self.norm(hidden_states)


class LanguageModel(nn.Module):
    # Keep default DFlash verification inside one 8-row Metal tile; 9 rows
    # spills into a second tile on Apple Silicon for one extra draft token.
    _omlx_mtp_max_verify_rows = 8

    def __init__(self, args: TextConfig):
        super().__init__()
        self.args = args
        self.config = args
        self.model_type = args.model_type
        self.model = TextModel(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self.final_logit_softcapping = args.final_logit_softcapping
        self.output_multiplier = args.output_multiplier

    def fuse_projections(self) -> int:
        """Fuse matching quantized projections per layer in place."""
        fused = 0
        norm_weights = []
        for layer in self.model.layers:
            if layer.self_attn.fuse_projections():
                fused += 1
            if layer.mlp.fuse_projections():
                fused += 1
            norm_weights.extend(
                (
                    layer.input_layernorm.weight32(),
                    layer.post_attention_layernorm.weight32(),
                    layer.pre_feedforward_layernorm.weight32(),
                    layer.post_feedforward_layernorm.weight32(),
                )
            )
        if norm_weights:
            mx.eval(*norm_weights)
        if fused:
            mx.clear_cache()
        return fused

    def __call__(
        self,
        inputs: Optional[mx.array] = None,
        cache=None,
        inputs_embeds: Optional[mx.array] = None,
        skip_logits: bool = False,
        **kwargs,
    ) -> LanguageModelOutput:
        if inputs is None:
            inputs = kwargs.get("input_ids")
        hidden_states = self.model(inputs, cache=cache, inputs_embeds=inputs_embeds)
        if skip_logits:
            return LanguageModelOutput(logits=None)
        logits = self.lm_head(hidden_states) * self.output_multiplier
        softcap = self.final_logit_softcapping
        logits = mx.tanh(logits / softcap) * softcap
        return LanguageModelOutput(logits=logits)

    @property
    def layers(self):
        return self.model.layers

    @property
    def head_dim(self):
        return self.args.head_dim

    @property
    def n_kv_heads(self):
        return self.args.num_key_value_heads

    def make_cache(self):
        return [
            (
                RotatingKVCache(max_size=self.args.sliding_window)
                if layer.is_sliding
                else KVCache()
            )
            for layer in self.layers
        ]
