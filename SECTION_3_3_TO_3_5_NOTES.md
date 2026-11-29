# Section 3.3–3.5: Transformer notes

These notes follow `cs336_basics/basic_module.py` and the assignment's Transformer architecture.

## Parameters, linear layers, and embeddings

- `nn.Module` tracks parameters and submodules. Call `super().__init__()` before assigning them; it does not initialize the layer's weights. `nn.Parameter` registers a trainable tensor. `torch.empty` allocates a tensor with unspecified values, so initialize it before use.
- A linear layer stores `W` with shape `(d_out, d_in)`. For a column vector, `y = W x`. Batched inputs with shape `(..., d_in)` produce `(..., d_out)`.
- Linear weights use a truncated normal with mean 0, standard deviation `sqrt(2 / (d_in + d_out))`, and bounds ±3 standard deviations. Embedding weights use mean 0, standard deviation 1, and bounds ±3. RMSNorm gains start at 1. The different scales reflect different operations: a lookup selects a row, while a linear output sums contributions from many inputs.
- An embedding table has shape `(vocab_size, d_model)`. Indexing it with token IDs of shape `(..., seq_len)` returns `(..., seq_len, d_model)`. Each index is replaced by the corresponding row. The final vocabulary projection produces logits; in this model it has separate weights from the input embedding. Some architectures tie them.
- Test adapters connect the provided tests to our implementations. Tests may replace initialized weights with known values to check the forward computation, so passing a forward test alone does not verify initialization.

## RMSNorm and SwiGLU

- RMSNorm normalizes each token independently over its last dimension: `rms = sqrt(mean(x**2, dim=-1, keepdim=True) + eps)`, then applies a trainable gain of shape `(d_model,)`. Upcast the input to float32 for the calculation and return the original dtype. `keepdim=True` leaves a size-1 feature axis so the result broadcasts across features.
- SwiGLU computes `W2(SiLU(W1 x) * W3 x)`, with element-wise multiplication and `SiLU(z) = z * sigmoid(z)`. `W1` and `W3` project `d_model` to `d_ff`; `W2` projects back. In our code `ln1`, `ln2`, and `ln3` correspond to the formula's W1, W3, and W2, respectively.

## Position and RoPE

- Without positional information or a causal mask, attention is permutation equivariant: reordering input tokens reorders their outputs. A causal mask itself conveys some ordering information, so it is too strong to claim a causal model without positional encoding must give identical predictions for every reordered sequence.
- Relative position describes an offset and direction between tokens. RoPE applies position-dependent rotations to Q and K, after the head split and before their dot product; it does not rotate V. For fixed original Q and K, the effect of those rotations on their dot product depends on the relative position.
- Think of each pair `(a, b)` as a 2D vector. At angle `t`, its rotated pair is `(a*cos(t) - b*sin(t), a*sin(t) + b*cos(t))`. A high-dimensional vector is divided into adjacent pairs, each with a different angle increment. Different increments give information at different scales; they do not guarantee unique positions forever.
- With zero-based pair index `j`, position `i`, and head dimension `d_k`, the angle is `i / theta**(2*j/d_k)`. The outer product of positions and pair increments creates an angle table of shape `(max_seq_len, d_k // 2)`. Cache sine and cosine as non-trainable buffers; `persistent=False` omits them from the state dict.
- `table[token_positions]` selects one table row per position, preserving the shape of the position tensor and appending the row shape. Position IDs need not start at zero. When Q has shape `(batch, heads, seq_len, d_head)` and positions have shape `(batch, seq_len)`, insert a size-1 head axis with `pos.unsqueeze(-2)` before lookup so positions broadcast over heads.
- `x[..., 0::2]` and `x[..., 1::2]` select the two elements of every pair. Stack rotated elements on a new last axis and flatten the final two axes to restore their interleaved order. `einsum` output must preserve `...` if leading dimensions should remain.

## Softmax, attention, and the full model

- Softmax is unchanged when the same constant is added to all scores: the common exponential factor cancels. Subtracting the maximum before exponentiating limits overflow. Reductions with `keepdim=True` broadcast automatically; explicit `expand` is unnecessary.
- Scaled dot-product attention is `softmax(Q K^T / sqrt(d_k)) V`. Apply the optional mask before softmax: in this assignment `True` means allowed, and `False` is replaced by negative infinity. `None` means no mask. The causal mask is lower triangular including the diagonal, allowing each token to attend to itself and earlier tokens.
- Split projected Q, K, and V from `(..., seq_len, d_model)` into `(..., num_heads, seq_len, d_head)`, where `d_head = d_model / num_heads`. After attention, combine heads and apply the output projection.
- A pre-norm block uses residuals around each sublayer: `x = x + attention(norm1(x))`, then `x = x + ffn(norm2(x))`. The residual carries the unnormalized input to each sublayer.
- The language model performs token lookup, applies its blocks in order, then final RMSNorm and vocabulary projection. `nn.ModuleList` tracks the separate blocks and their parameters. Return logits; do not apply final softmax for the assignment's model interface.

## Resource accounting

For context length `n`, model width `d`, FFN width `f`, layers `L`, and vocabulary size `V`, the parameter count for this untied, bias-free architecture is `2*V*d + L*(4*d*d + 3*d*f + 2*d) + d`. Float32 uses 4 bytes per parameter. GPT-2 XL's specified configuration requires about 6.11 GiB for parameters alone.

Counting 2 FLOPs per multiply–accumulate, the forward matrix multiplies are: projections `L*8*n*d*d`, attention `L*4*n*n*d`, SwiGLU `L*6*n*d*f`, and vocabulary projection `2*n*d*V`. Embedding lookup and RoPE's element-wise operations are not matrix multiplies. With the assignment's XL settings, total FLOPs are about 3.52 T at context 1024 and 133.58 T at context 16384. Attention rises from about 9.2% to 61.7% because its matrix multiplies scale quadratically with context length.
