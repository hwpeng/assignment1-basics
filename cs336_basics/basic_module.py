import torch
import torch.nn as nn
from einops import einsum, rearrange
import math

class Linear(nn.Module):
    def __init__(self, 
                 in_features: int, 
                 out_features: int, 
                 device: torch.device | None = None, 
                 dtype: torch.dtype | None = None):
        super().__init__()

        self.W = nn.Parameter(torch.empty((out_features, in_features), dtype=dtype, device=device))
        std = math.sqrt(2/(in_features + out_features))
        torch.nn.init.trunc_normal_(self.W, mean=0, std=std, a=-3*std, b=3*std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(x, self.W, "... d_in, d_out d_in -> ... d_out")

class Embedding(nn.Module):
    def __init__(self, 
                 num_embeddings: int, 
                 embedding_dim: int, 
                 device: torch.device | None = None, 
                 dtype: torch.dtype | None = None):
        super().__init__()

        self.W = nn.Parameter(torch.empty((num_embeddings, embedding_dim), dtype=dtype, device=device))
        torch.nn.init.trunc_normal_(self.W, mean=0, std=1, a=-3, b=3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.W[token_ids]

class RMSNorm(nn.Module):
    def __init__(self, 
                 d_model: int, 
                 eps: float = 1e-5, 
                 device: torch.device | None = None, 
                 dtype: torch.dtype | None = None):
        super().__init__()

        self.W = nn.Parameter(torch.empty((d_model), dtype=dtype, device=device))
        torch.nn.init.constant_(self.W,  1.0)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        result = x * self.W / rms
        return result.to(in_dtype)

class SwiGLU(nn.Module):
    def __init__(self, 
                 d_model: int, 
                 d_ff: int, 
                 device: torch.device | None = None, 
                 dtype: torch.dtype | None = None):
        super().__init__()

        self.ln1 = Linear(in_features=d_model,out_features=d_ff, device=device, dtype=dtype)
        self.ln2 = Linear(in_features=d_model,out_features=d_ff, device=device, dtype=dtype)
        self.ln3 = Linear(in_features=d_ff,out_features=d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w1x = self.ln1.forward(x)
        silu = w1x * torch.sigmoid(w1x)
        w3x = self.ln2.forward(x)
        x = silu * w3x
        return self.ln3.forward(x)

class RoPE(nn.Module):
    def __init__(self, 
                 theta: float,
                 d_k: int, 
                 max_seq_len: int, 
                 device: torch.device | None = None):
        super().__init__()

        assert d_k % 2 == 0
        pair_idx = torch.arange(d_k // 2, device=device)
        angle_inc = 1.0 / (theta ** (2 * pair_idx / d_k)) # (d_k//2, )
        pos = torch.arange(max_seq_len, device=device)  # (max_seq_len,)
        angles = einsum(pos, angle_inc, "a , b -> a b")  # max_seq_len, d_k//2
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # x (.., seq_len, d_k)
        a = x[..., 0::2]  # (..., seq_len, d_k // 2)
        b = x[..., 1::2]  # (..., seq_len, d_k // 2)
        cos = self.cos[token_positions] # (..., seq_len, d//2)
        sin = self.sin[token_positions]
        acos = einsum(a, cos, "... a b, ... a b -> ... a b")
        bcos = einsum(b, cos, "... a b, ... a b -> ... a b")
        asin = einsum(a, sin, "... a b, ... a b -> ... a b")
        bsin = einsum(b, sin, "... a b, ... a b -> ... a b")
        ap = acos - bsin
        bp = asin + bcos
        pair = torch.stack((ap, bp), dim=-1) # stack the last dim -> (..., seq_len, d_k // 2, 2) 

        return pair.flatten(start_dim=-2)


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    max_val = torch.amax(x, dim=dim, keepdim=True)
    x = x - max_val 
    x_exp = torch.exp(x)
    x_exp_sum = torch.sum(x_exp, dim=dim, keepdim=True)
    return x_exp / x_exp_sum

def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, 
                                 mask: torch.Tensor | None = None):
    dk = q.shape[-1]
    s = einsum(q, k, "... q_len dk, ... k_len dk -> ... q_len k_len") / math.sqrt(dk)
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    s = softmax(s, dim=-1)
    return einsum(s, v, "... q_len k_len, ... k_len dv -> ... q_len dv")

class multihead_self_attention(nn.Module):
    def __init__(self, 
                 d_model: int, 
                 num_heads: int,
                 rope: nn.Module | None = None,
                 device: torch.device | None = None, 
                 dtype: torch.dtype | None = None):
        super().__init__()

        self.q_proj = Linear(in_features=d_model,out_features=d_model, device=device, dtype=dtype)
        self.k_proj = Linear(in_features=d_model,out_features=d_model, device=device, dtype=dtype)
        self.v_proj = Linear(in_features=d_model,out_features=d_model, device=device, dtype=dtype)
        self.o_proj = Linear(in_features=d_model,out_features=d_model, device=device, dtype=dtype)

        self.d_head = d_model // num_heads
        self.num_heads = num_heads
        self.rope = rope


    def forward(self, x: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)
        Q = rearrange(Q, "... seq_len (num_heads d_head) -> ... num_heads seq_len d_head", num_heads = self.num_heads, d_head = self.d_head)
        K = rearrange(K, "... seq_len (num_heads d_head) -> ... num_heads seq_len d_head", num_heads = self.num_heads, d_head = self.d_head)
        V = rearrange(V, "... seq_len (num_heads d_head) -> ... num_heads seq_len d_head", num_heads = self.num_heads, d_head = self.d_head)
        if self.rope != None:
            assert pos != None
            pos = pos.unsqueeze(-2) # add the head dim to pos
            Q = self.rope.forward(Q, pos)
            K = self.rope.forward(K, pos)
        mask = torch.tril(torch.ones(x.shape[-2], x.shape[-2], dtype=torch.bool, device=x.device))
        attn = scaled_dot_product_attention(Q, K, V, mask)
        attn = rearrange(attn, "... num_heads seq_len d_head -> ... seq_len (num_heads d_head)", num_heads = self.num_heads, d_head = self.d_head)
        return self.o_proj(attn)


class transformer_block(nn.Module):
    def __init__(self, 
                 d_model: int, 
                 num_heads: int,
                 d_ff: int,
                 max_seq_len: int,
                 theta: float,
                 device: torch.device | None = None, 
                 dtype: torch.dtype | None = None):
        super().__init__()
        rope = RoPE(theta, d_model//num_heads, max_seq_len, device=device)
        self.msa = multihead_self_attention(d_model, num_heads, rope, device=device, dtype=dtype)
        self.rmsnorm1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.rmsnorm2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.swiglu = SwiGLU(d_ff=d_ff, d_model=d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = self.rmsnorm1.forward(x)
        x = x + self.msa.forward(norm_x, torch.arange(x.shape[-2], device=x.device))
        norm_x = self.rmsnorm2.forward(x)
        x = x + self.swiglu.forward(norm_x)
        return x


class transformer_lm(nn.Module):
    def __init__(self, 
                 vocab_size: int,
                 context_length: int,
                 num_layers: int,
                 d_model: int, 
                 num_heads: int,
                 d_ff: int,
                 theta: float,
                 device: torch.device | None = None, 
                 dtype: torch.dtype | None = None):
        super().__init__()
        self.embedding = Embedding(num_embeddings=vocab_size, embedding_dim=d_model)
        self.layers = nn.ModuleList([
            transformer_block(d_model, num_heads, d_ff, context_length, theta, device, dtype) for _ in range(num_layers)
            ])
        self.output_norm = RMSNorm(d_model, device=device, dtype=dtype)
        self.output_liner = Linear(in_features=d_model, out_features=vocab_size, device=device, dtype=dtype)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding.forward(x)
        for layer in self.layers:
            x = layer.forward(x)
        x = self.output_norm(x)
        x = self.output_liner(x)
        return x 
