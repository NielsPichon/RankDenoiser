import math

import torch
from torch import nn
from torch.nn import functional as F


class AdaNormScaling(nn.Module):
    def __init__(self, t_emb_dim: int, in_features: int):
        super().__init__()
        self.proj = nn.Linear(t_emb_dim, 6 * in_features)

    def forward(self, t: torch.Tensor):
        scaling = self.proj(t).unsqueeze(1)
        return torch.chunk(scaling, 6, -1)


class MLP(nn.Module):
    def __init__(self,
                 hidden_dim: int,
                 in_features: int,
                 drop_rate: float = 0.01):
        super().__init__()
        self.layer_1 = nn.Linear(in_features, hidden_dim)
        self.layer_2 = nn.Linear(hidden_dim, in_features)
        self.drop = nn.Dropout(drop_rate)

    def forward(self, x: torch.Tensor):
        out_1 = self.drop(F.relu(self.layer_1(x)))
        return self.layer_2(out_1)


class RankDiTBlock(nn.Module):
    def __init__(self,
                 embed_dim: int,
                 num_heads: int,
                 mlp_ratio: int,
                 t_embed_dim: int,
                 predict_B: bool,
                 drop_rate: float = 0.01,
                 use_rope: bool = False):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=embed_dim * num_heads,
                                         num_heads=num_heads,
                                         dropout=drop_rate,
                                         batch_first=True)
        self.norm1_a = nn.LayerNorm(embed_dim * num_heads)
        self.norm1_w = nn.LayerNorm(embed_dim * num_heads)
        self.norm2_a = nn.LayerNorm(embed_dim * num_heads)
        self.norm2_w = nn.LayerNorm(embed_dim * num_heads)
        self.norm_scaling_a = AdaNormScaling(t_embed_dim, embed_dim * num_heads)
        self.norm_scaling_w = AdaNormScaling(t_embed_dim, embed_dim * num_heads)
        self.proj_w = nn.Linear(embed_dim * num_heads,
                                embed_dim * num_heads * 3)
        self.proj_a = nn.Linear(embed_dim * num_heads,
                                embed_dim * num_heads * 3)
        self.mlp_a = MLP(embed_dim * num_heads * mlp_ratio,
                         embed_dim * num_heads,
                         drop_rate)
        self.mlp_w = MLP(embed_dim * num_heads * mlp_ratio,
                         embed_dim * num_heads,
                         drop_rate)
        if predict_B:
            self.norm1_b = nn.LayerNorm(embed_dim * num_heads)
            self.norm2_b = nn.LayerNorm(embed_dim * num_heads)
            self.norm_scaling_b = AdaNormScaling(
                t_embed_dim, embed_dim * num_heads)
            self.proj_b = nn.Linear(embed_dim * num_heads,
                                    embed_dim * num_heads * 3)
            self.mlp_b = MLP(embed_dim * num_heads * mlp_ratio,
                             embed_dim * num_heads,
                             drop_rate)
        if use_rope:
            self.rope = RoPE2D(embed_dim)
        else:
            self.rope = None
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.predict_B = predict_B

    def forward(self,
                a: torch.Tensor,
                b: torch.Tensor | None,
                w: torch.Tensor,
                t: torch.Tensor):
        # a shape (Batch, seq, embed * head)
        adaScales_a = self.norm_scaling_a(t)
        adaScales_w = self.norm_scaling_w(t)
        normalized_a = self.norm1_a(a) * adaScales_a[0] + adaScales_a[1]
        normalized_w = self.norm1_w(w) * adaScales_w[0] + adaScales_w[1]

        if self.predict_B:
            adaScales_b = self.norm_scaling_b(t)
            normalized_b = self.norm1_b(b) * adaScales_b[0] + adaScales_b[1]

        seq_len_a = normalized_a.shape[-2]
        seq_len_w = normalized_w.shape[-2]

        qa, ka, va = torch.chunk(self.proj_a(normalized_a), 3, -1)
        qw, kw, vw = torch.chunk(self.proj_w(normalized_w), 3, -1)

        if self.predict_B:
            qb, kb, vb = torch.chunk(self.proj_b(normalized_b), 3, -1)

        if self.rope is not None:
            qw = self.rope(qw, self.num_heads)
            qa = self.rope(qa, self.num_heads)
            ka = self.rope(ka, self.num_heads)
            kw = self.rope(kw, self.num_heads)
            if self.predict_B:
                qb = self.rope(qb, self.num_heads)
                kb = self.rope(kb, self.num_heads)

        q = torch.cat([qa, qw], dim=-2)
        k = torch.cat([ka, kw], dim=-2)
        v = torch.cat([va, vw], dim=-2)

        if self.predict_B:
            q = torch.cat([q, qb], dim=-2)
            k = torch.cat([k, kb], dim=-2)
            v = torch.cat([v, vb], dim=-2)

        attn, _ = self.mha(q, k, v)
        gated_attn_a = adaScales_a[2] * attn[:, :seq_len_a]
        gated_attn_w = adaScales_w[2] * attn[:, seq_len_a:seq_len_w + seq_len_a]

        gated_attn_a = gated_attn_a + a
        gated_attn_w = gated_attn_w + w

        if self.predict_B:
            gated_attn_b = adaScales_b[2] * attn[:, seq_len_w + seq_len_a:]
            gated_attn_b = gated_attn_b + b

        norm_attn_w = (
            self.norm2_w(gated_attn_w) * adaScales_w[3] + adaScales_w[4])
        norm_attn_a = (
            self.norm2_a(gated_attn_a) * adaScales_a[3] + adaScales_a[4])
        proj_a = self.mlp_a(norm_attn_a)
        proj_w = self.mlp_w(norm_attn_w)

        if self.predict_B:
            norm_attn_b = (
                self.norm2_b(gated_attn_b) * adaScales_b[3] + adaScales_b[4])
            proj_b = self.mlp_b(norm_attn_b)

        gated_proj_a = proj_a * adaScales_a[5]
        gated_proj_w = proj_w * adaScales_w[5]

        gated_proj_w = gated_proj_w + w
        gated_proj_a = gated_proj_a + a

        if self.predict_B:
            gated_proj_b = proj_b * adaScales_b[5]
            gated_proj_b = gated_proj_b + b
        else:
            gated_proj_b = None

        return gated_proj_a, gated_proj_b, gated_proj_w


class SineEmbedding(nn.Module):
    def __init__(self, period: float = 1):
        super().__init__()
        self.angular_speed = 2 * torch.pi / period

    def forward(self, t: torch.Tensor):
        return torch.sin(t * self.angular_speed)


class PositionalEmbedding2D(nn.Module):
    def forward(self, x: torch.Tensor):
        pos_x = torch.arange(0, x.shape[-2], device=x.device, dtype=x.dtype)
        pos_y = torch.arange(0, x.shape[-1], device=x.device, dtype=x.dtype)
        return x + (torch.cos(pos_x).reshape((1, 1, 1, -1))
                    * torch.cos(pos_y).reshape((1, 1, -1, 1)))

class RoPE2D(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        if embed_dim % 4 != 0:
            raise ValueError("Embedding dimension must be a multiple of 4")

    def forward(self, x: torch.Tensor, num_heads: int):
        # x should have shape (Batch size, Seq len, Embed size)
        batch, seq_len, embed = x.shape

        rot = x.reshape(
            (batch, seq_len, embed // num_heads, num_heads)
        ).permute((0, 3, 1, 2)).reshape(
            (batch * num_heads, seq_len, embed // num_heads))

        part_dim = rot.shape[-1] // 2

        x_pos = torch.arange(seq_len, device=x.device)[:, None]

        freqs = torch.exp(
            -torch.arange(0, part_dim, 2, device=x.device)
            * math.log(10000.0) / part_dim
        )

        angles = freqs[None, :] * x_pos # (seq_len, part_dim // 2)
        angles = angles.repeat_interleave(2, dim=-1) # (seq_len, part_dim)
        angles = angles.unsqueeze(0) # (1, seq_len, part_dim)

        x_part = rot[:, :, :part_dim]
        y_part = rot[:, :, part_dim:]

        x_rotate_half = torch.zeros_like(x_part)
        x_rotate_half[:, :, ::2]  = -x_part[:, :, 1::2]
        x_rotate_half[:, :, 1::2] =  x_part[:, :, ::2]

        y_rotate_half = torch.zeros_like(y_part)
        y_rotate_half[:, :, ::2]  = -y_part[:, :, 1::2]
        y_rotate_half[:, :, 1::2] =  y_part[:, :, ::2]

        x_rot = angles.cos() * x_part + angles.sin() * x_rotate_half
        y_rot = angles.cos() * y_part + angles.sin() * y_rotate_half

        rotated = torch.cat([x_rot, y_rot], dim=-1)

        return rotated.reshape(
            (batch, num_heads, seq_len, embed // num_heads)
        ).permute((0, 2, 1, 3)).reshape(x.shape)


class RankDenoiserDiT(nn.Module):
    def __init__(self,
                 patch_dim: int,
                 num_layers: int,
                 embed_dim: int,
                 num_attn_heads: int,
                 t_embed_dim: int,
                 max_rank: int,
                 use_rope: bool,
                 predict_B: bool,
                 mlp_ratio: float = 4,
                 drop_rate: float = 0.01):
        super().__init__()
        self.layers = nn.ModuleList(
            RankDiTBlock(embed_dim,
                num_heads=num_attn_heads,
                mlp_ratio=mlp_ratio,
                t_embed_dim=t_embed_dim,
                predict_B=predict_B,
                drop_rate=drop_rate,
                use_rope=use_rope)
            for _ in range(num_layers)
        )
        self.sine_emb = SineEmbedding()
        self.pos_embed = PositionalEmbedding2D()
        self.t_embed = nn.Linear(1, t_embed_dim)
        self.weight_embedding = nn.Conv2d(
            1, embed_dim * num_attn_heads, patch_dim, stride=patch_dim)
        self.a_embeddings = nn.Conv2d(
            1, embed_dim * num_attn_heads, patch_dim, stride=patch_dim)

        if predict_B:
            self.b_embeddings = nn.Conv2d(
                1, embed_dim * num_attn_heads, patch_dim, stride=patch_dim)

        self.w_proj = nn.Linear(
            embed_dim * num_attn_heads, embed_dim * num_attn_heads)
        self.a_proj = nn.Linear(
            embed_dim * num_attn_heads, embed_dim * num_attn_heads)
        if predict_B:
            self.b_proj = nn.Linear(
                embed_dim * num_attn_heads, embed_dim * num_attn_heads)

        self.final_projection = nn.Linear(embed_dim * num_attn_heads,
                                          patch_dim * patch_dim)
        if predict_B:
            self.final_projection_b = nn.Linear(embed_dim * num_attn_heads,
                                                patch_dim * patch_dim)

        self.r_classifier = nn.Linear(embed_dim * num_attn_heads, max_rank)
        self.hidden_dim = embed_dim * num_attn_heads

        self.rank_token = nn.Parameter(
            torch.randn(1, 1, embed_dim * num_attn_heads))

        self.predict_B = predict_B

    def forward(self,
                a: torch.Tensor,
                w: torch.Tensor,
                t: torch.Tensor,
                b: torch.Tensor | None) -> tuple[torch.Tensor,
                                                 torch.Tensor | None,
                                                 torch.Tensor]:
        batch_size = w.shape[0]

        # linear embeddings
        t_emb = self.t_embed(self.sine_emb(t))
        w_emb = self.weight_embedding(w.unsqueeze(1)) # shape (B, Hidden, W_w, H_w)
        a_emb = self.a_embeddings(a.unsqueeze(1)) # shape (B, Hidden, W_a, H_a)

        # positional embedding
        w_emb = self.pos_embed(w_emb)
        w_emb = w_emb.reshape(
            (batch_size, self.hidden_dim, -1)
        ).permute((0, 2, 1)) # (B, seq, hidden)

        a_emb = self.pos_embed(a_emb)
        a_emb = a_emb.reshape(
            (batch_size, self.hidden_dim, -1)
        ).permute((0, 2, 1)) # (B, seq, hidden)

        a_seq_len = a_emb.shape[1]

        if self.predict_B:
            if b is None:
                raise ValueError("B was not provided")
            b_emb = self.b_embeddings(b.unsqueeze(1)) # shape (B, Hidden, W_a, H_a)
            b_emb = self.pos_embed(b_emb)
            b_emb = b_emb.reshape(
                (batch_size, self.hidden_dim, -1)
            ).permute((0, 2, 1)) # (B, seq, hidden)

        # add a learnable rank token.
        rank_token = self.rank_token.expand(batch_size, -1, -1)
        a_emb = torch.cat([a_emb, rank_token], dim=1)
        w_emb = torch.cat([w_emb, rank_token], dim=1)

        a_proj = self.a_proj(a_emb)
        w_proj = self.w_proj(w_emb)

        if self.predict_B:
            b_emb = torch.cat([b_emb, rank_token], dim=1)
            b_proj = self.b_proj(b_emb)
        else:
            b_proj = None

        for dit_block in self.layers:
            a_proj, b_proj, w_proj = dit_block(a_proj, b_proj, w_proj, t_emb)

        v_pred = self.final_projection(a_proj[:, :-1])

        r_token = a_proj[:, -1] + w_proj[:, -1]
        if self.predict_B:
            r_token = r_token + b_proj[:, -1]
            r_token = r_token * 0.33
        else:
            r_token = r_token * 0.5
        r_pred = self.r_classifier(r_token)

        if not self.predict_B:
            return v_pred.view_as(a), None, r_pred

        v_b_pred = self.final_projection_b(b_proj[:, :-1])
        return v_pred.view_as(a), v_b_pred.view_as(b), r_pred

def print_model_with_params(model):
    def fmt(n):
        if n >= 1_000_000: return f"{n/1_000_000:.2f}M"
        if n >= 1_000:     return f"{n/1_000:.1f}K"
        return str(n)

    def recurse(module, prefix="", name="", is_last=True):
        children = list(module.named_children())
        total_params = sum(p.numel() for p in module.parameters())
        own_params   = total_params - sum(p.numel() for _, c
                                          in children for p in c.parameters())

        connector = ("└─ " if is_last else "├─ ") if name else ""
        label     = f"({name}): " if name else ""
        class_str = module.__class__.__name__
        param_str = f"  [{fmt(total_params)}]" if total_params else ""
        own_str   = (f"  (own: {fmt(own_params)})"
                     if own_params > 0 and children else "")

        print(f"{prefix}{connector}{label}{class_str}{param_str}{own_str}")

        child_prefix = (prefix + ("   " if is_last else "│  ")
                        if name else prefix)
        for i, (child_name, child) in enumerate(children):
            recurse(child, child_prefix, child_name,
                    is_last=(i == len(children) - 1))

    recurse(model)
    total = sum(p.numel() for p in model.parameters())
    print(f"\nTotal: {fmt(total)} parameters")
