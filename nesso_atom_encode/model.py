"""Nesso-1 input embedder, vendored for torch-only inference."""

from __future__ import annotations

from functools import partial

import torch
from torch import Tensor, nn, sigmoid
from torch.nn import LayerNorm, Linear, Module, ModuleList, Sequential
from torch.nn.functional import one_hot

NUM_TOKENS = 33
NUM_ELEMENTS = 128


def final_init_(weights: Tensor) -> None:
    with torch.no_grad():
        weights.fill_(0.0)


LinearNoBias = partial(Linear, bias=False)


def default(value, fallback):
    return fallback if value is None else value


class SwiGLU(Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(gates) * x


class AttentionPairBias(nn.Module):
    def __init__(
        self,
        c_s: int,
        c_z: int | None = None,
        num_heads: int | None = None,
        inf: float = 1e6,
        compute_pair_bias: bool = True,
    ) -> None:
        super().__init__()
        assert c_s % num_heads == 0
        self.c_s = c_s
        self.num_heads = num_heads
        self.head_dim = c_s // num_heads
        self.inf = inf
        self.proj_q = nn.Linear(c_s, c_s)
        self.proj_k = nn.Linear(c_s, c_s, bias=False)
        self.proj_v = nn.Linear(c_s, c_s, bias=False)
        self.proj_g = nn.Linear(c_s, c_s, bias=False)
        self.compute_pair_bias = compute_pair_bias
        if compute_pair_bias:
            self.proj_z = nn.Sequential(
                nn.LayerNorm(c_z),
                nn.Linear(c_z, num_heads, bias=False),
            )
        else:
            self.proj_z = nn.Identity()
        self.proj_o = nn.Linear(c_s, c_s, bias=False)
        final_init_(self.proj_o.weight)

    def forward(
        self,
        s: Tensor,
        z: Tensor,
        mask: Tensor,
        k_in: Tensor | None = None,
        multiplicity: int = 1,
    ) -> Tensor:
        batch = s.shape[0]
        if k_in is None:
            k_in = s
        q = self.proj_q(s).view(batch, -1, self.num_heads, self.head_dim)
        k = self.proj_k(k_in).view(batch, -1, self.num_heads, self.head_dim)
        v = self.proj_v(k_in).view(batch, -1, self.num_heads, self.head_dim)
        bias = self.proj_z(z)
        bias = bias.permute(0, 3, 1, 2)
        if multiplicity > 1:
            bias = bias.repeat_interleave(multiplicity, 0)
        g = self.proj_g(s).sigmoid()
        with torch.autocast("cuda", enabled=False):
            attn = torch.einsum("bihd,bjhd->bhij", q.float(), k.float())
            attn = attn / (self.head_dim**0.5) + bias.float()
            attn = attn + (1 - mask[:, None, None].float()) * -self.inf
            attn = attn.softmax(dim=-1)
            out = torch.einsum("bhij,bjhd->bihd", attn, v.float()).to(v.dtype)
        out = out.reshape(batch, -1, self.c_s)
        return self.proj_o(g * out)


class AdaLN(Module):
    def __init__(self, dim, dim_single_cond):
        super().__init__()
        self.a_norm = LayerNorm(dim, elementwise_affine=False, bias=False)
        self.s_norm = LayerNorm(dim_single_cond, bias=False)
        self.s_scale = Linear(dim_single_cond, dim)
        self.s_bias = LinearNoBias(dim_single_cond, dim)

    def forward(self, a, s):
        a = self.a_norm(a)
        s = self.s_norm(s)
        return sigmoid(self.s_scale(s)) * a + self.s_bias(s)


class ConditionedTransitionBlock(Module):
    def __init__(self, dim_single, dim_single_cond, expansion_factor=2):
        super().__init__()
        self.adaln = AdaLN(dim_single, dim_single_cond)
        dim_inner = int(dim_single * expansion_factor)
        self.swish_gate = Sequential(
            LinearNoBias(dim_single, dim_inner * 2),
            SwiGLU(),
        )
        self.a_to_b = LinearNoBias(dim_single, dim_inner)
        self.b_to_a = LinearNoBias(dim_inner, dim_single)
        output_projection_linear = Linear(dim_single_cond, dim_single)
        nn.init.zeros_(output_projection_linear.weight)
        nn.init.constant_(output_projection_linear.bias, -2.0)
        self.output_projection = nn.Sequential(output_projection_linear, nn.Sigmoid())

    def forward(self, a, s):
        a = self.adaln(a, s)
        b = self.swish_gate(a) * self.a_to_b(a)
        return self.output_projection(s) * self.b_to_a(b)


class DiffusionTransformerLayer(Module):
    def __init__(
        self,
        heads: int,
        dim: int = 384,
        dim_single_cond: int | None = None,
        post_layer_norm: bool = False,
    ):
        super().__init__()
        dim_single_cond = default(dim_single_cond, dim)
        self.adaln = AdaLN(dim, dim_single_cond)
        self.pair_bias_attn = AttentionPairBias(
            c_s=dim, num_heads=heads, compute_pair_bias=False
        )
        self.output_projection_linear = Linear(dim_single_cond, dim)
        nn.init.zeros_(self.output_projection_linear.weight)
        nn.init.constant_(self.output_projection_linear.bias, -2.0)
        self.output_projection = nn.Sequential(
            self.output_projection_linear, nn.Sigmoid()
        )
        self.transition = ConditionedTransitionBlock(
            dim_single=dim, dim_single_cond=dim_single_cond
        )
        self.post_lnorm = nn.LayerNorm(dim) if post_layer_norm else nn.Identity()

    def forward(self, a, s, bias=None, mask=None, to_keys=None, multiplicity=1):
        b = self.adaln(a, s)
        k_in = b
        if to_keys is not None:
            k_in = to_keys(b)
            mask = to_keys(mask.unsqueeze(-1)).squeeze(-1)
        b = self.pair_bias_attn(
            s=b,
            z=bias,
            mask=mask,
            k_in=k_in,
            multiplicity=multiplicity,
        )
        b = self.output_projection(s) * b
        a = a + b
        a = a + self.transition(a, s)
        return self.post_lnorm(a)


class DiffusionTransformer(Module):
    def __init__(
        self,
        depth,
        heads,
        dim=384,
        dim_single_cond=None,
        pair_bias_attn=True,
        activation_checkpointing=False,
        post_layer_norm=False,
    ):
        super().__init__()
        self.activation_checkpointing = activation_checkpointing
        dim_single_cond = default(dim_single_cond, dim)
        self.pair_bias_attn = pair_bias_attn
        self.layers = ModuleList(
            [
                DiffusionTransformerLayer(heads, dim, dim_single_cond, post_layer_norm)
                for _ in range(depth)
            ]
        )

    def forward(
        self,
        a,
        s,
        bias=None,
        mask=None,
        to_keys=None,
        multiplicity=1,
    ):
        if self.pair_bias_attn:
            batch, n_q, n_k, dim = bias.shape
            n_layers = len(self.layers)
            bias = bias.view(batch, n_q, n_k, n_layers, dim // n_layers)
        for i, layer in enumerate(self.layers):
            bias_l = bias[:, :, :, i] if self.pair_bias_attn else None
            a = layer(a, s, bias_l, mask, to_keys, multiplicity)
        return a


class AtomTransformer(Module):
    def __init__(self, attn_window_queries, attn_window_keys, **kwargs):
        super().__init__()
        self.attn_window_queries = attn_window_queries
        self.attn_window_keys = attn_window_keys
        self.diffusion_transformer = DiffusionTransformer(**kwargs)

    def forward(self, q, c, bias, to_keys, mask, multiplicity=1):
        width = self.attn_window_queries
        height = self.attn_window_keys
        batch, n_atoms, dim = q.shape
        n_windows = n_atoms // width
        q = q.view((batch * n_windows, width, -1))
        c = c.view((batch * n_windows, width, -1))
        mask = mask.view(batch * n_windows, width)
        bias = bias.repeat_interleave(multiplicity, 0)
        bias = bias.view((bias.shape[0] * n_windows, width, height, -1))

        def to_keys_new(x):
            return to_keys(x.view(batch, n_windows * width, -1)).view(
                batch * n_windows, height, -1
            )

        q = self.diffusion_transformer(
            a=q,
            s=c,
            bias=bias,
            mask=mask.float(),
            to_keys=to_keys_new,
            multiplicity=1,
        )
        return q.view((batch, n_windows * width, dim))


def get_indexing_matrix(K, W, H, device):
    assert W % 2 == 0
    assert H % (W // 2) == 0
    h = H // (W // 2)
    assert h % 2 == 0
    arange = torch.arange(2 * K, device=device)
    index = ((arange.unsqueeze(0) - arange.unsqueeze(1)) + h // 2).clamp(
        min=0, max=h + 1
    )
    index = index.view(K, 2, 2 * K)[:, 0, :]
    onehot = one_hot(index, num_classes=h + 2)[..., 1:-1].transpose(1, 0)
    return onehot.reshape(2 * K, h * K).float()


def single_to_keys(single, indexing_matrix, W, H):
    batch, n_atoms, dim = single.shape
    n_windows = n_atoms // W
    single = single.view(batch, 2 * n_windows, W // 2, dim)
    return torch.einsum("b j i d, j k -> b k i d", single, indexing_matrix).reshape(
        batch, n_windows, H, dim
    )


class AtomEncoder(Module):
    def __init__(
        self,
        atom_s,
        atom_z,
        token_s,
        token_z,
        atoms_per_window_queries,
        atoms_per_window_keys,
        atom_feature_dim,
        use_no_atom_char: bool = False,
        add_additional_atom_features: bool = False,
    ):
        super().__init__()
        self.embed_atom_features = Linear(atom_feature_dim, atom_s)
        self.embed_atompair_ref_pos = LinearNoBias(3, atom_z)
        self.embed_atompair_ref_dist = LinearNoBias(1, atom_z)
        self.embed_atompair_mask = LinearNoBias(1, atom_z)
        self.atoms_per_window_queries = atoms_per_window_queries
        self.atoms_per_window_keys = atoms_per_window_keys
        self.use_no_atom_char = use_no_atom_char
        self.add_additional_atom_features = add_additional_atom_features
        self.c_to_p_trans_k = nn.Sequential(nn.ReLU(), LinearNoBias(atom_s, atom_z))
        final_init_(self.c_to_p_trans_k[1].weight)
        self.c_to_p_trans_q = nn.Sequential(nn.ReLU(), LinearNoBias(atom_s, atom_z))
        final_init_(self.c_to_p_trans_q[1].weight)
        self.p_mlp = nn.Sequential(
            nn.ReLU(),
            LinearNoBias(atom_z, atom_z),
            nn.ReLU(),
            LinearNoBias(atom_z, atom_z),
            nn.ReLU(),
            LinearNoBias(atom_z, atom_z),
        )
        final_init_(self.p_mlp[5].weight)

    def forward(self, feats):
        with torch.autocast("cuda", enabled=False):
            batch, n_atoms, _ = feats["ref_pos"].shape
            atom_mask = feats["atom_pad_mask"].bool()
            atom_ref_pos = feats["ref_pos"]
            atom_uid = feats["ref_space_uid"]
            atom_feats = [atom_ref_pos, feats["ref_element"]]
            if not self.use_no_atom_char:
                atom_feats.append(
                    feats["ref_atom_name_chars"].reshape(batch, n_atoms, 4 * 64)
                )
            if self.add_additional_atom_features:
                atom_feats.append(feats["ref_charge"].unsqueeze(-1))
                atom_feats.append(feats["ref_chirality"].unsqueeze(-1))
                atom_feats.append(feats["ref_hybridization"].unsqueeze(-1))
            atom_feats = torch.cat(atom_feats, dim=-1)
            c = self.embed_atom_features(atom_feats)

            width, height = self.atoms_per_window_queries, self.atoms_per_window_keys
            batch, n_atoms = c.shape[:2]
            n_windows = n_atoms // width
            keys_indexing_matrix = get_indexing_matrix(
                n_windows, width, height, c.device
            )
            to_keys = partial(
                single_to_keys,
                indexing_matrix=keys_indexing_matrix,
                W=width,
                H=height,
            )

            atom_ref_pos_queries = atom_ref_pos.view(batch, n_windows, width, 1, 3)
            atom_ref_pos_keys = to_keys(atom_ref_pos).view(
                batch, n_windows, 1, height, 3
            )
            delta = atom_ref_pos_keys - atom_ref_pos_queries
            dist_norm = torch.sum(delta * delta, dim=-1, keepdim=True)
            dist_norm = 1 / (1 + dist_norm)

            atom_mask_queries = atom_mask.view(batch, n_windows, width, 1)
            atom_mask_keys = (
                to_keys(atom_mask.unsqueeze(-1).float())
                .view(batch, n_windows, 1, height)
                .bool()
            )
            atom_uid_queries = atom_uid.view(batch, n_windows, width, 1)
            atom_uid_keys = (
                to_keys(atom_uid.unsqueeze(-1).float())
                .view(batch, n_windows, 1, height)
                .long()
            )
            valid = (
                (
                    atom_mask_queries
                    & atom_mask_keys
                    & (atom_uid_queries == atom_uid_keys)
                )
                .float()
                .unsqueeze(-1)
            )

            p = self.embed_atompair_ref_pos(delta) * valid
            p = p + self.embed_atompair_ref_dist(dist_norm) * valid
            p = p + self.embed_atompair_mask(valid) * valid
            q = c
            p = p + self.c_to_p_trans_q(c.view(batch, n_windows, width, 1, c.shape[-1]))
            p = p + self.c_to_p_trans_k(
                to_keys(c).view(batch, n_windows, 1, height, c.shape[-1])
            )
            p = p + self.p_mlp(p)
        return q, c, p, to_keys


class AtomAttentionEncoder(Module):
    def __init__(
        self,
        atom_s,
        token_s,
        atoms_per_window_queries,
        atoms_per_window_keys,
        atom_encoder_depth: int = 3,
        atom_encoder_heads: int = 4,
    ):
        super().__init__()
        self.atom_encoder = AtomTransformer(
            dim=atom_s,
            dim_single_cond=atom_s,
            attn_window_queries=atoms_per_window_queries,
            attn_window_keys=atoms_per_window_keys,
            depth=atom_encoder_depth,
            heads=atom_encoder_heads,
        )
        self.atom_to_token_trans = nn.Sequential(
            LinearNoBias(atom_s, token_s),
            nn.ReLU(),
        )

    def forward(self, feats, q, c, atom_enc_bias, to_keys, multiplicity: int = 1):
        atom_mask = feats["atom_pad_mask"].bool()
        c = c.repeat_interleave(multiplicity, 0)
        atom_mask = atom_mask.repeat_interleave(multiplicity, 0)
        q = self.atom_encoder(
            q=q,
            mask=atom_mask,
            c=c,
            bias=atom_enc_bias,
            multiplicity=multiplicity,
            to_keys=to_keys,
        )
        with torch.autocast("cuda", enabled=False):
            q_to_a = self.atom_to_token_trans(q).float()
            atom_to_token = feats["atom_to_token"].float()
            atom_to_token = atom_to_token.repeat_interleave(multiplicity, 0)
            atom_to_token_mean = atom_to_token / (
                atom_to_token.sum(dim=1, keepdim=True) + 1e-6
            )
            tokens = torch.bmm(atom_to_token_mean.transpose(1, 2), q_to_a)
        return tokens.to(q)


class InputEmbedder(nn.Module):
    def __init__(
        self,
        atom_s: int,
        atom_z: int,
        token_s: int,
        token_z: int,
        atoms_per_window_queries: int,
        atoms_per_window_keys: int,
        atom_feature_dim: int,
        atom_encoder_depth: int,
        atom_encoder_heads: int,
        add_additional_atom_features: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.atom_encoder = AtomEncoder(
            atom_s=atom_s,
            atom_z=atom_z,
            token_s=token_s,
            token_z=token_z,
            atoms_per_window_queries=atoms_per_window_queries,
            atoms_per_window_keys=atoms_per_window_keys,
            atom_feature_dim=atom_feature_dim,
            add_additional_atom_features=add_additional_atom_features,
        )
        self.atom_enc_proj_z = nn.Sequential(
            nn.LayerNorm(atom_z),
            nn.Linear(atom_z, atom_encoder_depth * atom_encoder_heads, bias=False),
        )
        self.atom_attention_encoder = AtomAttentionEncoder(
            atom_s=atom_s,
            token_s=token_s,
            atoms_per_window_queries=atoms_per_window_queries,
            atoms_per_window_keys=atoms_per_window_keys,
            atom_encoder_depth=atom_encoder_depth,
            atom_encoder_heads=atom_encoder_heads,
        )
        self.res_type_encoding = nn.Linear(NUM_TOKENS, token_s, bias=False)

    def forward(self, feats: dict[str, Tensor]) -> Tensor:
        res_type = feats["res_type"].float()
        q, c, p, to_keys = self.atom_encoder(feats)
        atom_enc_bias = self.atom_enc_proj_z(p)
        tokens = self.atom_attention_encoder(
            feats=feats,
            q=q,
            c=c,
            atom_enc_bias=atom_enc_bias,
            to_keys=to_keys,
        )
        return tokens + self.res_type_encoding(res_type)
