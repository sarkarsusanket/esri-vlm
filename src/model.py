import os
# os.environ.setdefault('CUDA_VISIBLE_DEVICES', "0,3,1,2")

from collections import OrderedDict
from typing import Dict, Tuple, Union, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu2 = nn.ReLU(inplace=True)

        self.avgpool = nn.AvgPool2d(stride) if stride > 1 else nn.Identity()

        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu3 = nn.ReLU(inplace=True)

        self.downsample = None
        self.stride = stride

        if stride > 1 or inplanes != planes * Bottleneck.expansion:
            self.downsample = nn.Sequential(OrderedDict([
                ("-1", nn.AvgPool2d(stride)),
                ("0", nn.Conv2d(inplanes, planes * self.expansion, 1, stride=1, bias=False)),
                ("1", nn.BatchNorm2d(planes * self.expansion))
            ]))

    def forward(self, x: torch.Tensor):
        identity = x

        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.relu2(self.bn2(self.conv2(out)))
        out = self.avgpool(out)
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu3(out)
        return out


class AttentionPool2d(nn.Module):
    def __init__(self, spacial_dim: int, embed_dim: int, num_heads: int, output_dim: int = None):
        super().__init__()
        self.positional_embedding = nn.Parameter(torch.randn(spacial_dim ** 2 + 1, embed_dim) / embed_dim ** 0.5)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim)
        self.num_heads = num_heads

    def forward(self, x):
        x = x.flatten(start_dim=2).permute(2, 0, 1)  # NCHW -> (HW)NC
        x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)  # (HW+1)NC
        x = x + self.positional_embedding[:, None, :].to(x.dtype)  # (HW+1)NC
        x, _ = F.multi_head_attention_forward(
            query=x[:1], key=x, value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.c_proj.weight,
            out_proj_bias=self.c_proj.bias,
            use_separate_proj_weight=True,
            training=self.training,
            need_weights=False
        )
        return x.squeeze(0)


class ModifiedResNet(nn.Module):
    def __init__(self, layers, output_dim, heads, input_resolution=224, width=64, in_channels=3):
        super().__init__()
        self.output_dim = output_dim
        self.input_resolution = input_resolution

        self.conv1 = nn.Conv2d(in_channels, width // 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width // 2)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(width // 2, width // 2, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width // 2)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(width // 2, width, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(width)
        self.relu3 = nn.ReLU(inplace=True)
        self.avgpool = nn.AvgPool2d(2)

        self._inplanes = width
        self.layer1 = self._make_layer(width, layers[0])
        self.layer2 = self._make_layer(width * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(width * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(width * 8, layers[3], stride=2)

        embed_dim = width * 32
        self.attnpool = AttentionPool2d(input_resolution // 32, embed_dim, heads, output_dim)

    def _make_layer(self, planes, blocks, stride=1):
        layers = [Bottleneck(self._inplanes, planes, stride)]
        self._inplanes = planes * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self._inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        def stem(x):
            x = self.relu1(self.bn1(self.conv1(x)))
            x = self.relu2(self.bn2(self.conv2(x)))
            x = self.relu3(self.bn3(self.conv3(x)))
            x = self.avgpool(x)
            return x

        x = x.type(self.conv1.weight.dtype)
        x = stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.attnpool(x)
        return x


class LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class LinearAttention(nn.Module):
    """Self/cross attention with separate q / k / v / out ``nn.Linear`` projections.

    Mathematically identical to ``nn.MultiheadAttention`` (whose packed ``in_proj_weight`` is the
    vertical stack of the three projection weights), but the projections are plain ``nn.Linear``
    modules. That matters for PEFT: it cannot attach LoRA to the q/k/v inside a packed
    ``nn.MultiheadAttention`` in_proj, and MHA's internal forward reads ``out_proj.weight``
    directly, which silently bypasses a LoRA wrapper around ``out_proj``. With decomposed
    linears, ``q_proj / k_proj / v_proj / out_proj`` are all first-class LoRA targets.
    """

    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError(f"n_head={n_head} must divide d_model={d_model}")
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                attn_mask: torch.Tensor = None, need_weights: bool = False):
        # (L, N, D) layout, as used by the repo's Transformer blocks
        L, N, D = query.shape

        def split(t: torch.Tensor) -> torch.Tensor:
            # (L, N, D) -> (N, H, L, E) for scaled_dot_product_attention
            return t.view(L, N, self.n_head, self.head_dim).permute(1, 2, 0, 3)

        attn = F.scaled_dot_product_attention(
            split(self.q_proj(query)), split(self.k_proj(key)), split(self.v_proj(value)),
            attn_mask=attn_mask, is_causal=False)
        out = self.out_proj(attn.permute(2, 0, 1, 3).reshape(L, N, D))
        return out, None  # (out, attn_weights) mirroring nn.MultiheadAttention


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, act: nn.Module = None):
        super().__init__()
        self.attn = LinearAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", act if act is not None else QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)

    def attention(self, x: torch.Tensor, attn_mask: torch.Tensor = None):
        return self.attn(x, x, x, need_weights=False, attn_mask=attn_mask)[0]

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None):
        x = x + self.attention(self.ln_1(x), attn_mask)
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, act: nn.Module = None,
                 checkpoint: bool = False):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, act=act) for _ in range(layers)])
        # activation (gradient) checkpointing: trade ~20-30% recompute for a large drop in the
        # per-layer activation memory kept for backward (train mode only)
        self.checkpoint = checkpoint

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None):
        for block in self.resblocks:
            if self.checkpoint and self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(block, x, attn_mask, use_reentrant=False)
            else:
                x = block(x, attn_mask)
        return x


class VisionTransformer(nn.Module):
    def __init__(self, input_resolution: int, patch_size: int, width: int, layers: int, heads: int, in_channels: int, output_dim: int, act: nn.Module = None, checkpoint: bool = False):
        super().__init__()
        self.input_resolution = input_resolution
        self.output_dim = output_dim
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=width, kernel_size=patch_size, stride=patch_size, bias=False)

        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = LayerNorm(width)

        self.transformer = Transformer(width, layers, heads, act=act, checkpoint=checkpoint)

        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def forward(self, x: torch.Tensor, return_patches: bool = False, return_pre: bool = False):
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)

        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)

        pre = x[:, 0] if return_pre else None  # last hidden CLS state, before ln_post / proj

        if return_patches:
            # LayerNorm is per token, so ln_post(x)[:, 0] == ln_post(x[:, 0]): the CLS output is unchanged.
            x = self.ln_post(x)
            if self.proj is not None:
                x = x @ self.proj
            if return_pre:
                return x[:, 0], x[:, 1:], pre
            return x[:, 0], x[:, 1:]  # (B, D) CLS, (B, num_patches, D) patch tokens in the joint space

        x = self.ln_post(x[:, 0, :])

        if self.proj is not None:
            x = x @ self.proj

        if return_pre:
            return x, pre
        return x


class TextTransformer(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, context_length: int, transformer_width: int, transformer_heads: int, transformer_layers: int, act: nn.Module = None, checkpoint: bool = False):
        super().__init__()
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(torch.empty(context_length, transformer_width))
        self.ln_final = LayerNorm(transformer_width)

        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))

        self.transformer = Transformer(transformer_width, transformer_layers, transformer_heads, act=act, checkpoint=checkpoint)

        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)

        if self.text_projection is not None:
            nn.init.normal_(self.text_projection, std=0.02)

    def build_attention_mask(self, seq_len: int, device: torch.device):
        mask = torch.empty(seq_len, seq_len, device=device)
        mask.fill_(float("-inf"))
        mask.triu_(1)
        return mask

    def forward(self, text: torch.Tensor):
        x = self.token_embedding(text)
        seq_len = x.shape[1]
        x = x + self.positional_embedding[:seq_len].to(x.dtype)

        attn_mask = self.build_attention_mask(seq_len, x.device)

        x = x.permute(1, 0, 2)
        x = self.transformer(x, attn_mask)
        x = x.permute(1, 0, 2)

        x = self.ln_final(x)

        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection

        return x


class OpenAICLIP(nn.Module):
    def __init__(
        self,
        embed_dim: int = 512,
        # vision
        image_resolution: int = 224,
        vision_layers: Union[Tuple[int, int, int, int], int] = (3, 4, 6, 3),
        vision_width: int = 64,
        vision_patch_size: int = 32,
        in_channels: int = 3,
        # text
        vocab_size: int = 49408,
        context_length: int = 256,
        transformer_width: int = 512,
        transformer_heads: int = 8,
        transformer_layers: int = 12,
        # logit scale / bias (SigLIP uses scale=log(10) and a learnable bias=-10)
        logit_scale_init: float = float(np.log(1 / 0.07)),
        use_logit_bias: bool = False,
        logit_bias_init: float = -10.0,
        # FFN activation: "quick" = QuickGELU (OpenAI CLIP), "standard" = nn.GELU (open_clip / LAION CLIP)
        gelu: str = "quick",
        # activation checkpointing of the transformer blocks (train mode): big memory saving,
        # ~20-30% extra compute
        checkpoint: bool = False,
    ):
        super().__init__()

        if gelu == "quick":
            act: nn.Module = QuickGELU()
        elif gelu == "standard":
            act = nn.GELU()
        else:
            raise ValueError(f"gelu must be 'quick' or 'standard', got {gelu!r}")

        if isinstance(vision_layers, (tuple, list)):
            vision_heads = vision_width * 32 // 64
            self.visual = ModifiedResNet(
                layers=vision_layers,
                output_dim=embed_dim,
                heads=vision_heads,
                input_resolution=image_resolution,
                width=vision_width,
                in_channels=in_channels,
            )
        else:
            vision_heads = vision_width // 64
            self.visual = VisionTransformer(
                input_resolution=image_resolution,
                patch_size=vision_patch_size,
                width=vision_width,
                layers=vision_layers,
                heads=vision_heads,
                output_dim=embed_dim,
                in_channels=in_channels,
                act=act,
                checkpoint=checkpoint,
            )

        self.transformer = TextTransformer(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            context_length=context_length,
            transformer_width=transformer_width,
            transformer_heads=transformer_heads,
            transformer_layers=transformer_layers,
            act=act,
            checkpoint=checkpoint,
        )

        self.logit_scale = nn.Parameter(torch.ones([]) * logit_scale_init)
        if use_logit_bias:
            self.logit_bias = nn.Parameter(torch.ones([]) * logit_bias_init)
        else:
            self.register_parameter("logit_bias", None)

        self.initialize_parameters()

    def initialize_parameters(self):
        if isinstance(self.visual, ModifiedResNet):
            if self.visual.attnpool is not None:
                std = self.visual.attnpool.c_proj.in_features ** -0.5
                nn.init.normal_(self.visual.attnpool.q_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.k_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.v_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.c_proj.weight, std=std)

            for resnet_block in [self.visual.layer1, self.visual.layer2, self.visual.layer3, self.visual.layer4]:
                for name, param in resnet_block.named_parameters():
                    if name.endswith("bn3.weight"):
                        nn.init.zeros_(param)

    @property
    def dtype(self):
        if isinstance(self.visual, VisionTransformer):
            return self.visual.conv1.weight.dtype
        else:
            return self.visual.conv1.weight.dtype

    def encode_image(self, image, return_patches: bool = False):
        if return_patches:
            assert isinstance(self.visual, VisionTransformer), "patch tokens require the ViT image encoder"
            return self.visual(image.type(self.dtype), return_patches=True)
        return self.visual(image.type(self.dtype))

    def encode_text(self, text):
        return self.transformer(text)

    def forward(self, image, text):
        image_features = self.encode_image(image)
        text_features = self.encode_text(text)

        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)

        logits_per_image = self.logits(image_features, text_features)
        logits_per_text = logits_per_image.t()

        return logits_per_image, logits_per_text

    def logits(self, image_features, text_features):
        """exp(scale) * <img, txt> (+ bias) for already L2-normalised features, shape (N_img, N_txt)."""
        logits = self.logit_scale.exp() * image_features @ text_features.t()
        if self.logit_bias is not None:
            logits = logits + self.logit_bias
        return logits


def convert_weights(model: nn.Module):
    def _convert_weights_to_fp16(l):
        if isinstance(l, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            l.weight.data = l.weight.data.half()
            if l.bias is not None:
                l.bias.data = l.bias.data.half()

        if isinstance(l, nn.MultiheadAttention):
            for attr in [*[f"{s}_proj_weight" for s in ["in", "q", "k", "v"]], "in_proj_bias", "bias_k", "bias_v"]:
                tensor = getattr(l, attr)
                if tensor is not None:
                    tensor.data = tensor.data.half()

        for name in ["text_projection", "proj"]:
            if hasattr(l, name):
                attr = getattr(l, name)
                if attr is not None:
                    attr.data = attr.data.half()

    model.apply(_convert_weights_to_fp16)


def _remap_openai_state_dict(state_dict: dict) -> dict:
    """Canonical OpenAI-CLIP layout -> this repo's OpenAICLIP layout.

    Two differences from the canonical layout:
    1. The repo's TextTransformer lives at ``OpenAICLIP.transformer`` and nests its own
       Transformer blocks at ``TextTransformer.transformer``, so text-tower keys need one
       extra ``transformer.`` level.
    2. The repo's attention (LinearAttention) has decomposed q / k / v / out linears, so the
       packed ``attn.in_proj_{weight,bias}`` matrices (vertical stack of the three
       projections) are split into the three ``nn.Linear`` weights / biases.
    """
    staged: dict = {}
    for k, v in state_dict.items():
        if k.startswith("transformer.resblocks."):
            staged["transformer.transformer." + k[len("transformer.") :]] = v
        elif k in ("positional_embedding", "text_projection") or k.startswith(
            ("token_embedding.", "ln_final.")
        ):
            staged["transformer." + k] = v
        else:
            staged[k] = v

    out: dict = {}
    for k, v in staged.items():
        # packed in_proj: vertical stack [Wq; Wk; Wv] along dim 0 (weight) / [bq; bk; bv] (bias)
        if k.endswith(".attn.in_proj_weight") or k.endswith(".attn.in_proj_bias"):
            suffix = ".attn.in_proj_weight" if k.endswith(".attn.in_proj_weight") else ".attn.in_proj_bias"
            leaf = "weight" if suffix.endswith("weight") else "bias"
            prefix = k[: -len(suffix)]
            d = v.shape[0] // 3
            out[prefix + f".attn.q_proj.{leaf}"] = v[:d]
            out[prefix + f".attn.k_proj.{leaf}"] = v[d : 2 * d]
            out[prefix + f".attn.v_proj.{leaf}"] = v[2 * d : 3 * d]
        else:
            out[k] = v
    return out


def build_model(state_dict: dict, gelu: str = "quick", checkpoint: bool = False):
    vit = "visual.proj" in state_dict

    if vit:
        vision_width = state_dict["visual.conv1.weight"].shape[0]
        vision_layers = len(
            {k.split(".")[3] for k in state_dict if k.startswith("visual.transformer.resblocks.")}
        )
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
        grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)
        image_resolution = vision_patch_size * grid_size
    else:
        counts = [len(set(k.split(".")[2])) for k in state_dict if k.startswith("visual.layer")]
        vision_layers = tuple(counts)
        vision_width = state_dict["visual.layer1.0.conv1.weight"].shape[0]
        output_width = round((state_dict["visual.attnpool.positional_embedding"].shape[0] - 1) ** 0.5)
        vision_patch_size = None
        assert output_width ** 2 + 1 == state_dict["visual.attnpool.positional_embedding"].shape[0]
        image_resolution = output_width * 32

    embed_dim = state_dict["text_projection"].shape[1]
    context_length = state_dict["positional_embedding"].shape[0]
    vocab_size = state_dict["token_embedding.weight"].shape[0]
    transformer_width = state_dict["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = len({k.split(".")[2] for k in state_dict if k.startswith("transformer.resblocks")})

    model = OpenAICLIP(
        embed_dim=embed_dim,
        image_resolution=image_resolution,
        vision_layers=vision_layers,
        vision_width=vision_width,
        vision_patch_size=vision_patch_size,
        vocab_size=vocab_size,
        context_length=context_length,
        transformer_width=transformer_width,
        transformer_heads=transformer_heads,
        transformer_layers=transformer_layers,
        gelu=gelu,
        checkpoint=checkpoint,
    )

    for key in ["input_resolution", "context_length", "vocab_size"]:
        if key in state_dict:
            del state_dict[key]

    # do NOT call convert_weights(model) here: it would cast every parameter to fp16 and
    # load_state_dict would then keep the fp16 dtype (copy_ casts to the destination), corrupting
    # the fp32 weights coming from the checkpoint. Mixed precision is applied by the trainer.
    model.load_state_dict(_remap_openai_state_dict(state_dict))
    return model.eval()


# =============================================================================
# Pretrained towers: Qwen3 text encoder + DINOv2 image encoder.
#
# Both backbones stay frozen (by default) and only a linear projection into the
# shared `embed_dim` space is trained, so the embeddings are "just projected"
# from each tower.
# =============================================================================

DINOV2_REPO = "facebookresearch/dinov2"

# hidden (embed) dim of the DINOv2 backbones, needed to build the projection when the backbone
# itself is not loaded (precomputed embeddings). Keys are the torch.hub entrypoints.
DINOV2_HIDDEN_DIM = {
    "dinov2_vits14": 384,
    "dinov2_vitb14": 768,
    "dinov2_vitl14": 1024,
    "dinov2_vitg14": 1536,
}


def pool_tokens(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor,
                pooling_mode: str = "last_eos") -> torch.Tensor:
    """Pool token states the same way as the Qwen3 embedding notebooks."""
    mode = pooling_mode.lower()

    if mode in ("first_eos", "bos", "cls"):
        return last_hidden_states[:, 0]

    if mode in ("last_eos", "eos"):
        left_padding = bool(attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
        ]

    if mode == "mean":
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_states.size()).to(last_hidden_states.dtype)
        summed = torch.sum(last_hidden_states * mask, dim=1)
        return summed / torch.clamp(mask.sum(dim=1), min=1e-9)

    raise ValueError(f"Unsupported pooling mode '{pooling_mode}'.")


PROJECTION_TYPES = ("linear_probe", "mlp", "transformer")


def _flatten_leading(x: torch.Tensor, fn):
    """Apply a per-vector head while preserving arbitrary leading dimensions."""
    shape = x.shape[:-1]
    out = fn(x.reshape(-1, x.shape[-1]))
    return out.reshape(*shape, out.shape[-1])


class ResidualMLPProjection(nn.Module):
    """LayerNorm -> linear -> residual MLP block -> LayerNorm.

    The residual block lives in ``embed_dim`` space, matching the requested
    ``z = h + W2 GELU(W1 h)`` (independent weights per tower).
    """

    def __init__(self, input_dim: int, embed_dim: int, dropout: float = 0.0):
        super().__init__()
        self.ln_in = nn.LayerNorm(input_dim)
        self.in_proj = nn.Linear(input_dim, embed_dim, bias=False)
        self.w1 = nn.Linear(embed_dim, embed_dim)
        self.w2 = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.ln_out = nn.LayerNorm(embed_dim)
        nn.init.normal_(self.in_proj.weight, std=0.02)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(self.ln_in(x))
        z = h + self.w2(self.dropout(F.gelu(self.w1(h))))
        return self.ln_out(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _flatten_leading(x, self._forward)


class TransformerProjection(nn.Module):
    """LayerNorm -> linear -> a simple transformer encoder -> LayerNorm.

    Each input vector is treated as a length-1 sequence. ``num_layers``/``num_heads``/
    ``ff_dim``/``dropout`` are configurable; independent weights per tower.
    """

    def __init__(self, input_dim: int, embed_dim: int, num_layers: int = 1,
                 num_heads: int = 8, ff_dim: int = 1024, dropout: float = 0.0):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"projection_num_heads={num_heads} must divide embed_dim={embed_dim}")
        if ff_dim <= 0:
            ff_dim = 4 * embed_dim
        self.ln_in = nn.LayerNorm(input_dim)
        self.in_proj = nn.Linear(input_dim, embed_dim, bias=False)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                             enable_nested_tensor=False)
        self.ln_out = nn.LayerNorm(embed_dim)
        nn.init.normal_(self.in_proj.weight, std=0.02)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(self.ln_in(x)).unsqueeze(1)
        h = self.encoder(h)
        return self.ln_out(h.squeeze(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _flatten_leading(x, self._forward)


def build_projection(input_dim: int, embed_dim: int, projection_type: str = "linear_probe",
                     dropout: float = 0.0, num_layers: int = 1, num_heads: int = 8,
                     ff_dim: int = 1024) -> nn.Module:
    """Build the trainable head that maps backbone features into the shared space."""
    if projection_type == "linear_probe":
        proj = nn.Linear(input_dim, embed_dim, bias=False)
        nn.init.normal_(proj.weight, std=0.02)
        return proj
    if projection_type == "mlp":
        return ResidualMLPProjection(input_dim, embed_dim, dropout=dropout)
    if projection_type == "transformer":
        return TransformerProjection(input_dim, embed_dim, num_layers=num_layers,
                                     num_heads=num_heads, ff_dim=ff_dim, dropout=dropout)
    raise ValueError(f"unknown projection_type={projection_type!r}; "
                     f"expected one of {PROJECTION_TYPES}")


class DINOv2ImageTower(nn.Module):
    """DINOv2 ViT backbone (frozen by default) + a trainable projection head.

    ``forward`` returns the projected CLS token (precomputed input may also be CLS-only (B, D)); with ``return_patches=True`` it also
    returns the projected patch tokens (both in the shared embedding space).

    With ``precomputed=True`` the backbone is not loaded at all: ``forward`` instead expects
    the ``(B, 1 + P, hidden_dim)`` [CLS + patch] features produced by
    ``preprocess/generate_dino_emb.py`` and only projects them. This must go together with a
    frozen image tower (there is no backbone left to fine-tune).
    """

    def __init__(self, model_name: str = "dinov2_vits14", embed_dim: int = 512,
                 image_resolution: int = 224, freeze: bool = True, precomputed: bool = False,
                 projection_type: str = "linear_probe", projection_dropout: float = 0.0,
                 projection_num_layers: int = 1, projection_num_heads: int = 8,
                 projection_ff_dim: int = 1024):
        super().__init__()
        self.precomputed = precomputed
        self.model_name = model_name
        self.image_resolution = image_resolution
        self.patch_size = 14  # every DINOv2 entrypoint uses patch size 14

        if precomputed:
            if not freeze:
                raise ValueError("precomputed_image=True requires freeze_image_tower=True "
                                 "(there is no DINOv2 backbone to fine-tune)")
            key = model_name.replace("_reg", "")  # the register variants share the exact same width
            if key not in DINOV2_HIDDEN_DIM:
                raise ValueError(f"unknown DINOv2 model {model_name!r}; known: "
                                 f"{sorted(DINOV2_HIDDEN_DIM)} (+ their _reg variants)")
            self.hidden_dim = DINOV2_HIDDEN_DIM[key]
            self.backbone = None
        else:
            try:
                backbone = torch.hub.load(DINOV2_REPO, model_name, trust_repo=True)
            except TypeError:  # older torch without trust_repo
                backbone = torch.hub.load(DINOV2_REPO, model_name)
            self.backbone = backbone
            self.hidden_dim = int(self.backbone.embed_dim)
            self.patch_size = int(self.backbone.patch_size)

        self.freeze = freeze
        self.proj = build_projection(
            self.hidden_dim,
            embed_dim,
            projection_type=projection_type,
            dropout=projection_dropout,
            num_layers=projection_num_layers,
            num_heads=projection_num_heads,
            ff_dim=projection_ff_dim,
        )

        if freeze and self.backbone is not None:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.backbone.eval()

    @property
    def dtype(self) -> torch.dtype:
        return next(self.proj.parameters()).dtype

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze and self.backbone is not None:
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor, return_patches: bool = False):
        dtype = self.dtype

        if self.precomputed:
            if x.ndim == 2:  # CLS-only features (B, D) from cls_only data loading
                if return_patches:
                    raise ValueError("return_patches=True needs full (B, 1 + P, D) features; "
                                     "got CLS-only (B, D). Use cls_only=False when use_masks=True")
                if x.shape[-1] != self.hidden_dim:
                    raise ValueError(f"CLS features must have shape (B, {self.hidden_dim}), got {tuple(x.shape)}")
                return self.proj(x.to(dtype))
            if x.ndim != 3 or x.shape[-1] != self.hidden_dim:
                raise ValueError(
                    f"precomputed DINOv2 features must have shape (B, 1 + P, {self.hidden_dim}), "
                    f"got {tuple(x.shape)}")
            cls = self.proj(x[:, 0].to(dtype))
            if return_patches:
                return cls, self.proj(x[:, 1:].to(dtype))
            return cls

        feats = self.backbone.forward_features(x)
        cls = feats["x_norm_clstoken"]
        if self.freeze:
            cls = cls.detach()
        cls = self.proj(cls.to(dtype))

        if return_patches:
            patches = feats["x_norm_patchtokens"]
            if self.freeze:
                patches = patches.detach()
            return cls, self.proj(patches.to(dtype))
        return cls

    def encode_pre(self, x: torch.Tensor) -> torch.Tensor:
        """Pooled backbone output *before* the linear projector, (B, hidden_dim).

        With ``precomputed=True`` this is simply the CLS token of the supplied features; otherwise
        the (frozen) DINOv2 backbone runs. Always detached: the relational loss only shapes the
        space *after* the projection.
        """
        if self.precomputed:
            if x.ndim == 3:
                return x[:, 0].detach()
            return x.detach()
        feats = self.backbone.forward_features(x.type(self.dtype))
        return feats["x_norm_clstoken"].detach()


class QwenTextTower(nn.Module):
    """Qwen3-Embedding backbone (frozen by default) + a trainable projection head.

    ``forward`` tokenises-free encodes a batch of texts; ``forward_emb`` instead projects the
    precomputed pooled (EOS) hidden states from ``preprocess/precompute_eos.py``.
    """

    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-0.6B", embed_dim: int = 512,
                 context_length: int = 256, pooling: str = "last_eos", freeze: bool = True,
                 pad_token_id: Optional[int] = None, cache_size: int = 50000,
                 load_backbone: bool = True, projection_type: str = "linear_probe",
                 projection_dropout: float = 0.0, projection_num_layers: int = 1,
                 projection_num_heads: int = 8, projection_ff_dim: int = 1024):
        super().__init__()
        self.load_backbone = load_backbone
        if load_backbone:
            self.backbone = AutoModel.from_pretrained(model_name)
            self.hidden_dim = int(self.backbone.config.hidden_size)
        else:
            if not freeze:
                raise ValueError("load_backbone=False requires freeze=True "
                                 "(there is no text backbone to fine-tune)")
            self.backbone = None
            # only the config is needed: precomputed EOS states are (N, hidden_dim) and the
            # trainable projection maps them into the shared space
            self.hidden_dim = int(AutoConfig.from_pretrained(model_name).hidden_size)
        self.freeze = freeze
        self.context_length = context_length
        self.pooling = pooling
        self.pad_token_id = pad_token_id
        # LRU cache of pooled EOS states for repeated on-the-fly texts. Only the FROZEN backbone
        # output is cached, so the trainable projection is re-applied each step and never stale.
        self.cache_size = int(cache_size)
        self._pooled_cache: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()

        self.proj = build_projection(
            self.hidden_dim,
            embed_dim,
            projection_type=projection_type,
            dropout=projection_dropout,
            num_layers=projection_num_layers,
            num_heads=projection_num_heads,
            ff_dim=projection_ff_dim,
        )

        if freeze and self.backbone is not None:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.backbone.eval()

    @property
    def dtype(self) -> torch.dtype:
        return next(self.proj.parameters()).dtype

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze and self.backbone is not None:
            self.backbone.eval()
        return self

    def _require_backbone(self) -> None:
        if self.backbone is None:
            raise RuntimeError("this QwenTextTower was built with load_backbone=False; tokenized "
                               "text encoding is unavailable (all text must be precomputed)")

    def _key(self, ids: list) -> tuple:
        # drop padding so the same text hits the cache regardless of how it was padded in a batch
        if self.pad_token_id is None:
            return tuple(ids)
        return tuple(t for t in ids if t != self.pad_token_id)

    def _pooled(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Pooled EOS states for the batch, backed by an LRU cache when the backbone is frozen."""
        self._require_backbone()
        if self.cache_size <= 0 or not self.freeze:
            hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            if self.freeze:
                hidden = hidden.detach()
            return pool_tokens(hidden, attention_mask, self.pooling)

        keys = [self._key(ids) for ids in input_ids.tolist()]
        cache = self._pooled_cache
        miss = [r for r, k in enumerate(keys) if k not in cache]
        new_vals: Dict[tuple, torch.Tensor] = {}
        if miss:
            sub_ids, sub_mask = input_ids[miss], attention_mask[miss]
            hidden = self.backbone(input_ids=sub_ids, attention_mask=sub_mask).last_hidden_state
            pooled = pool_tokens(hidden.detach(), sub_mask, self.pooling).detach()
            new_vals = {keys[r]: pooled[j].clone() for j, r in enumerate(miss)}
        # assemble from a local map first: eviction below must never remove a key this batch needs
        out = [cache[k] if k in cache else new_vals[k] for k in keys]
        for k, v in new_vals.items():
            cache[k] = v
            cache.move_to_end(k)
        for k in keys:  # refresh recency of hits so they are not evicted prematurely
            if k in cache:
                cache.move_to_end(k)
        while len(cache) > self.cache_size:
            cache.popitem(last=False)
        return torch.stack(out, 0)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        if attention_mask is None:
            if self.pad_token_id is None:
                attention_mask = torch.ones_like(input_ids)
            else:
                attention_mask = (input_ids != self.pad_token_id).long()

        pooled = self._pooled(input_ids, attention_mask)
        return self.proj(pooled.to(self.dtype))

    def forward_emb(self, pooled: torch.Tensor) -> torch.Tensor:
        """Project a precomputed pooled (EOS) hidden state, skipping the backbone.

        Used for the summary / dense-caption / counterfactual / keyword / region embeddings
        written by ``preprocess/precompute_eos.py`` and ``preprocess/precompute_keyword.py``
        (raw last-layer EOS states, (N, hidden_dim)); only the trainable linear projection runs.
        """
        if pooled.ndim != 2 or pooled.shape[-1] != self.hidden_dim:
            raise ValueError(f"precomputed text embeddings must have shape (N, {self.hidden_dim}), "
                             f"got {tuple(pooled.shape)}")
        return self.proj(pooled.to(self.dtype))

    def forward_pre(self, input_ids: torch.Tensor,
                    attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Pooled (EOS) backbone state *before* the projector, (B, hidden_dim), detached."""
        if attention_mask is None:
            if self.pad_token_id is None:
                attention_mask = torch.ones_like(input_ids)
            else:
                attention_mask = (input_ids != self.pad_token_id).long()
        return self._pooled(input_ids, attention_mask).detach()


class CLIP(nn.Module):
    """Image/text towers with a shared embedding space.

    The image tower is DINOv2, the text tower is Qwen3-Embedding; each backbone output is
    projected into `embed_dim` by an independently parameterised head selected with
    ``projection_type`` (``linear_probe``, residual ``mlp`` or ``transformer``). Backbones are
    frozen by default.

    With ``precomputed_image`` / ``precomputed_text`` the matching backbone is replaced by its
    precomputed outputs (DINOv2 tokens from ``generate_dino_emb.py`` / ``precompute_cls.py``,
    Qwen EOS states from ``precompute_eos.py`` / ``precompute_keyword.py``) and only the
    projections run. In ``precomputed_text`` mode keyword combinations are sums of the individual
    keyword EOS states, so the Qwen backbone is not needed at all.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        image_resolution: int = 224,
        text_model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        image_model_name: str = "dinov2_vits14",
        text_pooling: str = "last_eos",
        context_length: int = 256,
        freeze_text_tower: bool = True,
        freeze_image_tower: bool = True,
        precomputed_image: bool = False,
        precomputed_text: bool = False,
        load_text_backbone: bool = True,
        pad_token_id: Optional[int] = None,
        text_cache_size: int = 50000,
        # projection head (independent weights for image and text)
        projection_type: str = "linear_probe",  # linear_probe | mlp | transformer
        projection_dropout: float = 0.0,
        projection_num_layers: int = 1,  # transformer only
        projection_num_heads: int = 8,   # transformer only (must divide embed_dim)
        projection_ff_dim: int = 1024,   # transformer only; <=0 -> 4 * embed_dim
        # logit scale / bias (SigLIP uses scale=log(10) and a learnable bias=-10)
        logit_scale_init: float = float(np.log(1 / 0.07)),
        use_logit_bias: bool = False,
        logit_bias_init: float = -10.0,
    ):
        super().__init__()

        if precomputed_text and not freeze_text_tower:
            raise ValueError("precomputed_text=True requires freeze_text_tower=True "
                             "(precomputed embeddings cannot be fine-tuned)")
        self.precomputed_text = precomputed_text

        self.visual = DINOv2ImageTower(
            model_name=image_model_name,
            embed_dim=embed_dim,
            image_resolution=image_resolution,
            freeze=freeze_image_tower,
            precomputed=precomputed_image,
            projection_type=projection_type,
            projection_dropout=projection_dropout,
            projection_num_layers=projection_num_layers,
            projection_num_heads=projection_num_heads,
            projection_ff_dim=projection_ff_dim,
        )
        self.transformer = QwenTextTower(
            model_name=text_model_name,
            embed_dim=embed_dim,
            context_length=context_length,
            pooling=text_pooling,
            freeze=freeze_text_tower,
            pad_token_id=pad_token_id,
            cache_size=text_cache_size,
            load_backbone=load_text_backbone,
            projection_type=projection_type,
            projection_dropout=projection_dropout,
            projection_num_layers=projection_num_layers,
            projection_num_heads=projection_num_heads,
            projection_ff_dim=projection_ff_dim,
        )

        self.logit_scale = nn.Parameter(torch.ones([]) * logit_scale_init)
        if use_logit_bias:
            self.logit_bias = nn.Parameter(torch.ones([]) * logit_bias_init)
        else:
            self.register_parameter("logit_bias", None)

    @property
    def dtype(self):
        return self.visual.dtype

    def encode_image(self, image, return_patches: bool = False):
        self._last_image = image  # cached so encode_image_pre() can be called without re-passing the input
        return self.visual(image.type(self.dtype), return_patches=return_patches)

    def encode_text(self, tokens):
        if isinstance(tokens, dict):
            return self.transformer(tokens["input_ids"], tokens["attention_mask"])
        return self.transformer(tokens)

    def encode_text_emb(self, emb: torch.Tensor) -> torch.Tensor:
        """Projected text features for precomputed pooled (EOS) hidden states, (N, hidden_dim) -> (N, embed_dim)."""
        return self.transformer.forward_emb(emb)

    # ---- pre-projector (backbone) features, for the relational loss -------------------------
    def encode_image_pre(self, image=None) -> torch.Tensor:
        """Pooled image backbone output before the linear probe, (B, hidden_dim).

        ``image`` may be omitted after an ``encode_image`` call; the cached input is used then.
        """
        if image is None:
            if getattr(self, "_last_image", None) is None:
                raise RuntimeError("encode_image_pre() with no argument needs a prior encode_image() "
                                   "call in the same step")
            image = self._last_image
        return self.visual.encode_pre(image)

    def encode_text_pre(self, tokens) -> torch.Tensor:
        """Pooled text backbone output before the linear probe, (B, hidden_dim)."""
        if isinstance(tokens, dict):
            return self.transformer.forward_pre(tokens["input_ids"], tokens["attention_mask"])
        return self.transformer.forward_pre(tokens)

    def forward(self, image, text):
        image_features = self.encode_image(image)
        text_features = self.encode_text(text)

        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)

        logits_per_image = self.logits(image_features, text_features)
        logits_per_text = logits_per_image.t()

        return logits_per_image, logits_per_text

    def logits(self, image_features, text_features):
        """exp(scale) * <img, txt> (+ bias) for already L2-normalised features, shape (N_img, N_txt)."""
        logits = self.logit_scale.exp() * image_features @ text_features.t()
        if self.logit_bias is not None:
            logits = logits + self.logit_bias
        return logits

# =============================================================================
# LAION CLIP ViT (B/32, B/16) as a live, trainable backbone.
#
# The vision transformer and the text transformer come from ONE LAION CLIP
# checkpoint (loaded through open_clip and rebuilt into this repo's OpenAICLIP,
# whose VisionTransformer already projects the CLS token AND every patch token
# through ``visual.proj`` when ``return_patches=True``). The shared space is the
# checkpoint's native 512-d projection space and ``logit_scale`` is the value the
# checkpoint itself learned.
# =============================================================================

LAION_CLIP_NAMES = {
    "laion/CLIP-ViT-B-32-laion2B-s34B-b79K": "ViT-B/32",
    "laion/CLIP-ViT-B-16-laion2B-s34B-b88K": "ViT-B/16",
}


class OpenClipTokenizer:
    """HF-style wrapper around open_clip's CLIP BPE tokenizer for the collator / trainer.

    open_clip's ``SimpleTokenizer(texts, context_length)`` already returns ``input_ids``
    ``(N, L)`` long tensors (SOT at position 0, EOT after the last token, right-padded with
    0), which is exactly what this repo's TextTransformer expects: the EOS state is read with
    ``argmax`` (EOT id 49407 is above every padding id) and padding is token 0.
    """

    def __init__(self, tokenizer, context_length: int, eos_token_id: int, vocab_size: int):
        self._tokenizer = tokenizer
        self.context_length = context_length
        self.pad_token_id = 0
        self.pad_token = 0
        self.eos_token_id = eos_token_id
        self.eos_token = eos_token_id
        self.vocab_size = vocab_size

    @classmethod
    def from_pretrained(cls, model_name: str, cache_dir: Optional[str] = None):
        import open_clip
        hf_name = model_name if model_name.startswith("hf-hub:") else "hf-hub:" + model_name
        tok = open_clip.get_tokenizer(hf_name)
        return cls(tok, context_length=int(tok.context_length),
                   eos_token_id=int(tok.eot_token_id), vocab_size=int(tok.vocab_size))

    def __call__(self, texts, padding: bool = True, truncation: bool = True,
                 max_length: Optional[int] = None, return_tensors: Optional[str] = None, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        # never exceed the tower's context length (77): longer sequences would overflow the
        # positional embedding even if a larger context_length was passed in
        max_len = min(int(max_length or self.context_length), self.context_length)
        ids = self._tokenizer(texts, context_length=max_len)
        out = {"input_ids": ids, "attention_mask": (ids != 0).long()}
        if return_tensors == "np":
            return {k: v.numpy() for k, v in out.items()}
        return out  # return_tensors="pt" (the default callers use)

    def decode(self, ids, skip_special_tokens: bool = True, **kwargs) -> str:
        """Decode a single sequence of token ids back to text (HF-style, for inspection)."""
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if skip_special_tokens:
            ids = [int(t) for t in ids
                   if int(t) not in (0, self._tokenizer.sot_token_id, self._tokenizer.eot_token_id)]
        return self._tokenizer.decode(ids)


def load_laion_clip(model_name: str, cache_dir: Optional[str] = None,
                    checkpoint: bool = False) -> OpenAICLIP:
    """Load a LAION CLIP checkpoint (via open_clip) into this repo's OpenAICLIP.

    The weights are the canonical OpenAI-CLIP state dict; ``build_model`` maps them onto the
    repo's tower layout (decomposed attention linears, nested text transformer) with the
    standard GELU the LAION checkpoints were trained with. ``checkpoint`` enables activation
    checkpointing of the transformer blocks (train mode) to cut activation memory.
    """
    import open_clip
    if model_name not in LAION_CLIP_NAMES:
        raise ValueError(f"unsupported LAION CLIP model {model_name!r}; expected one of "
                         f"{sorted(LAION_CLIP_NAMES)}")
    hf_name = model_name if model_name.startswith("hf-hub:") else "hf-hub:" + model_name
    oc_model, _, _ = open_clip.create_model_and_transforms(hf_name, cache_dir=cache_dir,
                                                           device="cpu")
    clip = build_model(dict(oc_model.state_dict()), gelu="standard", checkpoint=checkpoint)
    del oc_model
    return clip


class LaionCLIP(nn.Module):
    """A LAION CLIP ViT (B/32 or B/16) serving as both the image and the text backbone.

    In place of the DINOv2 + Qwen towers of :class:`CLIP`: the image tower is the checkpoint's
    vision transformer and the text tower its text transformer; each token (CLS and every
    patch) is projected through ``visual.proj`` into the 512-d shared space.

    Two unfreeze modes (``unfreeze``):

    * ``"full"`` -- every parameter (both towers + the learned ``logit_scale``) is trainable,
      i.e. open continued pretraining of the whole CLIP;
    * ``"peft"`` -- the base weights are frozen and PEFT LoRA adapters are attached to the
      q/k/v/out projections and the MLPs of every block (partial fine-tuning); ``logit_scale``
      stays trainable in both modes.

    The interface mirrors :class:`CLIP` (``encode_image`` / ``encode_text`` / ``logits`` /
    ``encode_*_pre``), so the trainer's loss code is backend-agnostic.
    """

    def __init__(self, model_name: str = "laion/CLIP-ViT-B-16-laion2B-s34B-b88K",
                 unfreeze: str = "full",
                 peft_r: int = 16, peft_alpha: int = 32, peft_dropout: float = 0.05,
                 peft_targets: str = "all",
                 cache_dir: Optional[str] = None,
                 gradient_checkpointing: bool = True,
                 use_logit_bias: bool = False, logit_bias_init: float = -10.0):
        super().__init__()
        if model_name not in LAION_CLIP_NAMES:
            raise ValueError(f"unsupported LAION CLIP model {model_name!r}; expected one of "
                             f"{sorted(LAION_CLIP_NAMES)}")
        if unfreeze not in ("full", "peft"):
            raise ValueError(f"unfreeze must be 'full' or 'peft', got {unfreeze!r}")
        if peft_targets not in ("all", "mlp"):
            raise ValueError(f"peft_targets must be 'all' or 'mlp', got {peft_targets!r}")

        # activation checkpointing is on by default: it only costs ~20-30% recompute in train
        # mode and is the standard way to fit CLIP continued-pretraining into H100-sized batches
        clip = load_laion_clip(model_name, cache_dir=cache_dir, checkpoint=gradient_checkpointing)
        self.unfreeze = unfreeze
        self.visual = clip.visual        # VisionTransformer (CLS + patch tokens -> visual.proj)
        self.transformer = clip.transformer  # TextTransformer (EOS state -> text_projection)
        self.logit_scale = clip.logit_scale  # the scale the checkpoint itself learned
        del clip

        self.patch_grid = int(round((self.visual.positional_embedding.shape[0] - 1) ** 0.5))
        self.hidden_dim = int(self.visual.positional_embedding.shape[1])
        self.embed_dim = int(self.visual.proj.shape[1])
        self.context_length = int(self.transformer.positional_embedding.shape[0])
        self._last_pre_img: Optional[torch.Tensor] = None

        if use_logit_bias:
            self.logit_bias = nn.Parameter(torch.ones([]) * logit_bias_init)
        else:
            self.register_parameter("logit_bias", None)

        if unfreeze == "peft":
            from peft import LoraConfig, get_peft_model
            targets = (["c_fc", "c_proj"] if peft_targets == "mlp"
                       else ["q_proj", "k_proj", "v_proj", "out_proj", "c_fc", "c_proj"])
            cfg = LoraConfig(r=peft_r, lora_alpha=peft_alpha, lora_dropout=peft_dropout,
                             bias="none", target_modules=targets)
            peft_model = get_peft_model(self, cfg)  # injects the LoRA layers into self in-place
            del peft_model  # keep only the injected layers; self is the trainable module tree
            # PEFT froze every non-LoRA parameter; the learned temperature stays trainable
            self.logit_scale.requires_grad_(True)
        else:
            for p in self.parameters():
                p.requires_grad_(True)

    @property
    def dtype(self) -> torch.dtype:
        return self.visual.conv1.weight.dtype

    def encode_image(self, image: torch.Tensor, return_patches: bool = False):
        """Projected CLS ``(B, embed_dim)``; with ``return_patches=True`` also the patch tokens
        ``(B, P, embed_dim)`` -- every token through ``visual.proj`` (the joint space)."""
        out = self.visual(image.type(self.dtype), return_patches=return_patches, return_pre=True)
        if return_patches:
            cls, patches, pre = out
        else:
            cls, pre = out
        self._last_pre_img = pre.detach()
        return (cls, patches) if return_patches else cls

    def encode_image_pre(self, image=None) -> torch.Tensor:
        """Last-layer CLS hidden state ``(B, hidden_dim)`` before ``ln_post`` / ``proj``.

        Without an argument the value cached by the last ``encode_image`` of this step is
        returned (zero extra compute); with one, the tower is run for it.
        """
        if image is None:
            if self._last_pre_img is None:
                raise RuntimeError("encode_image_pre() with no argument needs a prior "
                                   "encode_image() call in the same step")
            return self._last_pre_img
        return self.visual(image.type(self.dtype), return_pre=True)[1]

    def encode_text(self, tokens) -> torch.Tensor:
        """Projected EOS state ``(B, embed_dim)`` for tokenised CLIP text (ids or ids/mask dict)."""
        ids = tokens["input_ids"] if isinstance(tokens, dict) else tokens
        return self.transformer(ids)

    def encode_text_emb(self, emb: torch.Tensor) -> torch.Tensor:
        raise ValueError("LaionCLIP encodes tokenised text; precomputed text embeddings are not "
                         "supported (use image_backend='dinov2' with precomputed_text=True)")

    def encode_text_pre(self, tokens) -> torch.Tensor:
        """Pooled (EOS) hidden state before ``text_projection``, ``(B, text_width)``, detached."""
        ids = tokens["input_ids"] if isinstance(tokens, dict) else tokens
        tt = self.transformer
        x = tt.token_embedding(ids)
        seq_len = x.shape[1]
        x = x + tt.positional_embedding[:seq_len].to(x.dtype)
        attn_mask = tt.build_attention_mask(seq_len, x.device)
        x = tt.transformer(x.permute(1, 0, 2), attn_mask).permute(1, 0, 2)
        x = tt.ln_final(x)
        return x[torch.arange(x.shape[0], device=x.device), ids.argmax(dim=-1)].detach()

    def forward(self, image, text):
        image_features = self.encode_image(image)
        text_features = self.encode_text(text)

        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)

        logits_per_image = self.logits(image_features, text_features)
        logits_per_text = logits_per_image.t()

        return logits_per_image, logits_per_text

    def logits(self, image_features, text_features):
        """exp(scale) * <img, txt> (+ bias) for already L2-normalised features, shape (N_img, N_txt)."""
        logits = self.logit_scale.exp() * image_features @ text_features.t()
        if self.logit_bias is not None:
            logits = logits + self.logit_bias
        return logits
