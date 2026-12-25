"""
Multimodal architectures for Phase 5:
  1. ConcatFusionClassifier (DistilBERT + ResNet50 feature concatenation)
  2. CrossModalAttentionClassifier (DistilBERT + ResNet50 bidirectional cross-attention + cosine similarity)
Both explicitly handle missing modalities via learnable fallback embeddings and modality masks.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from transformers import AutoModel


class MultimodalBaseEncoder(nn.Module):
    """Shared DistilBERT + ResNet50 encoders with learnable missing-modality embeddings."""

    def __init__(
        self,
        *,
        text_model_name: str = "distilbert-base-uncased",
        proj_dim: int = 256,
        freeze_text_layers: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        if freeze_text_layers > 0:
            for p in self.text_encoder.embeddings.parameters():
                p.requires_grad = False
            for layer in self.text_encoder.transformer.layer[:freeze_text_layers]:
                for p in layer.parameters():
                    p.requires_grad = False

        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        for name, param in resnet.named_parameters():
            if not name.startswith(("layer4.", "fc.")):
                param.requires_grad = False
        resnet.fc = nn.Identity()
        self.image_encoder = resnet

        self.text_proj = nn.Sequential(
            nn.Linear(768, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.image_proj = nn.Sequential(
            nn.Linear(2048, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.missing_text_emb = nn.Parameter(torch.zeros(1, proj_dim))
        self.missing_image_emb = nn.Parameter(torch.zeros(1, proj_dim))
        nn.init.normal_(self.missing_text_emb, std=0.02)
        nn.init.normal_(self.missing_image_emb, std=0.02)

    def encode_modalities(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        images: torch.Tensor,
        has_text: torch.Tensor,
        has_image: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = input_ids.size(0)
        t_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        z_t = self.text_proj(t_out)

        i_out = self.image_encoder(images)
        z_i = self.image_proj(i_out)

        m_t = has_text.view(bsz, 1).float()
        m_i = has_image.view(bsz, 1).float()
        z_t = m_t * z_t + (1.0 - m_t) * self.missing_text_emb.expand(bsz, -1)
        z_i = m_i * z_i + (1.0 - m_i) * self.missing_image_emb.expand(bsz, -1)

        cos_sim = F.cosine_similarity(z_t, z_i, dim=-1, eps=1e-6)
        return z_t, z_i, cos_sim


class ConcatFusionClassifier(nn.Module):
    """Initial multimodal fusion baseline: projected feature concatenation + MLP."""

    def __init__(
        self,
        num_classes: int,
        *,
        text_model_name: str = "distilbert-base-uncased",
        proj_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.encoder = MultimodalBaseEncoder(
            text_model_name=text_model_name,
            proj_dim=proj_dim,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(proj_dim * 2, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, num_classes),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        images: torch.Tensor,
        has_text: torch.Tensor,
        has_image: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_t, z_i, cos_sim = self.encoder.encode_modalities(
            input_ids, attention_mask, images, has_text, has_image
        )
        fused = torch.cat([z_t, z_i], dim=-1)
        logits = self.head(fused)
        return logits, cos_sim


class CrossModalAttentionClassifier(nn.Module):
    """
    Second fusion approach: bidirectional multi-head cross-modal attention
    plus elementwise interaction and explicit cosine similarity feature.
    """

    def __init__(
        self,
        num_classes: int,
        *,
        text_model_name: str = "distilbert-base-uncased",
        proj_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.encoder = MultimodalBaseEncoder(
            text_model_name=text_model_name,
            proj_dim=proj_dim,
            dropout=dropout,
        )
        self.t2i_attn = nn.MultiheadAttention(proj_dim, num_heads, dropout=0.2, batch_first=True)
        self.i2t_attn = nn.MultiheadAttention(proj_dim, num_heads, dropout=0.2, batch_first=True)
        self.norm_t = nn.LayerNorm(proj_dim)
        self.norm_i = nn.LayerNorm(proj_dim)

        self.head = nn.Sequential(
            nn.Linear(proj_dim * 3 + 1, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, num_classes),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        images: torch.Tensor,
        has_text: torch.Tensor,
        has_image: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_t, z_i, cos_sim = self.encoder.encode_modalities(
            input_ids, attention_mask, images, has_text, has_image
        )
        qt = z_t.unsqueeze(1)
        qi = z_i.unsqueeze(1)
        att_t, _ = self.t2i_attn(qt, qi, qi)
        att_i, _ = self.i2t_attn(qi, qt, qt)
        h_t = self.norm_t(z_t + att_t.squeeze(1))
        h_i = self.norm_i(z_i + att_i.squeeze(1))
        inter = h_t * h_i

        fused = torch.cat([h_t, h_i, inter, cos_sim.unsqueeze(-1)], dim=-1)
        logits = self.head(fused)
        return logits, cos_sim
