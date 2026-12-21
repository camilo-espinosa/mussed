"""MuSSED-TCN: a resolution-preserving dilated temporal detector."""

from __future__ import annotations

from typing import Dict
import torch.nn.functional as F

import torch
import torch.nn as nn


class StationAttentionBlock(nn.Module):
    """Self-attention across stations, applied to time-pooled descriptors.

    Input/Output: [B, S, C, T]. Stations are pooled over time, attend to one
    another, and the per-station update is broadcast back over the time axis.
    Permutation-equivariant over the station dimension.
    """

    def __init__(
        self,
        channels: int,
        heads: int = 4,
        ff_mult: int = 2,
        attention_dropout: float = 0.0,
    ):
        super().__init__()
        if channels % heads != 0:
            raise ValueError(
                f"station-attention channels ({channels}) must be divisible "
                f"by heads ({heads})."
            )
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(
            channels, heads, dropout=attention_dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(channels)
        self.ff = nn.Sequential(
            nn.Linear(channels, channels * ff_mult),
            nn.GELU(),
            nn.Linear(channels * ff_mult, channels),
        )
        self.last_attn_weights: torch.Tensor | None = None
        self.last_station_weights: torch.Tensor | None = None
        self.capture_attention_weights = False

    def forward(
        self,
        x: torch.Tensor,
        station_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pooled = x.mean(dim=-1)  # [B, S, C]
        normed = self.norm1(pooled)
        attn_out, attn_weights = self.attn(
            normed,
            normed,
            normed,
            need_weights=True,
            average_attn_weights=False,
            key_padding_mask=station_key_padding_mask,
        )
        if self.capture_attention_weights:
            self.last_attn_weights = attn_weights.detach()
        else:
            self.last_attn_weights = None
        station_weights = attn_weights.mean(dim=1).mean(dim=1)  # [B, S]
        station_weights = station_weights * station_weights.shape[-1]
        if station_key_padding_mask is not None:
            station_weights = station_weights.masked_fill(station_key_padding_mask, 0.0)
        self.last_station_weights = station_weights.detach()
        pooled = pooled + attn_out
        pooled = pooled + self.ff(self.norm2(pooled))
        return x + pooled[:, :, :, None]


class SegmentationQueryHead(nn.Module):
    """Mask-conditioned multi-query head with learned start/end decoding.

    Input: fused memory [B, D, T]. Outputs class/confidence, dense query mask
    logits, and normalized start/end times predicted through a learned
    boundary decoder. Query cross-attention is optional.
    """

    def __init__(
        self,
        input_dim: int,
        num_queries: int,
        query_head_channels: int,
        num_classes: int = 6,
        query_head_kernel_size: int = 31,
        use_query_cross_attention: bool = False,
        boundary_attn_heads: int = 4,
        attention_dropout: float = 0.0,
    ):
        super().__init__()

        if input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {input_dim}.")
        if num_queries < 1:
            raise ValueError(f"num_queries must be >= 1, got {num_queries}.")
        if query_head_channels < 1:
            raise ValueError(
                f"query_head_channels must be >= 1, got {query_head_channels}."
            )
        if query_head_kernel_size < 1 or query_head_kernel_size % 2 == 0:
            raise ValueError(
                "query_head_kernel_size must be a positive odd integer, got "
                f"{query_head_kernel_size}."
            )
        if use_query_cross_attention:
            if boundary_attn_heads < 1:
                raise ValueError(
                    f"boundary_attn_heads must be >= 1, got {boundary_attn_heads}."
                )
            if query_head_channels % boundary_attn_heads != 0:
                raise ValueError(
                    "query_head_channels must be divisible by boundary_attn_heads, got "
                    f"query_head_channels={query_head_channels}, "
                    f"boundary_attn_heads={boundary_attn_heads}."
                )
        self.num_queries = int(num_queries)
        self.query_head_channels = int(query_head_channels)
        self.use_query_cross_attention = bool(use_query_cross_attention)
        self.eps = 1e-6

        self.query_feature_extractor = nn.Sequential(
            nn.Conv1d(
                input_dim,
                self.num_queries * self.query_head_channels,
                kernel_size=int(query_head_kernel_size),
                padding=int(query_head_kernel_size) // 2,
                bias=False,
            ),
            nn.BatchNorm1d(self.num_queries * self.query_head_channels, eps=1e-3),
            nn.ReLU(),
        )

        self.class_head = nn.Linear(self.query_head_channels, num_classes)
        self.confidence_head = nn.Linear(self.query_head_channels, 1)
        self.mask_logits_head = nn.Conv1d(self.query_head_channels, 1, kernel_size=1)
        if self.use_query_cross_attention:
            self.mask_context_proj = nn.Sequential(
                nn.Conv1d(
                    self.query_head_channels + 1,
                    self.query_head_channels,
                    kernel_size=1,
                    bias=False,
                ),
                nn.BatchNorm1d(self.query_head_channels, eps=1e-3),
                nn.ReLU(),
            )
            self.query_cross_attn_norm = nn.LayerNorm(self.query_head_channels)
            self.query_cross_attn = nn.MultiheadAttention(
                embed_dim=self.query_head_channels,
                num_heads=int(boundary_attn_heads),
                dropout=attention_dropout,
                batch_first=True,
            )
            self.query_cross_ff_norm = nn.LayerNorm(self.query_head_channels)
            self.query_cross_ff = nn.Sequential(
                nn.Linear(self.query_head_channels, self.query_head_channels * 2),
                nn.GELU(),
                nn.Linear(self.query_head_channels * 2, self.query_head_channels),
            )
        else:
            self.mask_context_proj = None
            self.query_cross_attn_norm = None
            self.query_cross_attn = None
            self.query_cross_ff_norm = None
            self.query_cross_ff = None
        self.start_end_logits_head = nn.Sequential(
            nn.Conv1d(
                self.query_head_channels * 2 + 1,
                self.query_head_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm1d(self.query_head_channels, eps=1e-3),
            nn.ReLU(),
            nn.Conv1d(self.query_head_channels, 2, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(
                "SegmentationQueryHead expects [B, D, T], " f"got {tuple(x.shape)}."
            )

        batch_size, _, t_len = x.shape
        query_features = self.query_feature_extractor(x)
        query_features = query_features.view(
            batch_size,
            self.num_queries,
            self.query_head_channels,
            t_len,
        )

        flat_q = query_features.reshape(
            batch_size * self.num_queries,
            self.query_head_channels,
            t_len,
        )

        time_grid = torch.linspace(
            0.0,
            1.0,
            steps=t_len,
            device=x.device,
            dtype=x.dtype,
        )[None, :]

        mask_logits = self.mask_logits_head(flat_q).squeeze(1)
        mask_probs = torch.sigmoid(mask_logits).clamp(min=self.eps, max=1.0 - self.eps)
        mask_weights = mask_probs / mask_probs.sum(dim=-1, keepdim=True).clamp_min(
            self.eps
        )

        # Mask-conditioned token can be optionally refined by query-to-time cross attention.
        pooled = (flat_q * mask_weights[:, None, :]).sum(dim=-1)
        if self.use_query_cross_attention:
            query_token = pooled[:, None, :]
            mask_context = self.mask_context_proj(
                torch.cat([flat_q, mask_probs[:, None, :]], dim=1)
            ).transpose(1, 2)
            query_normed = self.query_cross_attn_norm(query_token)
            attn_out, _ = self.query_cross_attn(
                query=query_normed,
                key=mask_context,
                value=mask_context,
                need_weights=False,
            )
            query_token = query_token + attn_out
            query_token = query_token + self.query_cross_ff(
                self.query_cross_ff_norm(query_token)
            )
            pooled = query_token[:, 0, :]

        class_logits = self.class_head(pooled).view(batch_size, self.num_queries, -1)
        confidence_logits = self.confidence_head(pooled).view(
            batch_size, self.num_queries, 1
        )

        boundary_logits = self.start_end_logits_head(
            torch.cat(
                [
                    flat_q,
                    pooled[:, :, None].expand(-1, -1, t_len),
                    mask_probs[:, None, :],
                ],
                dim=1,
            )
        )
        start_prob = torch.softmax(boundary_logits[:, 0, :], dim=-1)
        end_prob = torch.softmax(boundary_logits[:, 1, :], dim=-1)
        start = (start_prob * time_grid).sum(dim=-1).unsqueeze(-1)
        end = (end_prob * time_grid).sum(dim=-1).unsqueeze(-1)
        start = start.view(batch_size, self.num_queries, 1)
        end = end.view(batch_size, self.num_queries, 1)
        start_ordered = torch.minimum(start, end)
        end_ordered = torch.maximum(start, end)

        predictions: Dict[str, torch.Tensor] = {
            "class_logits": class_logits,
            "confidence_logits": confidence_logits,
            "mask_logits": mask_logits.view(batch_size, self.num_queries, t_len),
            "start": start_ordered,
            "end": end_ordered,
        }

        return predictions


class DilatedResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, kernel_size: int = 17):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.depthwise_norm = nn.BatchNorm1d(channels, eps=1e-3)
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.pointwise_norm = nn.BatchNorm1d(channels, eps=1e-3)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.activation(self.depthwise_norm(self.depthwise(x)))
        y = self.pointwise_norm(self.pointwise(y))
        return self.activation(x + y)


class MultiStationDilatedEncoder(nn.Module):
    """Shared dilated temporal processing with permutation-equivariant station fusion."""

    def __init__(
        self,
        channels: int,
        num_blocks: int,
        station_attn_heads: int = 4,
        station_attn_ff_mult: int = 2,
        feature_dropout: float = 0.0,
        attention_dropout: float = 0.0,
        in_components: int = 3,
    ):
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be positive, got {channels}.")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}.")
        if not isinstance(in_components, int) or isinstance(in_components, bool) or in_components < 1:
            raise ValueError(f"in_components must be a positive integer, got {in_components}.")
        if not 0.0 <= feature_dropout <= 1.0:
            raise ValueError(
                f"feature_dropout must be in [0, 1], got {feature_dropout}."
            )
        if not 0.0 <= attention_dropout <= 1.0:
            raise ValueError(
                f"attention_dropout must be in [0, 1], got {attention_dropout}."
            )
        self.in_components = in_components
        self.feature_dropout = nn.Dropout(float(feature_dropout))
        self.stem = nn.Sequential(
            nn.Conv1d(in_components, channels, kernel_size=17, stride=2, padding=8, bias=False),
            nn.BatchNorm1d(channels, eps=1e-3),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [
                DilatedResidualBlock(channels, dilation=2 ** (i % 9))
                for i in range(num_blocks)
            ]
        )
        self.mid_station_attention = StationAttentionBlock(
            channels,
            station_attn_heads,
            station_attn_ff_mult,
            attention_dropout=attention_dropout,
        )
        self.station_attention = StationAttentionBlock(
            channels,
            station_attn_heads,
            station_attn_ff_mult,
            attention_dropout=attention_dropout,
        )
        self.mid_attention_index = max(0, num_blocks // 2 - 1)
        self.output_channels = channels
        self.capture_attention_weights = False

    @staticmethod
    def _valid_scale(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return (~mask).to(dtype)[:, :, None, None]

    @staticmethod
    def _fuse_stations(
        features: torch.Tensor,
        missing_mask: torch.Tensor,
        station_weights: torch.Tensor | None,
    ) -> torch.Tensor:
        if station_weights is None or station_weights.shape != missing_mask.shape:
            raise RuntimeError(
                "Station attention did not produce valid fusion weights."
            )
        weights = station_weights.to(features.dtype).masked_fill(missing_mask, 0.0)
        denominator = weights.sum(dim=1, keepdim=True)
        if (denominator <= 0).any():
            raise RuntimeError(
                "No valid station-attention weights remain after masking."
            )
        return (features * (weights / denominator)[:, :, None, None]).sum(dim=1)

    def forward(self, x: torch.Tensor, station_valid: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[2] != self.in_components:
            raise ValueError(
                f"Expected input [B, S, {self.in_components}, T], got {tuple(x.shape)}."
            )
        if not isinstance(station_valid, torch.Tensor) or station_valid.dtype != torch.bool:
            raise ValueError("station_valid must be a boolean torch tensor of shape [B, S].")
        if tuple(station_valid.shape) != tuple(x.shape[:2]):
            raise ValueError(f"station_valid must have shape {tuple(x.shape[:2])}, got {tuple(station_valid.shape)}.")
        if station_valid.device != x.device:
            raise ValueError("station_valid and x must be on the same device.")
        missing_mask = ~station_valid
        if missing_mask.all(dim=1).any():
            raise RuntimeError("At least one station must be present in every sample.")

        batch_size, stations, components, time_steps = x.shape
        valid_indices = station_valid.reshape(-1).nonzero(as_tuple=True)[0]
        valid_scale = self._valid_scale(missing_mask, x.dtype)
        # Process only valid stations, so missing slots cannot alter batch norm.
        valid_x = x.reshape(batch_size * stations, components, time_steps)[valid_indices]
        valid_features = self.stem(valid_x)
        y = valid_features.new_zeros(batch_size * stations, self.output_channels, valid_features.shape[-1])
        y = y.index_copy(0, valid_indices, valid_features)
        y = y.reshape(batch_size, stations, self.output_channels, y.shape[-1])
        y = self.feature_dropout(y) * valid_scale

        station_weights: torch.Tensor | None = None
        for index, block in enumerate(self.blocks):
            flat = y.reshape(batch_size * stations, self.output_channels, -1)
            valid_features = block(flat[valid_indices])
            flat = valid_features.new_zeros(flat.shape).index_copy(0, valid_indices, valid_features)
            y = flat.reshape(batch_size, stations, self.output_channels, flat.shape[-1])
            y = self.feature_dropout(y) * valid_scale
            if index == self.mid_attention_index:
                y = self.mid_station_attention(y, station_key_padding_mask=missing_mask)
                y = self.feature_dropout(y) * valid_scale
            if index == len(self.blocks) - 1:
                y = self.station_attention(y, station_key_padding_mask=missing_mask)
                station_weights = self.station_attention.last_station_weights
                y = self.feature_dropout(y) * valid_scale

        return self._fuse_stations(y, missing_mask, station_weights)


class MuSSEDTCN(nn.Module):
    """Detector for [batch, station, component, time] with a boolean station mask.

    ``in_components`` is the number of input components per station; ``channels``
    is the number of learned features produced by the shared station encoder.
    """

    def __init__(
        self,
        num_classes: int = 6,
        channels: int = 80,
        num_blocks: int = 20,
        num_queries: int = 1,
        query_dim: int = 128,
        query_head_channels: int = 256,
        query_head_kernel_size: int = 3,
        station_attn_heads: int = 4,
        station_attn_ff_mult: int = 2,
        feature_dropout: float = 0.0,
        attention_dropout: float = 0.0,
        in_components: int = 3,
    ):
        super().__init__()
        if not 0.0 <= feature_dropout <= 1.0:
            raise ValueError(
                f"feature_dropout must be in [0, 1], got {feature_dropout}."
            )
        if not 0.0 <= attention_dropout <= 1.0:
            raise ValueError(
                f"attention_dropout must be in [0, 1], got {attention_dropout}."
            )
        self.encoder = MultiStationDilatedEncoder(
            channels=channels,
            num_blocks=num_blocks,
            station_attn_heads=station_attn_heads,
            station_attn_ff_mult=station_attn_ff_mult,
            feature_dropout=feature_dropout,
            attention_dropout=attention_dropout,
            in_components=in_components,
        )
        self.feature_dropout = nn.Dropout(float(feature_dropout))
        self.memory_projection = nn.Sequential(
            nn.Conv1d(channels, query_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(query_dim, eps=1e-3),
            nn.ReLU(),
        )
        self.detection_head = SegmentationQueryHead(
            input_dim=query_dim,
            num_queries=num_queries,
            query_head_channels=query_head_channels,
            num_classes=num_classes,
            query_head_kernel_size=query_head_kernel_size,
            attention_dropout=attention_dropout,
        )
        self.num_classes = int(num_classes)
        self.num_queries = int(num_queries)
        self.interval_output_format = "start_end"
        self.supports_temporal_attention = False

    def forward(self, x: torch.Tensor, station_valid: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.encoder(x, station_valid)
        predictions = self.detection_head(
            self.feature_dropout(self.memory_projection(features))
        )
        predictions["encoder_features"] = features
        return predictions

    def freeze_encoder(self) -> None:
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False

    def unfreeze_encoder(self) -> None:
        for parameter in self.encoder.parameters():
            parameter.requires_grad = True
