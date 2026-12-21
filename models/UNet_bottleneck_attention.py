from collections import OrderedDict
import math
import torch.nn.functional as F
import torch
import torch.nn as nn

# This script uses a model implementation from the following GitHub repository:
# U-Net for brain segmentation: https://github.com/mateuszbuda/brain-segmentation-pytorch

# The model is utilized as-is from the repository and follows the
# original documentation and usage guidelines.


class UNetBottleneckAttention(nn.Module):
    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        init_features=32,
        depth=4,
        bottleneck_attn_heads=4,
        bottleneck_attn_dropout=0.0,
        bottleneck_attn_ff_mult=2,
        feature_dropout=0.0,
        target_samples=8192,
    ):
        super().__init__()

        if in_channels < 1:
            raise ValueError("in_channels must be positive")
        self.in_channels = in_channels
        if not isinstance(depth, int) or depth < 1:
            raise ValueError("depth must be a positive integer")
        if not isinstance(target_samples, int) or target_samples < 1:
            raise ValueError("target_samples must be a positive integer")
        self.depth = depth
        self.target_samples = target_samples
        if feature_dropout < 0.0 or feature_dropout >= 1.0:
            raise ValueError(
                f"feature_dropout must be in [0, 1). Got: {feature_dropout}."
            )
        self.feature_dropout_p = float(feature_dropout)

        features = init_features
        self.encoder_list = nn.ModuleList()
        self.pool_list = nn.ModuleList()
        self.decoder_list = nn.ModuleList()
        self.upconv_list = nn.ModuleList()

        feat_in = in_channels
        for idx in range(depth):
            feat_out = features * 2 ** (idx)
            encoder = self._block(
                feat_in,
                feat_out,
                name=f"enc{idx}",
                feature_dropout=self.feature_dropout_p,
            )
            feat_in = feat_out
            pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.encoder_list.append(encoder)
            self.pool_list.append(pool)

        self.bottleneck_channels = features * 2**depth
        self.bottleneck = self._block(
            features * 2 ** (depth - 1),
            features * 2**depth,
            name="bottleneck",
            feature_dropout=self.feature_dropout_p,
        )

        if self.bottleneck_channels % bottleneck_attn_heads != 0:
            raise ValueError(
                "bottleneck channels must be divisible by bottleneck_attn_heads. "
                f"Got C={self.bottleneck_channels}, heads={bottleneck_attn_heads}."
            )

        self.bottleneck_attn_norm1 = nn.LayerNorm(self.bottleneck_channels)
        self.bottleneck_attn = nn.MultiheadAttention(
            embed_dim=self.bottleneck_channels,
            num_heads=bottleneck_attn_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.bottleneck_attn_norm2 = nn.LayerNorm(self.bottleneck_channels)
        self.bottleneck_ff = nn.Sequential(
            nn.Linear(
                self.bottleneck_channels,
                self.bottleneck_channels * bottleneck_attn_ff_mult,
            ),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(
                self.bottleneck_channels * bottleneck_attn_ff_mult,
                self.bottleneck_channels,
            ),
            nn.Identity(),
        )

        for idx in range(depth):
            feat_in = features * 2 ** (depth - idx)
            feat_out = features * 2 ** (depth - 1 - idx)

            upconv = nn.ConvTranspose2d(feat_in, feat_out, kernel_size=2, stride=2)
            self.upconv_list.append(upconv)

            decoder = self._block(
                feat_in,
                feat_out,
                name=f"dec{depth-idx}",
                feature_dropout=self.feature_dropout_p,
            )
            self.decoder_list.append(decoder)

        self.final_dropout = nn.Identity()

        self.conv = nn.Conv2d(
            in_channels=features, out_channels=out_channels, kernel_size=1
        )

    def _apply_bottleneck_attention(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        x_seq = x.flatten(2).transpose(1, 2)

        x_norm = self.bottleneck_attn_norm1(x_seq)
        x_attn, _ = self.bottleneck_attn(x_norm, x_norm, x_norm, need_weights=False)
        x_seq = x_seq + x_attn
        x_seq = x_seq + self.bottleneck_ff(self.bottleneck_attn_norm2(x_seq))

        return x_seq.transpose(1, 2).reshape(batch_size, channels, height, width)

    def forward(self, x):
        stations = x.shape[1] if x.ndim >= 2 else 0
        x = self._waveforms_to_image(x)
        encodings = []
        for i in range(len(self.encoder_list)):
            x = self.encoder_list[i](x)
            encodings.append(x)
            if i < len(self.pool_list):  # Avoid index error
                x = self.pool_list[i](x)

        x = self.bottleneck(x)
        x = self._apply_bottleneck_attention(x)

        for i in range(len(self.decoder_list)):
            x = self.upconv_list[i](x)
            x = torch.cat((x, encodings[-(i + 1)]), dim=1)
            x = self.decoder_list[i](x)
        x = self.final_dropout(x)
        return self._image_logits_to_trace(self.conv(x), stations)

    def _image_dimensions(self, stations):
        """Choose the smallest pooling-compatible square with >= target samples."""
        if stations < 1:
            raise ValueError("At least one station is required")
        multiple = math.lcm(stations, 2 ** self.depth)
        pixels = stations * self.target_samples
        minimum = math.isqrt(pixels - 1) + 1
        size = ((minimum + multiple - 1) // multiple) * multiple
        return size, size * size // stations

    def _waveforms_to_image(self, x):
        """Map [B, S, C, T] to [B, C, N, N], retaining component channels."""
        if x.ndim == 3:
            x = x.unsqueeze(2)
        if x.ndim != 4 or min(x.shape) < 1:
            raise ValueError(f"Expected nonempty [B, S, C, T] or [B, S, T], got {tuple(x.shape)}")
        batch, stations, components, length = x.shape
        if components != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} components, got {components}")
        size, trace_length = self._image_dimensions(stations)
        x = x[..., :trace_length]
        x = F.pad(x, (0, max(0, trace_length - length)))
        patches_per_trace = size // stations
        x = x.reshape(batch, stations, components, patches_per_trace, size)
        return x.permute(0, 2, 3, 1, 4).reshape(batch, components, size, size)

    def _image_logits_to_trace(self, logits, stations):
        size, trace_length = self._image_dimensions(stations)
        if logits.ndim != 4 or tuple(logits.shape[2:]) != (size, size):
            raise ValueError(f"Expected image logits [B, C, {size}, {size}], got {tuple(logits.shape)}")
        batch, classes = logits.shape[:2]
        patches = logits.reshape(batch, classes, size // stations, stations, size)
        return patches.mean(dim=3).reshape(batch, classes, trace_length)

    @staticmethod
    def _block(in_channels, features, name, feature_dropout):
        _ = feature_dropout
        dropout = nn.Identity()
        return nn.Sequential(
            OrderedDict(
                [
                    (
                        name + "conv1",
                        nn.Conv2d(
                            in_channels=in_channels,
                            out_channels=features,
                            kernel_size=3,
                            padding=1,
                            bias=False,
                        ),
                    ),
                    (name + "norm1", nn.BatchNorm2d(num_features=features)),
                    (name + "relu1", nn.ReLU(inplace=True)),
                    (name + "drop1", dropout),
                    (
                        name + "conv2",
                        nn.Conv2d(
                            in_channels=features,
                            out_channels=features,
                            kernel_size=3,
                            padding=1,
                            bias=False,
                        ),
                    ),
                    (name + "norm2", nn.BatchNorm2d(num_features=features)),
                    (name + "relu2", nn.ReLU(inplace=True)),
                    (name + "drop2", dropout),
                ]
            )
        )
