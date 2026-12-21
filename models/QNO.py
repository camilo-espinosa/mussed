# Copyright 2026 Hongyu Sun
# Licensed under the Apache License, Version 2.0

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch_geometric.nn import MessagePassing


class Feedforward(nn.Module):
    def __init__(self, channel_size: int, hidden_size: int):
        super().__init__()
        self.fc1 = nn.Linear(channel_size * 2 + 4, hidden_size)
        self.fc2 = nn.Linear(hidden_size, channel_size)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)
        return x.permute(0, 2, 1)


class FeedforwardAggre(nn.Module):
    def __init__(self, channel_size: int, hidden_size: int):
        super().__init__()
        self.fc1 = nn.Linear(channel_size * 2, hidden_size)
        self.fc2 = nn.Linear(hidden_size, channel_size)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)
        return x.permute(0, 2, 1)


class GNO(MessagePassing):
    def __init__(self, in_channels: int):
        super().__init__(aggr="mean", node_dim=-3)
        hidden = in_channels * 4
        self.edge = Feedforward(in_channels, hidden)
        self.aggre = FeedforwardAggre(in_channels, hidden)

    def forward(self, x, edge_index):
        return self.propagate(
            edge_index[:2, :].to(torch.int64),
            x=x,
            xloc=edge_index[2:, :]
        )

    def message(self, x_i, x_j, xloc):
        nedge = xloc.shape[1]
        loc_i = torch.zeros((nedge, 2, x_i.shape[-1]), device=x_i.device)
        loc_j = torch.zeros((nedge, 2, x_j.shape[-1]), device=x_j.device)

        loc_i[:, 0, :] = xloc[0, :].view(-1, 1)
        loc_i[:, 1, :] = xloc[1, :].view(-1, 1)
        loc_j[:, 0, :] = xloc[2, :].view(-1, 1)
        loc_j[:, 1, :] = xloc[3, :].view(-1, 1)

        tmp = torch.cat([x_i, loc_i, x_j, loc_j], dim=1)
        return self.edge(tmp)

    def update(self, aggr_out, x):
        tmp = torch.cat([aggr_out, x], dim=1)
        return self.aggre(tmp)


class SpectralConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dim1: int, modes1: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = int(modes1)
        self.dim1 = int(dim1)
        scale = 1 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.rand(
                in_channels, out_channels, self.modes1, dtype=torch.cfloat
            )
        )

    def compl_mul1d(self, x, weights):
        return torch.einsum("bix,iox->box", x, weights)

    def forward(self, x, dim1=None):
        if dim1 is not None:
            self.dim1 = int(dim1)

        batchsize = x.shape[0]
        x_ft = torch.fft.rfft(x, norm="forward")

        out_ft = torch.zeros(
            batchsize,
            self.out_channels,
            self.dim1 // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )

        modes = min(self.modes1, x_ft.shape[-1], out_ft.shape[-1])
        out_ft[:, :, :modes] = self.compl_mul1d(
            x_ft[:, :, :modes],
            self.weights1[:, :, :modes]
        )

        return torch.fft.irfft(out_ft, n=self.dim1, norm="forward")


class PointwiseOp1D(nn.Module):
    def __init__(self, in_codim: int, out_codim: int, dim1: int):
        super().__init__()
        self.conv = nn.Conv1d(int(in_codim), int(out_codim), 1)
        self.dim1 = int(dim1)

    def forward(self, x, dim1=None):
        if dim1 is None:
            dim1 = self.dim1
        x_out = self.conv(x)
        return F.interpolate(
            x_out,
            size=int(dim1),
            mode="linear",
            align_corners=True
        )


class FNO1D(nn.Module):
    def __init__(
        self,
        in_codim: int,
        out_codim: int,
        modes1: int,
        dim1: int,
        normalize: bool = True,
        non_lin: bool = True,
    ):
        super().__init__()
        self.conv = SpectralConv1d(in_codim, out_codim, int(dim1), int(modes1))
        self.w = PointwiseOp1D(in_codim, out_codim, int(dim1))
        self.normalize = normalize
        self.non_lin = non_lin

        if normalize:
            self.normalize_layer = nn.InstanceNorm1d(int(out_codim), affine=True)

    def forward(self, x):
        x_out = self.conv(x) + self.w(x)

        if self.normalize:
            x_out = self.normalize_layer(x_out)

        if self.non_lin:
            x_out = F.gelu(x_out)

        return x_out


class QNO(pl.LightningModule):
    def __init__(self, modes: int = 24, width: int = 48, lr: float = 1e-4):
        super().__init__()
        self.save_hyperparameters()

        self.modes1 = modes
        self.width = width
        self.lr = lr
        self.padding = 50
        self.nt_cut = 1500

        self.criterion = nn.BCEWithLogitsLoss()
        self.regloss = nn.MSELoss()
        self.loss_weights = [1.0, 10.0]

        self.fc0 = nn.Linear(7, self.width)

        self.fno0 = FNO1D(self.width, self.width, self.modes1, self.nt_cut + self.padding * 2)
        self.gno0 = GNO(self.width)

        self.fno1 = FNO1D(self.width, self.width * 2, self.modes1 // 2, 500)
        self.gno1 = GNO(self.width * 2)

        self.fno2 = FNO1D(self.width * 2, self.width * 4, self.modes1 // 3, 100)
        self.gno2 = GNO(self.width * 4)

        self.fno3 = FNO1D(self.width * 4, self.width * 4, self.modes1 // 3, 50)
        self.fno4 = FNO1D(self.width * 4, self.width // 2, self.modes1 // 3, 50)

        self.fc_class_1 = nn.Linear(self.width * 25, self.width * 2)
        self.fc_class_2 = nn.Linear(self.width * 2, 2)

        self.fc_reg_1 = nn.Linear(self.width * 25, self.width * 2)
        self.fc_reg_2 = nn.Linear(self.width * 2, 4)

    def forward(self, batch):
        x, edge_index = batch[0], batch[2]

        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=2)
        x = F.pad(x, [self.padding, self.padding], mode="constant", value=0)

        x = torch.squeeze(x, dim=0)
        edge_index = torch.squeeze(edge_index, dim=0)

        x = x.permute(0, 2, 1)
        x = self.fc0(x)
        x = x.permute(0, 2, 1)

        x = self.fno0(x)
        x = self.gno0(x, edge_index)

        x = self.fno1(x)
        x = self.gno1(x, edge_index)

        x = self.fno2(x)
        x = self.gno2(x, edge_index)

        x = self.fno3(x)
        x = self.fno4(x)

        x = x.view(x.size(0), -1)

        x_class = F.gelu(self.fc_class_1(x))
        x_class = self.fc_class_2(x_class)

        x_reg = F.gelu(self.fc_reg_1(x))
        x_reg = self.fc_reg_2(x_reg)
        x_reg = torch.mean(x_reg, dim=0)

        return x_class, x_reg

    def get_grid(self, shape, device):
        nbatch, nstation, size_t = shape[0], shape[1], shape[3]
        gridx = torch.linspace(0, 1, size_t, dtype=torch.float, device=device)
        gridx = gridx.reshape(1, 1, 1, size_t).repeat(nbatch, nstation, 1, 1)
        return gridx

    def training_step(self, batch, batch_idx):
        nsta = batch[0][0].shape[0]

        y_class = torch.squeeze(batch[1], dim=0)
        y_reg = torch.squeeze(batch[3], dim=0)

        y_hat_class, y_hat_reg = self.forward(batch)

        loss_class = self.criterion(y_hat_class, y_class) * self.loss_weights[0]
        loss_reg = self.regloss(y_hat_reg, y_reg) * self.loss_weights[1]
        loss = loss_class + loss_reg

        self.log("train_loss", loss, on_epoch=True, prog_bar=True, logger=True)
        self.log("train_loss_class", loss_class, on_epoch=True, prog_bar=True, logger=True)
        self.log("train_loss_reg", loss_reg, on_epoch=True, prog_bar=True, logger=True)
        self.log("nsta", float(nsta), on_epoch=True, prog_bar=True, logger=True)

        return {
            "loss": loss,
            "train_loss_class": loss_class,
            "train_loss_reg": loss_reg,
            "nsta": nsta,
        }

    def validation_step(self, batch, batch_idx):
        y_class = torch.squeeze(batch[1], dim=0)
        y_reg = torch.squeeze(batch[3], dim=0)

        y_hat_class, y_hat_reg = self.forward(batch)

        loss_class = self.criterion(y_hat_class, y_class) * self.loss_weights[0]
        loss_reg = self.regloss(y_hat_reg, y_reg) * self.loss_weights[1]
        loss = loss_class + loss_reg

        self.log("val_loss", loss, on_epoch=True, prog_bar=True, logger=True)
        self.log("val_loss_class", loss_class, on_epoch=True, prog_bar=True, logger=True)
        self.log("val_loss_reg", loss_reg, on_epoch=True, prog_bar=True, logger=True)

        return {
            "val_loss": loss,
            "val_loss_class": loss_class,
            "val_loss_reg": loss_reg,
        }

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.1,
            patience=10,
            #verbose=True,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }