"""MeLA-KaNet: Metric Learning Aware KAN-based Net for Efficient
Hyperspectral Change Detection.

Run: python mela_kanet.py --data-dir /path/to/USA --device cuda
Edit CONFIG below to change dataset filenames, MATLAB keys or training settings.
The segmentation backbone is inspired by U-KAN (Li et al., AAAI 2025).
"""

import argparse
import csv
import json
import math
import os
import platform
import time
from copy import deepcopy
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy.io import loadmat
import sklearn
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, cohen_kappa_score, precision_score,
                             recall_score, f1_score, confusion_matrix)
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm


# Experiment settings
# heldout_patch: split original complete patches before training.
# legacy_scene: split augmented samples and report full-scene metrics.
CONFIG = {'data_dir': '.',
 't1': ['Usa_T1.mat', 'T1'],
 't2': ['Usa_T2.mat', 'T2'],
 'labels': ['Usa_Multiple.mat', 'Multiple'],
 'unchanged_label': 0,
 'expected_classes': 7,
 'task': 'multiclass',
 'protocol': 'heldout_patch',
 'fractions': [0.2, 0.1, 0.7],
 'runs': 10,
 'base_seed': 123,
 'seed_step': 100,
 'cadml_epochs': 500,
 'seg_epochs': 500,
 'cadml_lr': 0.0002,
 'seg_lr': 0.0001,
 'cadml_batch': 64,
 'seg_batch': 4,
 'accumulation': 2,
 'tv_alpha': 0.7,
 'tv_beta': 0.3,
 'ce_weight': 0.5,
 'tv_weight': 0.5,
 'change_threshold': 0.3,
 'mining_fraction': 0.3,
 'positive_repeats': 3,
 'negative_repeats': 1,
 'online_augmentation': True,
 'tsne': True,
 'output_dir': 'outputs_usa'}


# Data augmentation

def augment_pair(img1, img2, lbl):
    imgs1, imgs2, lbls = [img1], [img2], [lbl]
    for k in [1, 2, 3]:
        imgs1.append(np.rot90(img1, k, axes=(0, 1)))
        imgs2.append(np.rot90(img2, k, axes=(0, 1)))
        lbls.append(np.rot90(lbl,  k, axes=(0, 1)))
    for ax in [1, 0]:
        imgs1.append(np.flip(img1, axis=ax))
        imgs2.append(np.flip(img2, axis=ax))
        lbls.append(np.flip(lbl,  axis=ax))
    noise = np.random.normal(0, 0.01, img1.shape).astype(np.float32)
    imgs1.append(np.clip(img1 + noise, 0, 1)); imgs2.append(img2); lbls.append(lbl)
    return imgs1, imgs2, lbls


def online_augment(t1, t2, y):
    if np.random.rand() < 0.3:
        k  = np.random.randint(0, 4)
        t1 = torch.rot90(t1, k, dims=(1, 2))
        t2 = torch.rot90(t2, k, dims=(1, 2))
        y  = torch.rot90(y,  k, dims=(0, 1))
    if np.random.rand() < 0.3:
        t1 = torch.flip(t1, dims=(2,)); t2 = torch.flip(t2, dims=(2,))
        y  = torch.flip(y,  dims=(1,))
    if np.random.rand() < 0.3:
        alpha = float(np.clip(1.0 + 0.15 * np.random.randn(), 0.7, 1.3))
        beta  = float(np.clip(0.05 * np.random.randn(), -0.1, 0.1))
        t1 = torch.clamp(t1 * alpha + beta, 0.0, 1.0)
        t2 = torch.clamp(t2 * alpha + beta, 0.0, 1.0)
    return t1, t2, y


# Data loading and patch extraction

def load_scene(cfg):
    root = Path(cfg['data_dir'])
    def read(name):
        path, key = cfg[name]
        values = loadmat(root / path)
        if key not in values:
            raise KeyError(f'{path}: missing MATLAB variable {key!r}')
        return values[key]
    x1, x2 = [read(key).astype(np.float32) for key in ('t1', 't2')]
    if cfg.get('cube_layout', 'HWC') == 'CHW':
        x1, x2 = [x.transpose(1, 2, 0) for x in (x1, x2)]
    raw = read('labels')
    if raw.ndim == 3 and raw.shape[-1] == 3:
        if not np.all((raw >= 0) & (raw <= 255) & (raw == np.floor(raw))):
            raise ValueError('RGB labels must contain integer values in [0,255].')
        raw = raw.astype(np.int64) @ np.array([65536, 256, 1], dtype=np.int64)
    elif raw.ndim == 3 and raw.shape[-1] == 1:
        raw = raw[..., 0]
    if raw.ndim != 2 or x1.ndim != 3 or x1.shape != x2.shape or x1.shape[:2] != raw.shape:
        raise ValueError(f'Incompatible shapes: {x1.shape}, {x2.shape}, {raw.shape}')
    if not all(np.isfinite(x).all() for x in (x1, x2, raw)) or not np.all(raw == np.floor(raw)):
        raise ValueError('Non-finite data or non-integer class labels.')
    raw = raw.astype(np.int64)
    classes = np.unique(raw).tolist()
    unchanged = cfg.get('unchanged_label', 0)
    if unchanged not in classes or len(classes) < 2:
        raise ValueError(f'Expected unchanged label {unchanged} and at least one change class; found {classes}')
    mapping = {unchanged: 0}
    for label in classes:
        if label != unchanged:
            mapping[label] = 1 if cfg.get('task') == 'binary' else len(mapping)
    y = np.zeros(raw.shape, np.int64)
    for key, value in mapping.items():
        y[raw == key] = value
    if cfg.get('expected_classes') is not None and len(np.unique(y)) != cfg['expected_classes']:
        raise ValueError(f"Expected {cfg['expected_classes']} classes; found {len(np.unique(y))}")
    return x1, x2, y, mapping


def normalize_bands(cube, fit_mask=None):
    flat = cube.reshape(-1, cube.shape[-1])
    fitting = flat if fit_mask is None else flat[fit_mask.ravel()]
    mn, mx = fitting.min(0), fitting.max(0)
    return ((cube - mn) / (mx - mn + 1e-8)).astype(np.float32)


def coordinates(shape, patch=32):
    h, w = shape
    return [(r, c, min(r+patch, h), min(c+patch, w))
            for r in range(0, h, patch) for c in range(0, w, patch)]


def extract_patches(x1, x2, y, coords, patch=32):
    a = np.zeros((len(coords), patch, patch, x1.shape[-1]), np.float32)
    b = np.zeros_like(a)
    labels = np.zeros((len(coords), patch, patch), np.int64)
    for i, (r, c, re, ce) in enumerate(coords):
        a[i, :re-r, :ce-c] = x1[r:re, c:ce]
        b[i, :re-r, :ce-c] = x2[r:re, c:ce]
        labels[i, :re-r, :ce-c] = y[r:re, c:ce]
    return a, b, labels


def split_indices(n, fractions, seed):
    n_train, n_val = int(n * fractions[0]), int(n * fractions[1])
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).numpy()
    parts = order[:n_train], order[n_train:n_train+n_val], order[n_train+n_val:]
    if any(len(p) == 0 for p in parts):
        raise ValueError('Split produces an empty subset. Use more patches or different fractions.')
    return parts


def mask_for(shape, coords, indices):
    mask = np.zeros(shape, bool)
    for i in indices:
        r, c, re, ce = coords[int(i)]
        mask[r:re, c:ce] = True
    return mask


def patch_labels(y, threshold=0.3):
    return ((y > 0).mean(axis=(1, 2)) >= threshold).astype(np.float32)


def expand_training(a, b, y, ids, threshold=0.3, pos_repeats=3, neg_repeats=1):
    aa, bb, yy, parent = [], [], [], []
    for i in ids:
        repeats = pos_repeats if (y[i] > 0).mean() >= threshold else neg_repeats
        for _ in range(repeats):
            a1, b1, y1 = augment_pair(a[i], b[i], y[i])
            aa.extend(a1); bb.extend(b1); yy.extend(y1); parent.extend([i]*len(y1))
    return np.stack(aa), np.stack(bb), np.stack(yy), np.asarray(parent)


class PairDataset(Dataset):
    def __init__(self, a, b, y, augment=False):
        self.a = torch.from_numpy(np.ascontiguousarray(a)).permute(0, 3, 1, 2)
        self.b = torch.from_numpy(np.ascontiguousarray(b)).permute(0, 3, 1, 2)
        self.y = torch.from_numpy(np.ascontiguousarray(y))
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        a, b, y = self.a[i], self.b[i], self.y[i]
        return online_augment(a, b, y) if self.augment else (a, b, y)


# Model architecture

TRUNK_OUT_CH = 64
EMBED_DIM = 128


def reparameterise(mu, log_var):
    std = torch.exp(0.5 * log_var)
    eps = torch.randn_like(std)
    return mu + eps * std


class SiameseTrunk(nn.Module):
    def __init__(self, in_ch, out_ch=TRUNK_OUT_CH):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(in_ch, 32,     3, padding=1), nn.BatchNorm2d(32),     nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(32,    64,     3, padding=1), nn.BatchNorm2d(64),     nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(64,    out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(True),
        )

    def forward(self, x): return self.trunk(x)


class EmbeddingEncoder(nn.Module):
    def __init__(self, in_ch=TRUNK_OUT_CH, emb_dim=EMBED_DIM):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Linear(in_ch, emb_dim * 2)

    def forward(self, feat_map):
        out = self.fc(self.pool(feat_map).flatten(1))
        return out[:, :EMBED_DIM], out[:, EMBED_DIM:]


class SpecificEncoder(nn.Module):
    def __init__(self, emb_dim=EMBED_DIM):
        super().__init__()
        self.fc = nn.Linear(emb_dim, emb_dim * 2)

    def forward(self, z):
        out = self.fc(z)
        return out[:, :EMBED_DIM], out[:, EMBED_DIM:]


class ClassDecoder(nn.Module):
    def __init__(self, emb_dim=EMBED_DIM, num_classes=2):
        super().__init__()
        self.W = nn.Linear(emb_dim, num_classes, bias=False)

    def forward(self, z): return self.W(z)


class DDMLSiameseEncoder(nn.Module):
    def __init__(self, in_ch, trunk_out_ch=TRUNK_OUT_CH,
                 emb_dim=EMBED_DIM, num_classes=2):
        super().__init__()
        self.trunk   = SiameseTrunk(in_ch=in_ch, out_ch=trunk_out_ch)
        self.enc_z   = EmbeddingEncoder(in_ch=trunk_out_ch, emb_dim=emb_dim)
        self.enc_zs  = SpecificEncoder(emb_dim=emb_dim)
        self.decoder = ClassDecoder(emb_dim=emb_dim, num_classes=2)

    def forward(self, x):
        feat              = self.trunk(x)
        mu_z, log_var_z   = self.enc_z(feat)
        z                 = reparameterise(mu_z, log_var_z)
        logits_z          = self.decoder(z)
        mu_zs, log_var_zs = self.enc_zs(z)
        zs                = reparameterise(mu_zs, log_var_zs)
        logits_zs         = self.decoder(zs)
        emb               = F.normalize(mu_z, dim=-1)
        return emb, mu_z, log_var_z, mu_zs, log_var_zs, logits_z, logits_zs

    def features(self, x): return self.trunk(x)


class TrainableSSIMModule(nn.Module):
    def __init__(self, in_channels, feat_channels=32):
        super().__init__()
        self.struct_enc = nn.Sequential(
            nn.Conv2d(in_channels, feat_channels, 3, padding=1),
            nn.BatchNorm2d(feat_channels), nn.ReLU(inplace=True),
            nn.Conv2d(feat_channels, feat_channels, 3, padding=1),
            nn.BatchNorm2d(feat_channels), nn.ReLU(inplace=True),
        )
        self.refine = nn.Conv2d(feat_channels * 2, feat_channels, kernel_size=1)

    def forward(self, t1, t2):
        s1 = self.struct_enc(t1)
        s2 = self.struct_enc(t2)
        return self.refine(torch.cat([s1, s2], dim=1))


def fused_embeddings_hybrid(trunk, ssim_net, t1, t2, out_size=(32, 32)):
    with torch.no_grad():
        f1 = trunk(t1)
        f2 = trunk(t2)
    f_spec  = torch.cat([torch.abs(f2 - f1), f1, f2], dim=1)
    f_struc = ssim_net(t1, t2)
    if f_struc.shape[-2:] != f_spec.shape[-2:]:
        f_struc = F.interpolate(f_struc, size=f_spec.shape[-2:],
                                mode='bilinear', align_corners=False)
    fused = torch.cat([f_spec, f_struc], dim=1)
    return F.interpolate(fused, size=out_size, mode='bilinear', align_corners=False)


class KANSplineLayer2d(nn.Module):
    def __init__(self, in_features, out_features, grid_size=5, spline_order=3,
                 scale_base=1.0, scale_spline=1.0,
                 base_activation=nn.SiLU, grid_range=(-1, 1)):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.grid_size    = grid_size
        self.spline_order = spline_order

        h    = (grid_range[1] - grid_range[0]) / grid_size
        grid = (torch.arange(-spline_order, grid_size + spline_order + 1) * h
                + grid_range[0]).expand(in_features, -1).contiguous()
        self.register_buffer("grid", grid)

        self.base_weight   = nn.Parameter(torch.Tensor(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.Tensor(out_features, in_features, grid_size + spline_order))
        self.spline_scaler = nn.Parameter(torch.Tensor(out_features, in_features))
        self.scale_base    = scale_base
        self.scale_spline  = scale_spline
        self.base_activation = base_activation()
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight,   a=math.sqrt(5) * self.scale_base)
        nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.scale_spline)
        with torch.no_grad():
            nn.init.normal_(self.spline_weight, std=0.1)

    def b_splines(self, x):
        b, c, h, w  = x.shape
        x_r         = x.permute(0, 2, 3, 1).reshape(-1, c).unsqueeze(-1)
        grid        = self.grid
        bases       = ((x_r >= grid[:, :-1]) & (x_r < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                (x_r - grid[:, :-(k+1)]) / (grid[:, k:-1]  - grid[:, :-(k+1)]) * bases[:, :, :-1]
              + (grid[:, k+1:] - x_r)    / (grid[:, k+1:]  - grid[:, 1:(-k)])   * bases[:, :,  1:]
            )
        return bases.view(b, h, w, c, -1)

    def forward(self, x):
        base_out      = F.conv2d(self.base_activation(x),
                                 self.base_weight.view(self.out_features, self.in_features, 1, 1))
        bases         = self.b_splines(x)
        scaled_weight = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        spline_out    = torch.einsum('bhwic,oic->bhwo', bases, scaled_weight)
        spline_out    = spline_out.permute(0, 3, 1, 2).contiguous()
        return base_out + spline_out


class UKANBlock(nn.Module):
    def __init__(self, in_ch, out_ch, grid_size=5):
        super().__init__()
        self.kan = KANSplineLayer2d(in_ch, out_ch, grid_size=grid_size)
        self.dw  = nn.Conv2d(out_ch, out_ch, 3, padding=1, groups=out_ch, bias=False)
        self.bn  = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU()
        self.res = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.dw(self.kan(x))) + self.res(x))


class UKAN(nn.Module):
    def __init__(self, in_channels, out_channels=2,
                 features=(32, 64, 128, 256), grid_size=5):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1 = UKANBlock(in_channels,  features[0], grid_size)
        self.enc2 = UKANBlock(features[0],  features[1], grid_size)
        self.enc3 = UKANBlock(features[1],  features[2], grid_size)
        self.enc4 = UKANBlock(features[2],  features[3], grid_size)
        self.bottleneck = UKANBlock(features[3], features[3], grid_size)
        self.up4  = nn.ConvTranspose2d(features[3], features[2], 2, 2)
        self.dec4 = UKANBlock(features[2] + features[3], features[2], grid_size)
        self.up3  = nn.ConvTranspose2d(features[2], features[1], 2, 2)
        self.dec3 = UKANBlock(features[1] + features[2], features[1], grid_size)
        self.up2  = nn.ConvTranspose2d(features[1], features[0], 2, 2)
        self.dec2 = UKANBlock(features[0] + features[1], features[0], grid_size)
        self.up1  = nn.ConvTranspose2d(features[0], features[0], 2, 2)
        self.dec1 = UKANBlock(features[0] + features[0], features[0], grid_size)
        self.final = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:],
                               mode='bilinear', align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.final(d1)


# Training losses

SIAMESE_MARGIN = 1.0
DDML_ALPHA = 1e-4
DDML_BETA = 1.0
DDML_GAMMA = 1e-7


def ddml_loss(
    emb1, emb2, y_pair,
    mu_z1, log_var_z1, mu_zs1, log_var_zs1, logits_z1, logits_zs1,
    mu_z2, log_var_z2, mu_zs2, log_var_zs2, logits_z2, logits_zs2,
    y_class1, y_class2,
    num_classes=2, margin=SIAMESE_MARGIN,
    alpha=DDML_ALPHA, beta=DDML_BETA, gamma=DDML_GAMMA
):
    d            = torch.norm(emb1 - emb2, p=2, dim=1)
    loss_sim     = (1.0 - y_pair) * d ** 2
    loss_dis     = y_pair * F.relu(margin - d) ** 2
    dml_loss_val = (loss_sim + loss_dis).mean()

    def _agnostic(logits):
        lp      = F.log_softmax(logits, dim=1)
        uniform = torch.full_like(logits, 1.0 / num_classes)
        return F.kl_div(lp, uniform, reduction='batchmean')

    agnostic_loss_val = 0.5 * (_agnostic(logits_z1) + _agnostic(logits_z2))
    specific_loss_val = 0.5 * (F.cross_entropy(logits_zs1, y_class1) +
                               F.cross_entropy(logits_zs2, y_class2))

    def _kl_std(mu, lv):
        return -0.5 * torch.mean(1.0 + lv - mu.pow(2) - lv.exp())

    split_loss_val = 0.5 * (_kl_std(mu_zs1, log_var_zs1) +
                             _kl_std(mu_zs2, log_var_zs2))

    total = (dml_loss_val
             + alpha * agnostic_loss_val
             + beta  * specific_loss_val
             + gamma * split_loss_val)

    return total, {
        'dml':      dml_loss_val.item(),
        'agnostic': agnostic_loss_val.item(),
        'specific': specific_loss_val.item(),
        'split':    split_loss_val.item(),
        'total':    total.item()
    }


def class_weights_from_dataset(ds, num_classes=2):
    loader = DataLoader(ds, batch_size=64)
    counts = np.zeros(num_classes, dtype=np.float64)
    for _, _, yb in loader:
        yb_np = yb.numpy().flatten()
        for c in range(num_classes):
            counts[c] += (yb_np == c).sum()
    total   = counts.sum() + 1e-6
    weights = total / (num_classes * np.maximum(counts, 1))
    print(f"[INFO] Class counts : {counts.astype(int)}")
    print(f"[INFO] Class weights: {np.round(weights, 4)}")
    return torch.tensor(weights, dtype=torch.float32)


def tversky_loss_from_logits(logits, targets, alpha=0.7, beta=0.3, eps=1e-6):
    probs       = torch.softmax(logits, dim=1)
    num_classes = logits.shape[1]
    loss        = 0.0
    for c in range(num_classes):
        p_c  = probs[:, c]
        y_c  = (targets == c).float()
        TP   = (p_c * y_c).sum(dim=(1, 2))
        FP   = (p_c * (1.0 - y_c)).sum(dim=(1, 2))
        FN   = ((1.0 - p_c) * y_c).sum(dim=(1, 2))
        loss += (1.0 - (TP + eps) / (TP + alpha * FP + beta * FN + eps)).mean()
    return loss / num_classes


# Evaluation metrics

def compute_classwise_accuracy(y_true_flat, y_pred_flat, num_classes, class_names):
    per_class_acc    = []
    per_class_counts = []
    y_true = np.asarray(y_true_flat)
    y_pred = np.asarray(y_pred_flat)
    for c in range(num_classes):
        mask   = (y_true == c)
        total  = mask.sum()
        if total == 0:
            per_class_acc.append(float('nan'))
            per_class_counts.append(0)
        else:
            correct = (y_pred[mask] == c).sum()
            per_class_acc.append(float(correct) / float(total))
            per_class_counts.append(int(total))
    valid_accs = [a for a in per_class_acc if not np.isnan(a)]
    mca        = float(np.mean(valid_accs)) if valid_accs else 0.0
    return {
        'per_class_acc':    per_class_acc,
        'mean_class_acc':   mca,
        'per_class_counts': per_class_counts,
    }


def compute_full_metrics(y_true_flat, y_pred_flat, num_classes=2):
    oa         = accuracy_score(y_true_flat, y_pred_flat)
    kappa      = cohen_kappa_score(y_true_flat, y_pred_flat)
    prec_macro = precision_score(y_true_flat, y_pred_flat, average='macro',    zero_division=0)
    rec_macro  = recall_score   (y_true_flat, y_pred_flat, average='macro',    zero_division=0)
    f1_macro   = f1_score       (y_true_flat, y_pred_flat, average='macro',    zero_division=0)
    f1_weight  = f1_score       (y_true_flat, y_pred_flat, average='weighted', zero_division=0)
    labels     = list(range(num_classes))
    prec_cls   = precision_score(y_true_flat, y_pred_flat, average=None,
                                 labels=labels, zero_division=0)
    rec_cls    = recall_score   (y_true_flat, y_pred_flat, average=None,
                                 labels=labels, zero_division=0)
    f1_cls     = f1_score       (y_true_flat, y_pred_flat, average=None,
                                 labels=labels, zero_division=0)
    cm         = confusion_matrix(y_true_flat, y_pred_flat, labels=labels)
    iou_list, dice_list = [], []
    for c in range(num_classes):
        tp   = cm[c, c]
        fp   = cm[:, c].sum() - tp
        fn   = cm[c, :].sum() - tp
        iou_list.append(float(tp / (tp + fp + fn + 1e-8)))
        dice_list.append(float(2 * tp / (2 * tp + fp + fn + 1e-8)))
    return dict(
        oa=oa, kappa=kappa,
        precision_macro=prec_macro, recall_macro=rec_macro,
        f1_macro=f1_macro, f1_weighted=f1_weight,
        precision_per_class=prec_cls.tolist(),
        recall_per_class=rec_cls.tolist(),
        f1_per_class=f1_cls.tolist(),
        iou_per_class=iou_list,
        dice_per_class=dice_list,
        miou=float(np.mean(iou_list)),
        dice=float(np.mean(dice_list)),
        confusion_matrix=cm
    )


def count_parameters(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# Visualization

TITLE_FONTSIZE = 18
LABEL_FONTSIZE = 14
LEGEND_FONTSIZE = 12
TICK_FONTSIZE = 12
_tsne_iter_kwarg = ({'max_iter': 1000} if tuple(int(x) for x in sklearn.__version__.split('.')[:2]) >= (1, 5) else {'n_iter': 1000})


def visualize_ddml_tsne(encoder, patches_T1, patches_T2, y_patch_labels,
                        out_dir, run_seed, max_samples=1500):
    if len(patches_T1) < 3:
        return
    device = next(encoder.parameters()).device
    encoder.eval()
    N       = len(patches_T1)
    idx_all = np.arange(N)
    if N > max_samples:
        rng     = np.random.default_rng(run_seed)
        idx_all = rng.choice(N, size=max_samples, replace=False)
    sub_T1 = patches_T1[idx_all]
    sub_T2 = patches_T2[idx_all]
    sub_y  = y_patch_labels[idx_all].astype(int)

    emb1_list, emb2_list, embs1_list = [], [], []
    bs = 256
    with torch.no_grad():
        for i in range(0, len(idx_all), bs):
            t1 = torch.from_numpy(sub_T1[i:i+bs]).permute(0,3,1,2).to(device)
            t2 = torch.from_numpy(sub_T2[i:i+bs]).permute(0,3,1,2).to(device)
            o1 = encoder(t1); o2 = encoder(t2)
            emb1_list.append(o1[0].cpu().numpy())
            emb2_list.append(o2[0].cpu().numpy())
            embs1_list.append(o1[3].cpu().numpy())

    emb1  = np.concatenate(emb1_list)
    emb2  = np.concatenate(emb2_list)
    embs1 = np.concatenate(embs1_list)
    diff  = emb2 - emb1

    print("Running t-SNE …")
    tsne_z = TSNE(n_components=2, perplexity=min(40, len(idx_all)-1),
                  random_state=run_seed, init='pca',
                  **_tsne_iter_kwarg).fit_transform(
                  np.concatenate([emb1, emb2], axis=0))
    tsne_z_T1  = tsne_z[:len(idx_all)]
    tsne_z_T2  = tsne_z[len(idx_all):]
    tsne_zs_T1 = TSNE(n_components=2, perplexity=min(40, len(idx_all)-1),
                      random_state=run_seed, init='pca',
                      **_tsne_iter_kwarg).fit_transform(embs1)
    tsne_diff  = TSNE(n_components=2, perplexity=min(40, len(idx_all)-1),
                      random_state=run_seed, init='pca',
                      **_tsne_iter_kwarg).fit_transform(diff)

    labels_str = np.where(sub_y == 1, 'Change-dominant', 'Low-change')
    fig, axes  = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle("t-SNE — DDML Embeddings",
                 fontsize=TITLE_FONTSIZE, fontweight='bold', y=1.02)

    def scatter_panel(ax, xy, title):
        for lbl, clr in [('Low-change', '#2196F3'), ('Change-dominant', '#F44336')]:
            mask = labels_str == lbl
            ax.scatter(xy[mask, 0], xy[mask, 1], c=clr, s=18,
                       alpha=0.65, label=lbl, linewidths=0)
        ax.set_title(title, fontsize=TITLE_FONTSIZE)
        ax.set_xlabel("t-SNE dim 1", fontsize=LABEL_FONTSIZE)
        ax.set_ylabel("t-SNE dim 2", fontsize=LABEL_FONTSIZE)
        ax.tick_params(labelsize=TICK_FONTSIZE)
        ax.legend(fontsize=LEGEND_FONTSIZE, markerscale=2)
        ax.grid(True, alpha=0.2)

    scatter_panel(axes[0, 0], tsne_z_T1,  "Z (Agnostic) – T1")
    scatter_panel(axes[0, 1], tsne_zs_T1, "Zs (Specific) – T1")
    scatter_panel(axes[1, 1], tsne_diff,  "Difference Z₂−Z₁")
    ax3 = axes[1, 0]
    for lbl, clr in [('Low-change', '#2196F3'), ('Change-dominant', '#F44336')]:
        m = labels_str == lbl
        ax3.scatter(tsne_z_T1[m,0], tsne_z_T1[m,1], c=clr, s=22,
                    alpha=0.55, marker='o', label=f'T1 {lbl}', linewidths=0)
        ax3.scatter(tsne_z_T2[m,0], tsne_z_T2[m,1], c=clr, s=22,
                    alpha=0.55, marker='^', label=f'T2 {lbl}', linewidths=0)
    ax3.set_title("Z: T1 (○) vs T2 (△)", fontsize=TITLE_FONTSIZE)
    ax3.set_xlabel("t-SNE dim 1", fontsize=LABEL_FONTSIZE)
    ax3.set_ylabel("t-SNE dim 2", fontsize=LABEL_FONTSIZE)
    ax3.tick_params(labelsize=TICK_FONTSIZE)
    ax3.legend(fontsize=LEGEND_FONTSIZE - 2, markerscale=2, ncol=2)
    ax3.grid(True, alpha=0.2)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "ddml_tsne.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: ddml_tsne.png  (samples: {len(idx_all)})")


def save_prediction_and_error_maps(pred_map, gt_map, out_dir,
                                   prefix="", num_classes=2):
    H_, W_ = gt_map.shape
    if num_classes == 2:
        err_map   = np.zeros((H_, W_), dtype=np.uint8)
        err_map[(pred_map == 0) & (gt_map == 0)] = 0
        err_map[(pred_map == 1) & (gt_map == 1)] = 1
        err_map[(pred_map == 1) & (gt_map == 0)] = 2
        err_map[(pred_map == 0) & (gt_map == 1)] = 3
        lut     = np.array([[0,0,0],[255,255,255],[220,50,50],[50,50,220]], dtype=np.uint8)
        err_rgb = lut[err_map]
        plt.imsave(os.path.join(out_dir, f"{prefix}prediction.png"),
                   pred_map, cmap='gray', vmin=0, vmax=1)
        plt.imsave(os.path.join(out_dir, f"{prefix}prediction_error.png"), err_rgb)
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        axes[0].imshow(gt_map,   cmap='gray', vmin=0, vmax=1)
        axes[0].set_title("Ground Truth", fontsize=TITLE_FONTSIZE); axes[0].axis('off')
        axes[1].imshow(pred_map, cmap='gray', vmin=0, vmax=1)
        axes[1].set_title("Prediction",   fontsize=TITLE_FONTSIZE); axes[1].axis('off')
        axes[2].imshow(err_rgb)
        axes[2].legend(handles=[
            Patch(facecolor='black',   label='TN'),
            Patch(facecolor='white',   label='TP', edgecolor='gray'),
            Patch(facecolor='#DC3232', label='FP'),
            Patch(facecolor='#3232DC', label='FN'),
        ], loc='lower right', fontsize=max(8, LEGEND_FONTSIZE - 4), framealpha=0.85)
        axes[2].set_title("Error Map", fontsize=TITLE_FONTSIZE); axes[2].axis('off')
    else:
        plt.imsave(os.path.join(out_dir, f"{prefix}prediction.png"),
                   pred_map, cmap='tab10', vmin=0, vmax=num_classes - 1)
        correct = (pred_map == gt_map).astype(np.uint8)
        plt.imsave(os.path.join(out_dir, f"{prefix}prediction_error.png"),
                   correct, cmap='RdYlGn', vmin=0, vmax=1)
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        axes[0].imshow(gt_map,   cmap='tab10', vmin=0, vmax=num_classes - 1)
        axes[0].set_title("Ground Truth", fontsize=TITLE_FONTSIZE); axes[0].axis('off')
        axes[1].imshow(pred_map, cmap='tab10', vmin=0, vmax=num_classes - 1)
        axes[1].set_title("Prediction",   fontsize=TITLE_FONTSIZE); axes[1].axis('off')
        axes[2].imshow(correct,  cmap='RdYlGn', vmin=0, vmax=1)
        axes[2].set_title("Correct(green)/Wrong(red)", fontsize=TITLE_FONTSIZE)
        axes[2].axis('off')
    fig.suptitle("Change Detection Results", fontsize=TITLE_FONTSIZE, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{prefix}prediction_overview.png"),
                dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("Saved: prediction_overview.png")


def plot_confusion_matrix(cm, class_names, out_dir, prefix=""):
    n   = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, n * 1.5), max(5, n * 1.2)))
    im  = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(n), yticks=np.arange(n),
           xticklabels=class_names, yticklabels=class_names)
    ax.set_title('Confusion Matrix', fontsize=TITLE_FONTSIZE, fontweight='bold')
    ax.set_xlabel('Predicted', fontsize=LABEL_FONTSIZE)
    ax.set_ylabel('True',      fontsize=LABEL_FONTSIZE)
    fs     = max(8, LABEL_FONTSIZE - 4 * max(0, n - 4))
    thresh = cm.max() / 2.0
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', fontsize=fs,
                    color='white' if cm[i, j] > thresh else 'black')
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{prefix}confusion_matrix.png"),
                dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("Saved: confusion_matrix.png")


def plot_multirun_boxplots(all_results, out_dir, num_runs):
    """Box-plot of key metrics across runs with individual run points."""
    scalar_keys = [
        'full_accuracy', 'mean_class_acc', 'kappa',
        'f1_macro', 'miou', 'dice', 'precision', 'recall'
    ]
    labels_nice = [
        'OA', 'MCA', 'Kappa', 'F1-mac', 'mIoU', 'Dice', 'Prec', 'Rec'
    ]
    data = [[r[k] for r in all_results] for k in scalar_keys]

    fig, ax = plt.subplots(figsize=(max(12, len(scalar_keys) * 2), 6))
    bp = ax.boxplot(data, patch_artist=True, notch=False,
                    medianprops=dict(color='black', linewidth=2))
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(scalar_keys)))
    for patch, clr in zip(bp['boxes'], colors):
        patch.set_facecolor(clr); patch.set_alpha(0.7)
    # Overlay individual run points
    for i, vals in enumerate(data, start=1):
        jitter = np.random.default_rng(42).uniform(-0.15, 0.15, len(vals))
        ax.scatter([i + j for j in jitter], vals,
                   color='black', s=30, zorder=5, alpha=0.7)
    ax.set_xticks(range(1, len(scalar_keys) + 1))
    ax.set_xticklabels(labels_nice, fontsize=LABEL_FONTSIZE - 2)
    ax.set_ylabel("Metric Value", fontsize=LABEL_FONTSIZE)
    ax.set_title(f"Performance Distribution over {num_runs} Runs",
                 fontsize=TITLE_FONTSIZE, fontweight='bold')
    ax.tick_params(labelsize=TICK_FONTSIZE)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "multirun_boxplots.png"),
                dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: multirun_boxplots.png")


def plot_multirun_perclass_accuracy(all_results, class_names, out_dir):
    """Mean ± std bar chart of per-class accuracy across runs."""
    num_classes = len(class_names)
    means, stds_arr = [], []
    for c in range(num_classes):
        vals = [r['per_class_acc'][c]
                for r in all_results if not np.isnan(r['per_class_acc'][c])]
        means.append(np.mean(vals) if vals else 0.0)
        stds_arr.append(np.std(vals, ddof=0) if vals else 0.0)

    x   = np.arange(num_classes)
    fig, ax = plt.subplots(figsize=(max(10, num_classes * 1.8), 6))
    bars = ax.bar(x, [m * 100 for m in means],
                  yerr=[s * 100 for s in stds_arr],
                  capsize=6, color='steelblue', alpha=0.8, zorder=3,
                  error_kw=dict(elinewidth=2, capthick=2, ecolor='black'))
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=30, ha='right',
                       fontsize=max(9, TICK_FONTSIZE - 4))
    ax.set_ylabel("Class Accuracy (%)", fontsize=LABEL_FONTSIZE)
    ax.set_ylim(0, 115)
    ax.tick_params(axis='y', labelsize=TICK_FONTSIZE)
    ax.grid(True, alpha=0.3, zorder=0)
    for bar, m, s in zip(bars, means, stds_arr):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + s * 100 + 2,
                f"{m*100:.1f}±{s*100:.1f}%",
                ha='center', va='bottom', fontsize=max(8, LABEL_FONTSIZE - 6), color='navy')
    ax.set_title("Per-Class Accuracy (Mean ± Std across runs)",
                 fontsize=TITLE_FONTSIZE, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "multirun_perclass_accuracy.png"),
                dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("Saved: multirun_perclass_accuracy.png")


# Training and evaluation

def dump(path, obj):
    def convert(x):
        if isinstance(x, np.ndarray): return convert(x.tolist())
        if isinstance(x, np.generic): return convert(x.item())
        if isinstance(x, float) and not np.isfinite(x): return None
        if isinstance(x, dict): return {str(k): convert(v) for k, v in x.items()}
        if isinstance(x, (tuple, list)): return [convert(v) for v in x]
        return x
    Path(path).write_text(json.dumps(convert(obj), indent=2, allow_nan=False) + '\n')


def loader(dataset, batch, seed, shuffle=False):
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), num_workers=0)


def train_cadml(a, b, y, cfg, seed, device):
    model = DDMLSiameseEncoder(in_ch=a.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['cadml_lr'], weight_decay=1e-5)
    batches = loader(PairDataset(a, b, patch_labels(y, cfg['change_threshold'])),
                     cfg['cadml_batch'], seed, True)
    history = []
    for _ in tqdm(range(cfg['cadml_epochs']), desc='CADML'):
        model.train()
        total, n = 0., 0
        for t1, t2, yp in batches:
            t1, t2, yp = t1.to(device), t2.to(device), yp.to(device)
            o1, o2 = model(t1), model(t2)
            loss, _ = ddml_loss(o1[0], o2[0], yp, *o1[1:], *o2[1:], yp.long(), yp.long())
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(yp); n += len(yp)
        history.append(total / n)
    return model.eval(), history


@torch.no_grad()
def mine(model, a, b, ids, fraction, device):
    distances = []
    for start in range(0, len(ids), 256):
        idx = ids[start:start+256]
        t1, t2 = [torch.from_numpy(x[idx]).permute(0,3,1,2).to(device) for x in (a,b)]
        distances.extend(torch.norm(model(t1)[0] - model(t2)[0], dim=1).cpu().numpy())
    d = np.asarray(distances)
    lo, hi = np.quantile(d, [fraction, 1-fraction])
    return np.unique(ids[(d <= lo) | (d >= hi)])


def objective(logits, y, ce, cfg):
    return (cfg['ce_weight'] * ce(logits, y)
            + cfg['tv_weight'] * tversky_loss_from_logits(logits, y, cfg['tv_alpha'], cfg['tv_beta']))


@torch.no_grad()
def evaluate(trunk, ssfe, head, batches, ce, cfg, device):
    ssfe.eval(); head.eval()
    ys, ps, total, n = [], [], 0., 0
    for t1, t2, y in batches:
        t1, t2, y = t1.to(device), t2.to(device), y.to(device)
        fused = fused_embeddings_hybrid(trunk, ssfe, t1, t2)
        logits = head(fused)
        total += objective(logits, y, ce, cfg).item() * len(y); n += len(y)
        ys.append(y.cpu().numpy().ravel()); ps.append(logits.argmax(1).cpu().numpy().ravel())
    k = head.final.out_channels
    return total/n, compute_full_metrics(np.concatenate(ys), np.concatenate(ps), k)


@torch.no_grad()
def predict_scene(trunk, ssfe, head, a, b, coords, shape, device, batch=16):
    trunk.eval(); ssfe.eval(); head.eval()
    pred = np.zeros(shape, np.int64)
    for start in range(0, len(coords), batch):
        t1, t2 = [torch.from_numpy(x[start:start+batch]).permute(0,3,1,2).to(device) for x in (a,b)]
        p = head(fused_embeddings_hybrid(trunk, ssfe, t1, t2)).argmax(1).cpu().numpy()
        for j, (r,c,re,ce) in enumerate(coords[start:start+batch]):
            pred[r:re,c:ce] = p[j,:re-r,:ce-c]
    return pred


def run_one(scene, cfg, seed, out, device):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    out.mkdir(parents=True, exist_ok=False)
    x1, x2, y, mapping = scene
    coords = coordinates(y.shape)
    all_ids = np.arange(len(coords))
    legacy = cfg['protocol'] == 'legacy_scene'
    if legacy:
        train_ids = all_ids
        train_mask = None
    else:
        complete = np.array([i for i,(r,c,re,ce) in enumerate(coords) if re-r==32 and ce-c==32])
        train_ids, val_ids, test_ids = [complete[i] for i in split_indices(len(complete), cfg['fractions'], seed)]
        train_mask = mask_for(y.shape, coords, train_ids)
    a,b,labels = extract_patches(normalize_bands(x1, train_mask), normalize_bands(x2, train_mask), y, coords)
    k = int(y.max())+1
    names = ['Unchanged (0)'] + [f'Class {i}' for i in range(1,k)]
    dump(out/'label_mapping.json', mapping)
    start = time.perf_counter()
    cadml, cadml_hist = train_cadml(a[train_ids], b[train_ids], labels[train_ids], cfg, seed, device)
    if cfg['tsne']:
        visualize_ddml_tsne(cadml, a[train_ids], b[train_ids], patch_labels(labels[train_ids], cfg['change_threshold']), out, seed)
    selected = mine(cadml, a,b,train_ids,cfg['mining_fraction'],device)
    aa,bb,yy,parent = expand_training(a,b,labels,selected,cfg['change_threshold'],cfg['positive_repeats'],cfg['negative_repeats'])
    aug = cfg['online_augmentation']
    if legacy:
        split = split_indices(len(yy),cfg['fractions'],seed)
        full = PairDataset(aa,bb,yy,augment=aug)
        train_ds,val_ds,test_ds = [Subset(full, p.tolist()) for p in split]
        parent_sets = [np.unique(parent[p]) for p in split]
        dump(out/'split.json', {'unit':'augmented sample', 'cadml_patch_ids':train_ids,
             'mined_patch_ids':selected,'sample_indices':split,'parent_patch_ids':parent_sets,
             'patch_coordinates':coords,'seed':seed})
    else:
        train_ds = PairDataset(aa,bb,yy,augment=aug)
        val_ds,test_ds = [PairDataset(a[p],b[p],labels[p]) for p in (val_ids,test_ids)]
        dump(out/'split.json',{'unit':'original complete patch','train_patch_ids':train_ids,
             'val_patch_ids':val_ids,'test_patch_ids':test_ids,'mined_patch_ids':selected,
             'patch_coordinates':coords,'seed':seed})
    trunk = deepcopy(cadml.trunk).to(device).eval().requires_grad_(False)
    frozen = {key: value.detach().cpu().clone() for key,value in trunk.state_dict().items()}
    ssfe = TrainableSSIMModule(a.shape[-1]).to(device)
    head = UKAN(224,k).to(device)
    train_batches,val_batches,test_batches = [loader(ds,cfg['seg_batch'],seed,i==0) for i,ds in enumerate((train_ds,val_ds,test_ds))]
    weights = class_weights_from_dataset(train_ds,k).to(device)
    ce = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(list(ssfe.parameters())+list(head.parameters()),lr=cfg['seg_lr'],weight_decay=1e-4)
    hist = {'train_loss':[], 'val_loss':[], 'train_acc':[], 'val_acc':[]}
    if legacy: hist.update(test_loss=[],test_acc=[])
    for _ in tqdm(range(cfg['seg_epochs']),desc='Segmentation'):
        ssfe.train(); head.train(); optimizer.zero_grad()
        total, n, correct, pixels = 0.,0,0,0
        steps = cfg['accumulation']
        for i,(t1,t2,gt) in enumerate(train_batches):
            t1,t2,gt = t1.to(device),t2.to(device),gt.to(device)
            fused = fused_embeddings_hybrid(trunk,ssfe,t1,t2)
            logits = head(fused)
            loss = objective(logits,gt,ce,cfg)
            # In the legacy code, a trailing incomplete group was dropped.
            group = steps if legacy else min(steps,len(train_batches)-(i//steps)*steps)
            (loss/group).backward()
            if (i+1)%steps == 0 or (not legacy and i+1==len(train_batches)):
                optimizer.step(); optimizer.zero_grad()
            total += loss.item()*len(gt); n += len(gt)
            correct += (logits.argmax(1)==gt).sum().item(); pixels += gt.numel()
        hist['train_loss'].append(total/n); hist['train_acc'].append(correct/pixels)
        vl,vm = evaluate(trunk,ssfe,head,val_batches,ce,cfg,device)
        hist['val_loss'].append(vl); hist['val_acc'].append(vm['oa'])
        if legacy:
            tl,tm = evaluate(trunk,ssfe,head,test_batches,ce,cfg,device)
            hist['test_loss'].append(tl); hist['test_acc'].append(tm['oa'])
    train_seconds = time.perf_counter()-start
    assert all(torch.equal(value.cpu(),frozen[key]) for key,value in trunk.state_dict().items()), 'Frozen trunk changed'
    _,vm = evaluate(trunk,ssfe,head,val_batches,ce,cfg,device)
    _,tm = evaluate(trunk,ssfe,head,test_batches,ce,cfg,device)
    start = time.perf_counter()
    pred = predict_scene(trunk,ssfe,head,a,b,coords,y.shape,device)
    if device.type=='cuda': torch.cuda.synchronize()
    inference_seconds = time.perf_counter()-start
    full = compute_full_metrics(y.ravel(),pred.ravel(),k)
    mask = np.ones(y.shape,bool) if legacy else mask_for(y.shape,coords,test_ids)
    chosen = compute_full_metrics(y[mask],pred[mask],k)
    classacc = compute_classwise_accuracy(y[mask],pred[mask],k,names)
    cm = chosen['confusion_matrix']
    # Rows: true class; columns: predicted class.
    result = dict(seed=seed,oa=chosen['oa'],full_accuracy=full['oa'],kappa=chosen['kappa'],
                  precision=chosen['precision_macro'],recall=chosen['recall_macro'],f1_macro=chosen['f1_macro'],
                  f1_weighted=chosen['f1_weighted'],miou=chosen['miou'],dice=chosen['dice'],
                  val_accuracy=vm['oa'],test_accuracy=tm['oa'],mean_class_acc=classacc['mean_class_acc'],
                  per_class_acc=classacc['per_class_acc'],tp=int(cm[1:,1:].sum()),tn=int(cm[0,0]),
                  fp=int(cm[0,1:].sum()),fn=int(cm[1:,0].sum()),train_time_s=train_seconds,test_time_s=inference_seconds)
    dump(out/'metrics.json',{'protocol':cfg['protocol'],'primary_region':'full scene' if legacy else 'held-out patches',
        'primary':chosen,'full_scene':full,'validation_subset':vm,'test_subset':tm,'summary':result,
        'class_weights':weights.cpu().tolist(),'parameters':{'frozen_trunk':count_parameters(trunk)[0],
        'ssfe':count_parameters(ssfe)[0],'cok_segnet':count_parameters(head)[0],
        'stage2_trainable':count_parameters(ssfe)[1]+count_parameters(head)[1]}})
    dump(out/'history.json',{'cadml_loss':cadml_hist,**hist})
    np.save(out/'prediction.npy',pred); np.save(out/'evaluation_mask.npy',mask)
    torch.save({'cadml':cadml.state_dict(),'trunk':trunk.state_dict(),'ssfe':ssfe.state_dict(),
                'cok_segnet':head.state_dict(),'bands':a.shape[-1],'classes':k,'seed':seed,'config':cfg},out/'final.pt')
    save_prediction_and_error_maps(pred,y,out,num_classes=k)
    plot_confusion_matrix(cm,names,out)
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for ax,metric in zip(axes,['loss','acc']):
        for key in hist:
            if key.endswith('_'+metric): ax.plot(hist[key],label=key.split('_')[0])
        ax.set(xlabel='Epoch',ylabel=metric); ax.legend()
    fig.tight_layout(); fig.savefig(out/'segmentation_curves.png',dpi=150); plt.close(fig)
    return result,names


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=('binary', 'multiclass'))
    p.add_argument('--protocol', choices=('heldout_patch', 'legacy_scene'))
    p.add_argument('--expected-classes', type=int)
    for key in ('data-dir','output-dir','device'):
        p.add_argument('--'+key)
    for key in ('runs','cadml-epochs','seg-epochs'):
        p.add_argument('--'+key,type=int)
    p.add_argument('--no-tsne',action='store_true')
    p.add_argument('--threads',type=int,default=None)
    args = p.parse_args(argv)
    cfg = deepcopy(CONFIG)
    if args.task is not None:
        cfg['task'] = args.task
        if args.task == 'binary':
            cfg['expected_classes'] = 2
    if args.protocol is not None:
        cfg['protocol'] = args.protocol
    if args.expected_classes is not None:
        cfg['expected_classes'] = args.expected_classes
    for key in ('data_dir','output_dir','runs','cadml_epochs','seg_epochs'):
        if getattr(args,key) is not None: cfg[key] = getattr(args,key)
    if args.no_tsne: cfg['tsne']=False
    if args.threads: torch.set_num_threads(args.threads)
    if not np.isclose(cfg['tv_alpha'] + cfg['tv_beta'], 1) or min(cfg['tv_alpha'], cfg['tv_beta']) < 0: p.error('Tversky coefficients must be nonnegative and sum to one')
    if cfg['protocol'] not in ('legacy_scene','heldout_patch'): p.error('Unknown protocol')
    if len(cfg['fractions'])!=3 or any(x<=0 for x in cfg['fractions']) or not np.isclose(sum(cfg['fractions']),1): p.error('Invalid split fractions')
    if any(cfg[k]<1 for k in ('runs','cadml_epochs','seg_epochs','cadml_batch','seg_batch','accumulation','positive_repeats','negative_repeats')): p.error('Training counts must be positive')
    if not 0 < cfg['mining_fraction'] <= .5: p.error('mining_fraction must be in (0,.5]')
    device=torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    scene=load_scene(cfg)
    root=Path(cfg['output_dir']); root.mkdir(parents=True,exist_ok=False)
    dump(root/'config.json',cfg)
    dump(root/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'device':str(device),'cuda':torch.version.cuda})
    results=[]
    for i in range(cfg['runs']):
        row,names=run_one(scene,cfg,cfg['base_seed']+i*cfg['seed_step'],root/f'run_{i+1:02d}',device)
        results.append(row)
        keys=[k for k in row if k!='per_class_acc']
        with (root/'per_run_results.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys+[f'acc_class_{j}' for j in range(len(names))]); writer.writeheader()
            for r in results: writer.writerow({**{k:r[k] for k in keys},**{f'acc_class_{j}':v for j,v in enumerate(r['per_class_acc'])}})
        print(f"Run {i+1}: OA={row['oa']:.4f}, macro-F1={row['f1_macro']:.4f}, mIoU={row['miou']:.4f}")
    summary={k:{'mean':float(np.mean([r[k] for r in results])), 'std':float(np.std([r[k] for r in results]))} for k in keys if k!='seed'}
    dump(root/'summary.json',summary)
    (root/'multirun_summary.txt').write_text('\n'.join(f"{k}: {v['mean']:.6f} +/- {v['std']:.6f}" for k,v in summary.items())+'\n')
    plot_multirun_boxplots([{**r,'full_accuracy':r['oa']} for r in results],root,len(results))
    plot_multirun_perclass_accuracy(results,names,root)


if __name__=='__main__':
    main()
