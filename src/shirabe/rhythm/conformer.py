"""Multi-resolution Conformer with a full-resolution onset path."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .rhythm import Block, peaks
from .targets import HEADS


def feedforward(d):
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2*d), nn.SiLU(),
                         nn.Dropout(.1), nn.Linear(2*d, d), nn.Dropout(.1))


class Conformer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.first = feedforward(d)
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True, dropout=.1)
        self.conv_norm = nn.LayerNorm(d)
        self.conv = nn.Sequential(
            nn.Conv1d(d, 2*d, 1), nn.GLU(dim=1),
            nn.Conv1d(d, d, 15, padding=7, groups=d),
            nn.BatchNorm1d(d), nn.SiLU(), nn.Conv1d(d, d, 1), nn.Dropout(.1))
        self.second = feedforward(d)
        self.final = nn.LayerNorm(d)

    def forward(self, x):
        x = x + .5*self.first(x)
        h = self.norm(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.conv(self.conv_norm(x).transpose(1, 2)).transpose(1, 2)
        return self.final(x + .5*self.second(x))


class RhythmV2(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(265, d, 5, padding=2),
                                  Block(d, 1), Block(d, 2), Block(d, 4))
        self.context = nn.Sequential(Conformer(d), Conformer(d))
        self.condition = nn.Linear(1, d)
        self.rate = nn.Linear(d, 1)
        self.output = nn.Sequential(nn.Conv1d(2*d, d, 1), Block(d, 1),
                                    nn.BatchNorm1d(d), nn.SiLU(), nn.Conv1d(d, len(HEADS), 1))

    def forward(self, x, constant):
        return self._conditioned(x, constant)

    def _conditioned(self, x, constant, delta=None):
        mel = (x[:, :, :128].float().clamp(-60, 40) + 10) / 20
        flux = torch.diff(mel, dim=1, prepend=mel[:, :1]).relu()
        local = self.stem(torch.cat([mel, flux, x[:, :, 128:]], -1).transpose(1, 2))
        context = F.avg_pool1d(local, 4, 4).transpose(1, 2)
        cond = self.condition((constant[:, None]-9)/2)
        if delta is not None:
            cond = cond + delta[:, :-len(HEADS)]
        context = self.context(context + cond[:, None])
        # Expected unique onsets per second in each two-second interval.
        pooled = context.reshape(len(x), -1, 50, context.size(-1)).mean(2)
        density = 4 * F.softplus(self.rate(pooled).squeeze(-1).float())
        fused = torch.cat([local, context.transpose(1, 2).repeat_interleave(4, 2)], 1)
        logits = self.output(fused).transpose(1, 2)
        if delta is not None:
            logits = logits + delta[:, None, -len(HEADS):]
        return logits, density


class RhythmV3(RhythmV2):
    """Retain V2's audio path, add nonlinear conditioning and head biases."""
    def __init__(self, d=128):
        super().__init__(d)
        self.adapter = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, d+len(HEADS)))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def forward(self, x, constant):
        c = (constant - 9) / 2
        delta = self.adapter(c[:, None])
        # Condition both the context branch and final event selection.
        return self._conditioned(x, constant, delta)


def decode_onsets(scores, density, scale=1.0):
    """Limit peaks in each 2 s bin. Return a score vector for threshold sweeps."""
    limited = np.zeros_like(scores)
    candidates = peaks(scores, .001)
    for j, rate in enumerate(density):
        start = 200*j
        group = candidates[(candidates >= start) & (candidates < start+200)]
        budget = round(float(rate)*scale*min(200, len(scores)-start)/100)
        keep = group[np.argsort(-scores[group], kind="stable")[:max(0, budget)]]
        limited[keep] = scores[keep]
    return limited


@torch.inference_mode()
def infer(model, features, constant):
    """8 s windows, averaging overlapping predictions at a 4 s stride."""
    device = next(model.parameters()).device
    length = len(features)
    count = max(1, (length-800+399)//400+1)
    total = (count-1)*400+800
    x = np.pad(features, ((0, total-length), (0, 0)), mode="edge")
    scores = np.zeros((total, len(HEADS)), np.float32)
    density = np.zeros(total//200, np.float32)
    weight = np.zeros(total//200, np.float32)
    model.eval()
    for j in range(0, count, 8):
        idx = range(j, min(count, j+8))
        batch = np.stack([x[i*400:i*400+800] for i in idx])
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, rates = model(torch.tensor(batch, device=device),
                                  torch.full((len(batch),), float(constant), device=device))
        for i, prob, rate in zip(idx, logits.float().sigmoid().cpu().numpy(), rates.cpu().numpy()):
            scores[i*400:i*400+800] += prob
            density[i*2:i*2+4] += rate
            weight[i*2:i*2+4] += 1
    return (scores / weight.repeat(200)[:, None])[:length], (density/weight)[:(length+199)//200]
