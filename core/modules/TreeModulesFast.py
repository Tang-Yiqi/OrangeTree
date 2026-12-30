from functools import lru_cache
from math import ceil

import torch
from torch import nn

from core.tree.PascalWeighterFast import CPascalWeighter
from core.tree.SegmentTreeEncoderFast import CMultiBranchSegmentTreeLinearUp


@lru_cache(maxsize=16)
def RangeLookup(length, device):
    ranges = [(i, i + length - depth - 1) for depth in range(length) for i in range(1, depth + 2)]
    return torch.tensor(ranges, device=device).T.contiguous()


@lru_cache(maxsize=16)
def SampleLookup(batch, count, device):
    return torch.arange(batch, device=device).repeat_interleave(count)


class CTSFModules(nn.Module):
    def __init__(self, configs):
        super().__init__()
        settings = configs['model']
        self.BranchNum = settings['BranchNum']
        self.KRate = settings['KRate']
        self.FixedK = settings['FixedK'] if settings['TopKMode'] == 'fixed' else None
        hidden = settings['HiddenSize']
        width = settings['WeighterHiddenSize']

        self.PatchEmbedding = nn.Linear(configs['dataset']['ChannelNum'], hidden)
        self.UpFunction = nn.Linear(hidden * self.BranchNum, hidden)
        self.ChannelIndependentLinearEmbedding = nn.Linear(settings['SamplingNum'], hidden)
        self.HiddenCompressLinear = nn.Linear(hidden, width)
        self.PascalHiddenProjector = nn.Linear(width, 1)
        self.PascalDownLinear = nn.Linear(2 * width, width)
        self.RangeOutputWeighter = nn.Linear(hidden, hidden)
        self.scorer = CPascalWeighter(hidden, width)

    def PascalWeight(self, features, length):
        scores = self.scorer.GetWeights(features, self.HiddenCompressLinear, self.PascalDownLinear,
                                        self.PascalHiddenProjector, length)
        return scores.abs().mean(dim=1)

    def SelectRanges(self, scores):
        count = self.FixedK if self.FixedK is not None else ceil(self.KRate * scores.shape[1])
        votes, indices = torch.topk(scores, count, dim=1)
        mask = torch.zeros_like(scores).scatter_(1, indices, 1.)
        masked = scores * mask
        SoftMask = mask + (masked - masked.detach())
        denominator = (masked.unsqueeze(-1) * SoftMask.unsqueeze(-1)).sum(dim=1)
        votes = masked.gather(1, indices)
        indices, positions = indices.sort(dim=1)
        votes = votes.gather(1, positions)
        return indices, votes, denominator

    def FuseRanges(self, features, votes, denominator):
        features = self.RangeOutputWeighter(features)
        weighted = features * votes.reshape(-1, 1)
        parts = weighted.reshape(*votes.shape, -1).unbind(dim=1)
        fused = sum(parts[1:], parts[0])
        return fused / (denominator + 1e-8)

    def forward(self, inputs, sampled):
        channels = sampled.permute(0, 2, 1)
        tree = CMultiBranchSegmentTreeLinearUp(self.BranchNum, self.UpFunction)
        tree.build(self.PatchEmbedding(inputs))
        shared = self.ChannelIndependentLinearEmbedding(channels)

        length = inputs.shape[1]
        scores = self.PascalWeight(shared, length)
        indices, votes, denominator = self.SelectRanges(scores)
        starts, ends = RangeLookup(length, inputs.device)
        flat = indices.flatten()
        samples = SampleLookup(*indices.shape, inputs.device)
        features = tree.GetRangeFeatures(starts.index_select(0, flat), ends.index_select(0, flat), samples)
        return self.FuseRanges(features, votes, denominator), shared
