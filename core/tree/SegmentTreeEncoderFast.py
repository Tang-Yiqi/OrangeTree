import torch
import torch.nn.functional as F


class CMultiBranchSegmentTreeLinearUp:
    def __init__(self, BranchNum, UpLinear):
        self.BranchNum = BranchNum
        self.UpLinear = UpLinear

    def build(self, LeafFeatures):
        self.length = LeafFeatures.shape[1]
        self.LeafNum = 1
        while self.LeafNum < self.length:
            self.LeafNum *= self.BranchNum

        PaddingLength = self.LeafNum - self.length
        if PaddingLength > 0:
            Padding = LeafFeatures.new_zeros(
                LeafFeatures.shape[0], PaddingLength, LeafFeatures.shape[2]
            )
            CurrentLayer = torch.cat((LeafFeatures, Padding), dim=1)
        else:
            CurrentLayer = LeafFeatures

        self.TensorLayers = [CurrentLayer]
        while CurrentLayer.shape[1] > 1:
            BatchSize, NodeNum, HiddenSize = CurrentLayer.shape
            CurrentLayer = self.UpLinear(
                CurrentLayer.reshape(
                    BatchSize,
                    NodeNum // self.BranchNum,
                    self.BranchNum * HiddenSize,
                )
            )
            self.TensorLayers.append(CurrentLayer)

        return self.length

    def GetRangeFeatures(self, RangeBegins, RangeEnds, SampleIndices):
        if RangeBegins.is_cuda:
            return self._GetRangeFeaturesDenseCompiled(RangeBegins, RangeEnds, SampleIndices)
        return self._GetRangeFeaturesDense(RangeBegins, RangeEnds, SampleIndices)

    def _SuffixMask(self, BranchPositions, LeftPositions):
        mask = BranchPositions.gt(LeftPositions.unsqueeze(-1))
        return mask & BranchPositions.eq(self.BranchNum - 1)

    def _PrefixMask(self, BranchPositions, RightPositions):
        mask = BranchPositions.lt(RightPositions.unsqueeze(-1))
        return mask & BranchPositions.eq(0)

    @torch.compile(fullgraph=True, mode='default')
    def _GetRangeFeaturesDenseCompiled(
        self, RangeBegins, RangeEnds, SampleIndices
    ):
        return self._GetRangeFeaturesDense(
            RangeBegins, RangeEnds, SampleIndices
        )

    def _GetRangeFeaturesDense(self, RangeBegins, RangeEnds, SampleIndices):
        LeftIndices = RangeBegins - 1
        RightIndices = RangeEnds - 1
        QueryNum = LeftIndices.numel()
        HiddenSize = self.TensorLayers[0].shape[-1]
        TreeDepth = len(self.TensorLayers) - 1
        FeatureDType = self.TensorLayers[0].dtype

        LeftSuffix = self.TensorLayers[0][SampleIndices, LeftIndices, :]
        RightPrefix = self.TensorLayers[0][SampleIndices, RightIndices, :]
        LeftSuffixLayers = [LeftSuffix]
        RightPrefixLayers = [RightPrefix]

        BranchPositions = torch.arange(self.BranchNum, device=LeftIndices.device)

        ChildSpan = 1
        for LayerIndex in range(1, TreeDepth + 1):
            Span = ChildSpan * self.BranchNum

            LeftParents = torch.div(LeftIndices, Span, rounding_mode='floor')
            LeftPositions = torch.div(
                LeftIndices, ChildSpan, rounding_mode='floor'
            ).remainder(self.BranchNum)
            LeftSlots = F.one_hot(
                LeftPositions, num_classes=self.BranchNum
            ).to(FeatureDType).unsqueeze(-1)
            LeftChildren = self.TensorLayers[LayerIndex - 1][
                SampleIndices.unsqueeze(-1),
                LeftParents.unsqueeze(-1) * self.BranchNum + BranchPositions.unsqueeze(0),
                :,
            ]
            LeftInputs = LeftSlots * LeftSuffix.unsqueeze(1)
            LeftInputs = LeftInputs + torch.where(
                self._SuffixMask(BranchPositions, LeftPositions).unsqueeze(-1),
                LeftChildren, torch.zeros_like(LeftChildren),
            )
            LeftSuffix = self.UpLinear(
                LeftInputs.reshape(QueryNum, self.BranchNum * HiddenSize)
            )
            FullLeftParents = self.TensorLayers[LayerIndex][
                SampleIndices, LeftParents, :
            ]
            LeftSuffix = torch.where(
                LeftIndices.remainder(Span).eq(0).unsqueeze(-1),
                FullLeftParents,
                LeftSuffix,
            )
            LeftSuffixLayers.append(LeftSuffix)

            RightParents = torch.div(RightIndices, Span, rounding_mode='floor')
            RightPositions = torch.div(
                RightIndices, ChildSpan, rounding_mode='floor'
            ).remainder(self.BranchNum)
            RightSlots = F.one_hot(
                RightPositions, num_classes=self.BranchNum
            ).to(FeatureDType).unsqueeze(-1)
            RightChildren = self.TensorLayers[LayerIndex - 1][
                SampleIndices.unsqueeze(-1),
                RightParents.unsqueeze(-1) * self.BranchNum + BranchPositions.unsqueeze(0),
                :,
            ]
            RightInputs = RightSlots * RightPrefix.unsqueeze(1)
            RightInputs = RightInputs + torch.where(
                self._PrefixMask(BranchPositions, RightPositions).unsqueeze(-1),
                RightChildren, torch.zeros_like(RightChildren),
            )
            RightPrefix = self.UpLinear(
                RightInputs.reshape(QueryNum, self.BranchNum * HiddenSize)
            )
            FullRightParents = self.TensorLayers[LayerIndex][
                SampleIndices, RightParents, :
            ]
            RightPrefix = torch.where(
                RightIndices.remainder(Span).eq(Span - 1).unsqueeze(-1),
                FullRightParents,
                RightPrefix,
            )
            RightPrefixLayers.append(RightPrefix)
            ChildSpan = Span

        LcaLayers = torch.full_like(LeftIndices, TreeDepth)
        FoundLca = torch.zeros_like(LeftIndices, dtype=torch.bool)
        Span = 1
        for LayerIndex in range(TreeDepth + 1):
            SameNode = torch.div(
                LeftIndices, Span, rounding_mode='floor'
            ).eq(torch.div(RightIndices, Span, rounding_mode='floor'))
            SelectLayer = SameNode & ~FoundLca
            LcaLayers = torch.where(
                SelectLayer,
                torch.full_like(LcaLayers, LayerIndex),
                LcaLayers,
            )
            FoundLca = FoundLca | SameNode
            Span *= self.BranchNum

        CurrentFeatures = self.TensorLayers[0].new_zeros(QueryNum, HiddenSize)
        CurrentFeatures = torch.where(
            LcaLayers.eq(0).unsqueeze(-1), LeftSuffixLayers[0], CurrentFeatures
        )

        ChildSpan = 1
        for LayerIndex in range(1, TreeDepth + 1):
            Span = ChildSpan * self.BranchNum
            LeftPositions = torch.div(
                LeftIndices, ChildSpan, rounding_mode='floor'
            ).remainder(self.BranchNum)
            RightPositions = torch.div(
                RightIndices, ChildSpan, rounding_mode='floor'
            ).remainder(self.BranchNum)
            LeftSlots = F.one_hot(
                LeftPositions, num_classes=self.BranchNum
            ).to(FeatureDType).unsqueeze(-1)
            RightSlots = F.one_hot(
                RightPositions, num_classes=self.BranchNum
            ).to(FeatureDType).unsqueeze(-1)

            BaseInputs = (
                LeftSlots * LeftSuffixLayers[LayerIndex - 1].unsqueeze(1)
                + RightSlots * RightPrefixLayers[LayerIndex - 1].unsqueeze(1)
            )
            ParentIndices = torch.div(LeftIndices, Span, rounding_mode='floor')
            WrapInputs = LeftSlots * CurrentFeatures.unsqueeze(1)
            IsBaseLayer = LcaLayers.eq(LayerIndex).view(QueryNum, 1, 1)
            IsWrapLayer = LcaLayers.lt(LayerIndex).view(QueryNum, 1, 1)
            LayerInputs = torch.where(
                IsBaseLayer,
                BaseInputs,
                torch.where(IsWrapLayer, WrapInputs, torch.zeros_like(BaseInputs)),
            )
            LayerFeatures = self.UpLinear(
                LayerInputs.reshape(QueryNum, self.BranchNum * HiddenSize)
            )

            ExactNode = (
                LeftIndices.remainder(Span).eq(0)
                & RightIndices.remainder(Span).eq(Span - 1)
                & LcaLayers.eq(LayerIndex)
            )
            FullParents = self.TensorLayers[LayerIndex][
                SampleIndices, ParentIndices, :
            ]
            LayerFeatures = torch.where(
                ExactNode.unsqueeze(-1), FullParents, LayerFeatures
            )
            CurrentFeatures = torch.where(
                LcaLayers.le(LayerIndex).unsqueeze(-1),
                LayerFeatures,
                CurrentFeatures,
            )
            ChildSpan = Span

        return CurrentFeatures
