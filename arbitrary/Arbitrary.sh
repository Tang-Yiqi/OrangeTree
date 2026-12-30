# ============================================================================
# GENERALIST-SPECIALIST GAP EXPERIMENT (Arbitrary Length)
# WARNING: Training can be extremely unstable in this setting.
# ============================================================================

model=${1:-OrangeTreeFast}
mkdir -p "results/$model/Arbitrary"

for dataset in "etth1" "ettm1"
do
    for BranchNum in 5 4 3 2
    do
        for KRate in 0.001 0.01 0.1
        do
            echo "Starting model training:"
            python arbitrary/MainArbitrary.py --multirun \
            model=$model \
            dataset=$dataset \
            LossFunction="MIX" \
            device=cuda:0 \
            +dataset.InputRange="[48,96]" \
            +dataset.OutputRange="[48,96]" \
            dataset.InputLen="[48,48,96,96]" \
            dataset.TargetLen="[48,96,48,96]" \
            model.BatchSize=128 \
            model.ValAndTestBatchSize=128 \
            model.WeighterHiddenSize=32 \
            model.LearningRate=0.0004 \
            model.SamplingNum=128 \
            model.BranchNum=$BranchNum \
            model.DecoderBranchNum=$BranchNum \
            model.TopKMode="rate" \
            model.KRate=$KRate \
            model.EpochNum=50 \
            model.patience=3 \
            model.ReduceLRThreshold=3 \
            > "results/$model/Arbitrary/$dataset,B$BranchNum,K$KRate.out" 2>&1
            echo "Model training completed"
            echo "----------------------------------------"

        done
    done
done


for dataset in "etth1" "ettm1"
do
    for BranchNum in 5 4 3 2
    do
        for FixedK in 4 16 64
        do
            echo "Starting model training:"
            python arbitrary/MainArbitrary.py --multirun \
            model=$model \
            dataset=$dataset \
            LossFunction="MIX" \
            device=cuda:0 \
            +dataset.InputRange="[48,96]" \
            +dataset.OutputRange="[48,96]" \
            dataset.InputLen="[48,48,96,96]" \
            dataset.TargetLen="[48,96,48,96]" \
            model.BatchSize=128 \
            model.ValAndTestBatchSize=128 \
            model.WeighterHiddenSize=32 \
            model.LearningRate=0.0004 \
            model.SamplingNum=128 \
            model.BranchNum=$BranchNum \
            model.DecoderBranchNum=$BranchNum \
            model.TopKMode="fixed" \
            model.FixedK=$FixedK \
            model.EpochNum=50 \
            model.patience=3 \
            model.ReduceLRThreshold=3 \
            > "results/$model/Arbitrary/$dataset,B$BranchNum,FixedK$FixedK.out" 2>&1
            echo "Model training completed"
            echo "----------------------------------------"

        done
    done
done
