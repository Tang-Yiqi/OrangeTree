model=${1:-OrangeTreeFast}
mkdir -p "results/$model/SmallMIOL"

for dataset in "etth1" "etth2" "ettm1" "ettm2" "weather" "solar"
do
    for BranchNum in 5 4 3 2
    do
        for KRate in 0.001 0.01 0.1
        do
            if [ "$dataset" = "etth1" ] || [ "$dataset" = "ettm1" ] || [ "$dataset" = "ettm2" ] || [ "$dataset" = "etth2" ]; then
                EpochNum=50
                BatchSize=256
                LearningRate=0.0008
            elif [ "$dataset" = "weather" ]; then
                EpochNum=50
                BatchSize=256
                LearningRate=0.0016
            elif [ "$dataset" = "solar" ]; then
                EpochNum=5
                BatchSize=64
                LearningRate=0.0002
            fi

            echo "Starting model training:"
            python main.py --multirun \
            model=$model \
            dataset=$dataset \
            LossFunction="MIX" \
            device=cuda:0 \
            dataset.InputLen="[48,48,96,96]" \
            dataset.TargetLen="[48,96,48,96]" \
            model.BatchSize=$BatchSize \
            model.ValAndTestBatchSize=$BatchSize \
            model.WeighterHiddenSize=32 \
            model.LearningRate=$LearningRate \
            model.SamplingNum=128 \
            model.BranchNum=$BranchNum \
            model.DecoderBranchNum=$BranchNum \
            model.TopKMode="rate" \
            model.KRate=$KRate \
            model.EpochNum=$EpochNum \
            model.patience=3 \
            model.ReduceLRThreshold=3 \
            > "results/$model/SmallMIOL/$dataset,B$BranchNum,K$KRate.out" 2>&1
            echo "Model training completed"
            echo "----------------------------------------"

        done
    done
done


for dataset in "etth1" "etth2" "ettm1" "ettm2" "weather" "solar"
do
    for BranchNum in 5 4 3 2
    do
        for FixedK in 2 4 16 64
        do
            if [ "$dataset" = "etth1" ] || [ "$dataset" = "ettm1" ] || [ "$dataset" = "ettm2" ] || [ "$dataset" = "etth2" ]; then
                EpochNum=50
                BatchSize=256
                LearningRate=0.0008
            elif [ "$dataset" = "weather" ]; then
                EpochNum=50
                BatchSize=256
                LearningRate=0.0016
            elif [ "$dataset" = "solar" ]; then
                EpochNum=5
                BatchSize=64
                LearningRate=0.0002
            fi

            echo "Starting model training:"
            python main.py --multirun \
            model=$model \
            dataset=$dataset \
            LossFunction="MIX" \
            device=cuda:0 \
            dataset.InputLen="[48,48,96,96]" \
            dataset.TargetLen="[48,96,48,96]" \
            model.BatchSize=$BatchSize \
            model.ValAndTestBatchSize=$BatchSize \
            model.WeighterHiddenSize=32 \
            model.LearningRate=$LearningRate \
            model.SamplingNum=128 \
            model.BranchNum=$BranchNum \
            model.DecoderBranchNum=$BranchNum \
            model.TopKMode="fixed" \
            model.FixedK=$FixedK \
            model.EpochNum=$EpochNum \
            model.patience=3 \
            model.ReduceLRThreshold=3 \
            > "results/$model/SmallMIOL/$dataset,B$BranchNum,FixedK$FixedK.out" 2>&1
            echo "Model training completed"
            echo "----------------------------------------"

        done
    done
done
