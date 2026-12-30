model=${1:-OrangeTreeFast}
mkdir -p "results/$model/MIOL"

for dataset in "etth1" "etth2" "ettm1" "ettm2" "weather" "solar"
do
    for BranchNum in 5 4 3 2
    do
        for KRate in 0.001 0.01 0.1
        do
            if [ "$dataset" = "etth1" ] || [ "$dataset" = "ettm1" ] || [ "$dataset" = "ettm2" ] || [ "$dataset" = "etth2" ]; then
                EpochNum=50
                BatchSize=128
                LearningRate=0.0004
            elif [ "$dataset" = "weather" ]; then
                EpochNum=50
                BatchSize=48
                LearningRate=0.0003
            elif [ "$dataset" = "solar" ]; then
                EpochNum=10
                BatchSize=16
                LearningRate=0.00005
            fi

            echo "Starting model training:"
            python main.py --multirun \
            model=$model \
            dataset=$dataset \
            LossFunction="MIX" \
            device=cuda:0 \
            dataset.InputLen="[48,48,96,96,96,96,144,144]" \
            dataset.TargetLen="[96,192,96,192,336,720,336,720]" \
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
            > "results/$model/MIOL/$dataset,B$BranchNum,K$KRate.out" 2>&1
            echo "Model training completed"
            echo "----------------------------------------"

        done
    done
done


for dataset in "etth1" "etth2" "ettm1" "ettm2" "weather" "solar"
do
    for BranchNum in 5 4 3 2
    do
        for FixedK in 4 16 64
        do
            if [ "$dataset" = "etth1" ] || [ "$dataset" = "ettm1" ] || [ "$dataset" = "ettm2" ] || [ "$dataset" = "etth2" ]; then
                EpochNum=50
                BatchSize=128
                LearningRate=0.0004
            elif [ "$dataset" = "weather" ]; then
                EpochNum=50
                BatchSize=48
                LearningRate=0.0003
            elif [ "$dataset" = "solar" ]; then
                EpochNum=10
                BatchSize=16
                LearningRate=0.00005
            fi

            echo "Starting model training:"
            python main.py --multirun \
            model=$model \
            dataset=$dataset \
            LossFunction="MIX" \
            device=cuda:0 \
            dataset.InputLen="[48,48,96,96,96,96,144,144]" \
            dataset.TargetLen="[96,192,96,192,336,720,336,720]" \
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
            > "results/$model/MIOL/$dataset,B$BranchNum,FixedK$FixedK.out" 2>&1
            echo "Model training completed"
            echo "----------------------------------------"

        done
    done
done
