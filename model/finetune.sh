lowest_gpu=$(~/projects/get_lowest_gpu.sh)
echo "Using GPU $lowest_gpu"
export CUDA_VISIBLE_DEVICES=$lowest_gpu

dataset=${1}

s=${2}
e=${3}
suffix=${4}
if [ $s == 0.6 ]; then
    ckpt_path_shu="_cf"
else
    ckpt_path_shu=$suffix
fi

ckpt_path="./ckpt/tiger_${dataset}_${s}${ckpt_path_shu}.pth" # 预训练模型的路径

save_path="./ckpt/tiger_${dataset}_${e}${suffix}.pth"
code_path="../data/${dataset}/${dataset}_${e}${suffix}.npy"
log_path="./logs/tiger_${dataset}_${e}${suffix}.log"
type=train
data="_${e}.parquet"
current_epoch=0
num_epochs=200
evaluate_epoch=0
desc=现在重新按照validloss来寻找最优的

echo "python main_trie.py --type $type \
            --ckpt_path $ckpt_path \
            --code_path $code_path \
            --log_path $log_path \
            --data $data \
            --desc $desc \
            --save_path $save_path \
            --current_epoch $current_epoch \
            --num_epochs $num_epochs \
            --evaluate_epoch $evaluate_epoch"

python main_trie.py --type $type \
            --ckpt_path $ckpt_path \
            --code_path $code_path \
            --log_path $log_path \
            --data $data \
            --desc $desc \
            --save_path $save_path \
            --current_epoch $current_epoch \
            --num_epochs $num_epochs \
            --evaluate_epoch $evaluate_epoch \
            --dataset $dataset