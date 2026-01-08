lowest_gpu=$(~/projects/get_lowest_gpu.sh)
echo "Using GPU $lowest_gpu"
export CUDA_VISIBLE_DEVICES=$lowest_gpu

dataset=${1}
shuffix=${2}
if [ "$shuffix" = "None" ]; then
    shuffix=""
fi

time="0.7"
ckpt_path="None"

save_path="./ckpt/tiger_${dataset}_${time}${shuffix}.pth"
code_path="../data/${dataset}/${dataset}_${time}${shuffix}.npy"
log_path="./logs/tiger_${dataset}_${time}${shuffix}.log"
type=train
data="_${time}.parquet"
current_epoch=0
num_epochs=200
evaluate_epoch=0
desc=0.6模型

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