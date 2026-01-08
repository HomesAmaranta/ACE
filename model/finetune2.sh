lowest_gpu=$(~/projects/get_lowest_gpu.sh)
echo "Using GPU $lowest_gpu"
export CUDA_VISIBLE_DEVICES=$lowest_gpu

dataset=Beauty

suffix="_dual_equal"
time="0.7"
ckpt_path="./ckpt/tiger_${dataset}_0.6_cf.pth" # 预训练模型的路径

save_path="./ckpt/tiger_${dataset}_${time}${suffix}.pth"
code_path="../data/${dataset}/${dataset}_${time}${suffix}.npy"
log_path="./logs/tiger_${dataset}_${time}${suffix}.log"
type=train
data="_${time}.parquet"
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

CUDA_VISIBLE_DEVICES=$lowest_gpu python main_trie.py --type $type \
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