lowest_gpu=$(~/projects/get_lowest_gpu.sh)
echo "Using GPU $lowest_gpu"
export CUDA_VISIBLE_DEVICES=$lowest_gpu

dataset=Beauty
shuffix=0.8_dual_3
type=test
ckpt_path=/home/fengyuebo/projects/ACE/model/ckpt/tiger_Beauty_0.7_dual.pth   # 预训练模型
code_path=/home/fengyuebo/projects/ACE/data/Beauty/Beauty_0.7_dual.npy # 有冷启动和增量微调两种
log_path=./logs/test.log
data=_0.7.parquet
desc=测试冷启动物品（0.6-0.7）能跑多少

python main_trie.py --type $type \
            --ckpt_path $ckpt_path \
            --code_path $code_path \
            --log_path $log_path \
            --data $data \
            --desc $desc \
            --save_path None \
            --current_epoch 0 \
            --dataset $dataset