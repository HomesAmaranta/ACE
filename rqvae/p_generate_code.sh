# 对物品（新/老）做冷启动，包含冲撞处理
dataset=${1}
rqvae_path=${2} # 之前是Nov-04-2025_07-00-54
shuffix=${3}
sk=${4} #是否使用sk处理最后一层；增量阶段不处理
time=${5}
if [ "$shuffix" = "None" ]; then
    shuffix=""
fi
data_path=../data/${dataset}/item_emb_${time}.parquet
output_file=../data/${dataset}/${dataset}_${time}${shuffix}.npy
old_code=None # 是否需要加上历史code

python mygenerate_code.py   --rqvae_path $rqvae_path \
                            --data_path $data_path \
                            --output_file $output_file \
                            --old_code $old_code \
                            --sk $sk

