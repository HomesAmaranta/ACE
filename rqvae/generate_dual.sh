# 对物品（新/老）做冷启动，不包含冲撞处理，且没有旧码本
dataset=${1}
s=${2}
e=${3}

if [ $s == 0.6 ]; then
    old_code_shu="cf"
else
    old_code_shu="dual"
fi

rqvae_path=./ckpt/${dataset}/${e}_dual/last.pth
output_file=../data/${dataset}/${dataset}_${e}_dual.npy
old_code=../data/${dataset}/${dataset}_${s}_${old_code_shu}.npy
data_path=../data/${dataset}/item_emb_${e}.parquet
first_only=1

python get_model_indices_dual.py --rqvae_path $rqvae_path \
                            --data_path $data_path \
                            --output_file $output_file \
                            --old_code $old_code \
                            --first_only $first_only 
