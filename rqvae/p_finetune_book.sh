# 对码本做增量式训练
lowest_gpu=$(~/projects/get_lowest_gpu.sh)
echo "Using GPU $lowest_gpu"
export CUDA_VISIBLE_DEVICES=$lowest_gpu

dataset=${1}
s=${2}
e=${3}
dir=${4}
data_path=../data/${dataset}/item_emb_${e}.parquet
cf_loss=1
cf_path=../data/${dataset}/item_cf_${e}.pth
if [ "$s" = "0.6" ]; then
    old_shu=${s}_cf
else
    old_shu=${s}_ft
fi

rqvae_path=./ckpt/${dataset}/${old_shu}/last.pth
epochs=5000

TQDM_DISABLE=1 python main.py --data_path $data_path \
               --cf_loss $cf_loss \
               --cf_path $cf_path \
               --rqvae_path $rqvae_path \
               --epochs $epochs \
               --lr 0.0001 \
               --dataset $dataset \
               --dir $dir
