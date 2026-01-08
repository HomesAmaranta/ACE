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
    shu="0.6_cf"
else
    shu="${s}_dual"
fi
stable_loss=1
stable_weight=1
kl_loss_all=1
kl_temp=1
rqvae_path=./ckpt/${dataset}/${shu}/last.pth

epochs=5000

TQDM_DISABLE=1 python main_dual.py --data_path $data_path \
               --cf_loss $cf_loss \
               --cf_path $cf_path \
               --stable_loss $stable_loss \
               --stable_weight $stable_weight \
               --rqvae_path $rqvae_path \
               --epochs $epochs \
               --kl_loss_all $kl_loss_all \
               --kl_temp $kl_temp \
               --dataset $dataset \
               --dir $dir \
               --lr 0.0001