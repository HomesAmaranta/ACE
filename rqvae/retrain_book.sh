# 对码本做重新训练
dataset=${1}
time=0.6
data_path=../data/${dataset}/item_emb_${time}.parquet
cf_loss=${2}
dir=${3}
cf_path=../data/${dataset}/item_cf_${time}.pth
rqvae_path=None 
epochs=20000

python main.py --data_path $data_path \
               --cf_loss $cf_loss \
               --cf_path $cf_path \
               --rqvae_path $rqvae_path \
               --epochs $epochs \
               --dataset $dataset \
               --dir $dir