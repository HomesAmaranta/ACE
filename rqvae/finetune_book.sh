# 对码本做增量式训练
dataset=Toys
data_path=../data/${dataset}/item_emb_0.8.parquet
cf_loss=1
cf_path=../data/${dataset}/item_cf_0.8.pth
rqvae_path=./ckpt/${dataset}/0.6_cf/last.pth
epochs=5000

python main.py --data_path $data_path \
               --cf_loss $cf_loss \
               --cf_path $cf_path \
               --rqvae_path $rqvae_path \
               --epochs $epochs \
               --lr 0.0001 \
               --dataset $dataset 
