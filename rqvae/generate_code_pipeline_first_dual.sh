# 对物品（新/老）做冷启动，不包含冲撞处理，且没有旧码本
dataset=Beauty

rqvae_path=/home/fengyuebo/projects/ACE/rqvae/ckpt/Beauty/0.7_dual_lesscf/last.pth
output_file=../data/${dataset}/${dataset}_0.7_dual_lesscf.npy
old_code=../data/${dataset}/${dataset}_0.6_cf.npy
data_path=../data/${dataset}/item_emb_0.7.parquet
first_only=1

python get_model_indices_dual.py --rqvae_path $rqvae_path \
                            --data_path $data_path \
                            --output_file $output_file \
                            --old_code $old_code \
                            --first_only $first_only 
