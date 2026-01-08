# 对物品（新/老）做冷启动，包含冲撞处理
dataset=Beauty
rqvae_path=/home/fengyuebo/projects/ACE/rqvae/ckpt/Beauty/0.7_ft/best_collision_model.pth
data_path=../data/${dataset}/item_emb_0.7.parquet
output_file=../data/${dataset}/${dataset}_0.7_ft_col.npy
old_code=None # 是否需要加上历史code

python mygenerate_code.py   --rqvae_path $rqvae_path \
                            --data_path $data_path \
                            --output_file $output_file \
                            --old_code $old_code \
                            --sk 0

