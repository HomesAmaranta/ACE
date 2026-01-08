# !/bin/bash 
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "根目录为：${PROJECT_ROOT}"
dataset=${1}

# cd $PROJECT_ROOT/data/sasrec
# bash finetune.sh $dataset 0.6 0.7
cd $PROJECT_ROOT/rqvae
# bash p_finetune_book.sh $dataset 0.6 0.7 0.7_ft
bash p_generate_code.sh $dataset \
                      ./ckpt/${dataset}/0.7_ft/last.pth \
                      _ft \
                      0 \
                      0.7
cd $PROJECT_ROOT/model
bash finetune.sh $dataset \
                   0.6 \
                   0.7 \
                   _ft 

# cd $PROJECT_ROOT/data/sasrec
# bash finetune.sh $dataset 0.7 0.8
cd $PROJECT_ROOT/rqvae
bash p_finetune_book.sh $dataset 0.7 0.8 0.8_ft
bash p_generate_code.sh $dataset \
                      ./ckpt/${dataset}/0.8_ft/last.pth \
                      _ft \
                      0 \
                      0.8
cd $PROJECT_ROOT/model
bash finetune.sh $dataset \
                   0.7 \
                   0.8 \
                   _ft 

# cd $PROJECT_ROOT/data/sasrec
# bash finetune.sh $dataset 0.8 0.9
cd $PROJECT_ROOT/rqvae
bash p_finetune_book.sh $dataset 0.8 0.9 0.9_ft
bash p_generate_code.sh $dataset \
                      ./ckpt/${dataset}/0.9_ft/last.pth \
                      _ft \
                      0 \
                      0.9
cd $PROJECT_ROOT/model
bash finetune.sh $dataset \
                   0.8 \
                   0.9 \
                   _ft 

# cd $PROJECT_ROOT/data/sasrec
# bash finetune.sh $dataset 0.9 1.0
cd $PROJECT_ROOT/rqvae
bash p_finetune_book.sh $dataset 0.9 1.0 1.0_ft
bash p_generate_code.sh $dataset \
                      ./ckpt/${dataset}/1.0_ft/last.pth \
                      _ft \
                      0 \
                      1.0
cd $PROJECT_ROOT/model
bash finetune.sh $dataset \
                   0.9 \
                   1.0 \
                   _ft 
