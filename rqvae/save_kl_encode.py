import collections
import json
import logging

import numpy as np
import torch
from time import time
from torch import optim
from tqdm import tqdm

from torch.utils.data import DataLoader

from datasets import EmbDataset
from models.rqvae_dual import RQVAE
import argparse
import torch.nn.functional as F
import os

def check_collision(all_indices_str):
    tot_item = len(all_indices_str)
    tot_indice = len(set(all_indices_str.tolist()))
    return tot_item==tot_indice

def get_indices_count(all_indices_str):
    indices_count = collections.defaultdict(int)
    for index in all_indices_str:
        indices_count[index] += 1
    return indices_count

def get_collision_item(all_indices_str):
    index2id = {}
    for i, index in enumerate(all_indices_str):
        if index not in index2id:
            index2id[index] = []
        index2id[index].append(i)

    collision_item_groups = []

    for index in index2id:
        if len(index2id[index]) > 1:
            collision_item_groups.append(index2id[index])

    return collision_item_groups

# Attention: Remember to change the dataset name and checkpoint path
# if you want to generate codes for other datasets.
def parse_args():
    parser = argparse.ArgumentParser(description="Index")

    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('--epochs', type=int, default=3000, help='number of epochs')
    parser.add_argument('--batch_size', type=int, default=1024, help='batch size')
    parser.add_argument('--num_workers', type=int, default=4, )
    parser.add_argument('--eval_step', type=int, default=50, help='eval step')
    parser.add_argument('--learner', type=str, default="AdamW", help='optimizer')
    parser.add_argument('--lr_scheduler_type', type=str, default="linear", help='scheduler')
    parser.add_argument('--warmup_epochs', type=int, default=50, help='warmup epochs')
    parser.add_argument("--weight_decay", type=float, default=1e-4, help='l2 regularization weight')
    parser.add_argument("--dropout_prob", type=float, default=0.0, help="dropout ratio")
    parser.add_argument("--bn", type=bool, default=False, help="use bn or not")
    parser.add_argument("--loss_type", type=str, default="mse", help="loss_type")
    parser.add_argument("--kmeans_init", type=bool, default=True, help="use kmeans_init or not")
    parser.add_argument("--kmeans_iters", type=int, default=100, help="max kmeans iters")
    parser.add_argument('--sk_epsilons', type=float, nargs='+', default=[0.0, 0.0, 0.003], help="sinkhorn epsilons")
    parser.add_argument("--sk_iters", type=int, default=50, help="max sinkhorn iters")
    parser.add_argument("--device", type=str, default="cuda", help="gpu or cpu")
    parser.add_argument('--num_emb_list', type=int, nargs='+', default=[256,256,256], help='emb num of every vq')
    parser.add_argument('--e_dim', type=int, default=32, help='vq codebook embedding size')
    parser.add_argument('--quant_loss_weight', type=float, default=1.0, help='vq quantion loss weight')
    parser.add_argument("--beta", type=float, default=0.25, help="Beta for commitment loss")
    parser.add_argument('--layers', type=int, nargs='+', default=[512,256,128,64], help='hidden sizes of every layer')
    parser.add_argument('--save_limit', type=int, default=5, help='save limit for ckpt')
    
    parser.add_argument("--old_rqvae_path", type=str, required=True, help="RQVAE的路径")
    parser.add_argument("--data_path", type=str, required=True, help="Input data path.")
    parser.add_argument("--save_encoded_path", type=str, required=True, help="CFemb路径")
    parser.add_argument("--save_kl_probs_path", type=str, required=True, help="CFemb路径")
    parser.add_argument("--kl_temp", type=float, default="1.0", help="CFemb路径")

    return parser.parse_args()

def load_model(args, data, ckpt_path):
    model = RQVAE(in_dim=data.dim,
                    num_emb_list=args.num_emb_list,
                    e_dim=args.e_dim,
                    layers=args.layers,
                    dropout_prob=args.dropout_prob,
                    bn=args.bn,
                    loss_type=args.loss_type,
                    quant_loss_weight=args.quant_loss_weight,
                    kmeans_init=args.kmeans_init,
                    kmeans_iters=args.kmeans_iters,
                    sk_epsilons=args.sk_epsilons,
                    sk_iters=args.sk_iters,
                    )

    model.load_ckpt(ckpt_path)
    model = model.to(device)
    model.eval()
    return model

if __name__=="__main__":
    args=parse_args()
    device = torch.device("cuda")
    data = EmbDataset(args.data_path)
    dataloader = DataLoader(data,num_workers=args.num_workers,
                                batch_size=args.batch_size, shuffle=False,
                                pin_memory=True)

    model=load_model(args, data, args.old_rqvae_path)

    encoded_list = []
    log_probs_list = []

    print("Processing batches...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Encoding"):
            x = batch[0].to(device, non_blocking=True)  # [B, D]

            # Get encoder output
            xe = model.encoder(x)  # [B, hidden_dim]
            encoded_list.append(xe.cpu().numpy())

            # Get teacher log probs per layer
            log_probs = model.get_layer_log_probs(xe, temperature=args.kl_temp)  # [B, L, K]
            log_probs_list.append(log_probs.cpu().numpy())

    # Concatenate all
    all_encoded = np.concatenate(encoded_list, axis=0)      # [N, hidden_dim]
    all_log_probs = np.concatenate(log_probs_list, axis=0)  # [N, L, K]

    # Save
    os.makedirs(os.path.dirname(args.save_encoded_path), exist_ok=True)
    np.save(args.save_encoded_path, all_encoded)
    print(f"✅ Encoded vectors saved to: {args.save_encoded_path}")

    np.save(args.save_kl_probs_path, all_log_probs)
    print(f"✅ Teacher log probs saved to: {args.save_kl_probs_path}")
