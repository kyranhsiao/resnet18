#!/bin/bash

# Create directories
mkdir -p logs/resnet18_residual
mkdir -p logs/resnet18_no_residual

mkdir -p checkpoints/resnet18_residual
mkdir -p checkpoints/resnet18_no_residual

echo "Starting residual model on GPU 0 ..."
CUDA_VISIBLE_DEVICES=0 python train.py \
    --batch_size 512 \
    --num_epochs 400 \
    --learning_rate 0.1 \
    --momentum 0.9 \
    --weight_decay 5e-4 \
    --use_residual \
    --log_dir logs/resnet18_residual \
    --ckpt_dir checkpoints/resnet18_residual \
    > logs/resnet18_residual/train.log 2>&1 &

PID1=$!

echo "Starting plain model on GPU 1 ..."
CUDA_VISIBLE_DEVICES=1 python train.py \
    --batch_size 512 \
    --num_epochs 400 \
    --learning_rate 0.1 \
    --momentum 0.9 \
    --weight_decay 5e-4 \
    --log_dir logs/resnet18_no_residual \
    --ckpt_dir checkpoints/resnet18_no_residual \
    > logs/resnet18_no_residual/train.log 2>&1 &

PID2=$!

echo "Residual PID: $PID1"
echo "PlainNet  PID: $PID2"

wait

echo "All experiments finished."