CUDA_VISIBLE_DEVICES=0 python train.py \
    --batch_size 512 \
    --num_epochs 200 \
    --learning_rate 0.1 \
    --momentum 0.9 \
    --weight_decay 5e-4 \
    --use_residual