#!/bin/bash
# 使用训练好的模型生成竞赛提交文件

# 激活conda环境
source /data/shaozj/anaconda3/bin/activate
conda activate ds

# 运行训练脚本并生成提交文件
# 注意：这会使用现有的最佳模型参数重新训练一次，然后生成提交文件
python train_supervised.py \
    -d phase1 \
    --prefix tgn-attn \
    --n_degree 10 \
    --bs 1024 \
    --n_epoch 20 \
    --n_layer 1 \
    --lr 0.0001 \
    --drop_out 0.1 \
    --gpu 7 \
    --node_dim 64 \
    --time_dim 64 \
    --message_dim 64 \
    --memory_dim 64 \
    --early_stop_metric auc \
    --n_runs 1 \
    --auto_pos_weight \
    --generate_submission \
    2>&1 | tee submission_generation_$(date +%Y%m%d_%H%M%S).log

echo "提交文件生成完成！请在 results/ 目录下查找 *_submission_test.npy 文件"

