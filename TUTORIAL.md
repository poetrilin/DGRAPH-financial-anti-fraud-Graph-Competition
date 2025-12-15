# TGN-DGraphFin 使用教程

本文档提供详细的步骤说明，帮助你快速上手 TGN-DGraphFin 项目。

---

## 📋 目录

- [环境配置](#环境配置)
- [数据准备](#数据准备)
- [快速开始](#快速开始)
- [详细步骤](#详细步骤)
- [参数说明](#参数说明)
- [常见问题](#常见问题)

---

## 🛠️ 环境配置

### 1. 创建 Conda 环境

```bash
# 创建新环境
conda create -n tgn-dgraphfin python=3.8

# 激活环境
conda activate tgn-dgraphfin
```

### 2. 安装依赖

**方法 1: 使用 requirements.txt**
```bash
cd /data/shaozj/Code/ds/TGN-DGraphFin
pip install -r requirements.txt
```

**方法 2: 使用 conda (推荐)**
```bash
# 安装 PyTorch (CUDA 11.7)
conda install pytorch==1.13.1 torchvision==0.14.1 cudatoolkit=11.7 -c pytorch -c conda-forge

# 安装其他依赖
pip install pandas==1.4.1 scikit-learn==1.0.2 tqdm
```

**方法 3: CPU 版本**
```bash
pip install torch==1.13.1+cpu torchvision==0.14.1+cpu -f https://download.pytorch.org/whl/torch_stable.html
pip install pandas==1.4.1 scikit-learn==1.0.2 tqdm
```

### 3. 验证安装

```bash
python -c "import torch; print('PyTorch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

---

## 📊 数据准备

### 1. 数据文件结构

确保数据文件放置在正确位置：

```
TGN-DGraphFin/
├── data/
│   └── phase1/
│       └── phase1.npz  # 原始数据文件
```

### 2. 获取数据

如果数据文件在其他位置，可以复制或创建软链接：

```bash
# 方法1: 复制数据文件
cp /path/to/phase1_gdata.npz /data/shaozj/Code/ds/TGN-DGraphFin/data/phase1/phase1.npz

# 方法2: 创建软链接
mkdir -p /data/shaozj/Code/ds/TGN-DGraphFin/data/phase1
ln -s /path/to/phase1_gdata.npz /data/shaozj/Code/ds/TGN-DGraphFin/data/phase1/phase1.npz
```

### 3. 使用转换脚本 (如果需要)

如果你的数据文件名为 `phase1_gdata.npz`，可以使用转换脚本：

```bash
cd /data/shaozj/Code/ds/TGN-DGraphFin
python convert_phase1_data.py
```

---

## 🚀 快速开始

### 一键运行完整流程

```bash
cd /data/shaozj/Code/ds/TGN-DGraphFin

# 激活环境
conda activate tgn-dgraphfin

# 运行完整流程 (数据预处理 + 预训练 + 下游任务)
bash run_tgn.sh -t all -g 0

# 生成的结果在 results/run_YYYYMMDD_HHMMSS/ 目录下
```

**参数说明**：
- `-t all`: 运行完整流程 (preprocess + pretrain + downstream)
- `-g 0`: 使用 GPU 0 (根据你的 GPU 编号调整)

**预期输出**：
- 预训练模型: `saved_models/tgn-attn-phase1.pth`
- 提交文件: `results/run_YYYYMMDD_HHMMSS/tgn-attn_node_classification_submission_test.npy`
- 训练日志: `results/run_YYYYMMDD_HHMMSS/*.log`

---

## 📝 详细步骤

### 步骤 1: 数据预处理

将原始 npz 文件转换为训练格式：

```bash
cd /data/shaozj/Code/ds/TGN-DGraphFin/utils
python preprocess_dgraphfin.py --data phase1
```

**输出文件** (在 `data/phase1/` 目录下):
- `ml_phase1.csv` - 完整图数据
- `ml_phase1_train.csv` - 训练集
- `ml_phase1_val.csv` - 验证集
- `ml_phase1_test.csv` - 测试集
- `ml_phase1_node.npy` - 节点特征
- `ml_phase1_edge.npy` - 边特征

### 步骤 2: 自监督预训练

使用链接预测任务进行预训练：

```bash
cd /data/shaozj/Code/ds/TGN-DGraphFin

python train_self_supervised.py \
    -d phase1 \
    --n_degree 10 \
    --bs 2048 \
    --n_epoch 20 \
    --n_layer 1 \
    --lr 0.001 \
    --prefix tgn-attn \
    --gpu 0 \
    --node_dim 64 \
    --time_dim 64 \
    --message_dim 64 \
    --memory_dim 64
```

**训练时间**: 约 10-15 分钟 (20 epochs)

**输出**:
- 模型权重: `saved_models/tgn-attn-phase1.pth`
- 训练日志: 终端输出

**关键指标**:
- Validation AUC: 通常在 0.85-0.88 之间
- Test AUC: 通常在 0.88-0.89 之间

### 步骤 3: 下游节点分类任务

使用预训练模型进行节点分类：

```bash
cd /data/shaozj/Code/ds/TGN-DGraphFin

python train_supervised.py \
    -d phase1 \
    --n_degree 10 \
    --bs 1024 \
    --n_epoch 20 \
    --n_layer 1 \
    --lr 0.0001 \
    --prefix tgn-attn \
    --gpu 0 \
    --node_dim 64 \
    --time_dim 64 \
    --message_dim 64 \
    --memory_dim 64 \
    --early_stop_metric auc \
    --n_runs 1 \
    --auto_pos_weight \
    --generate_submission
```

**训练时间**: 约 5 分钟 (20 epochs，通常会提前停止)

**输出**:
- 提交文件: `results/tgn-attn_node_classification_submission_test.npy`
- 模型检查点: `saved_checkpoints/tgn-attn-phase1-*.pth`

**关键指标**:
- Validation AUC: 通常在 0.78-0.79 之间
- Test AUC: 0.5 (测试集标签未公开，本地无法评估)

---

## ⚙️ 参数说明

### 通用参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `-d, --data` | 数据集名称 | `phase1` |
| `--gpu` | GPU 编号 | `0` 或 `7` |
| `--n_degree` | 邻居采样数量 | `10` |
| `--n_layer` | GNN 层数 | `1` |
| `--node_dim` | 节点嵌入维度 | `64` |
| `--time_dim` | 时间编码维度 | `64` |
| `--message_dim` | 消息维度 | `64` |
| `--memory_dim` | 记忆维度 | `64` |

### 预训练参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `--bs` | 批量大小 | `2048` |
| `--n_epoch` | 训练轮数 | `20` |
| `--lr` | 学习率 | `0.001` |
| `--prefix` | 模型前缀 | `tgn-attn` |

### 下游任务参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `--bs` | 批量大小 | `1024` |
| `--n_epoch` | 训练轮数 | `20` |
| `--lr` | 学习率 | `0.0001` |
| `--auto_pos_weight` | 自动计算正类权重 | 建议启用 |
| `--generate_submission` | 生成提交文件 | 建议启用 |
| `--early_stop_metric` | 早停指标 | `auc` |
| `--n_runs` | 运行次数 | `1` 或 `5` |

### 运行脚本参数

```bash
bash run_tgn.sh [选项]

选项:
  -t, --task TASK          任务类型 (preprocess, pretrain, downstream, all)
  -g, --gpu GPU            GPU ID (默认: 7)
  -m, --memory             是否使用内存 (true/false, 默认: false)
  -b, --batch-size SIZE    批量大小
  -e, --epochs EPOCHS      训练轮数
  -l, --lr LR              学习率
  -r, --runs RUNS          运行次数 (默认: 1)
  -d, --dim DIM            嵌入维度 (默认: 64)
  -o, --output DIR         输出目录 (默认: ./results)
  -h, --help               显示帮助信息
```

**示例**:

```bash
# 仅运行预处理
bash run_tgn.sh -t preprocess

# 仅运行预训练
bash run_tgn.sh -t pretrain -g 1 -e 30

# 仅运行下游任务
bash run_tgn.sh -t downstream -g 0

# 完整流程，使用 GPU 1，30 个 epoch
bash run_tgn.sh -t all -g 1 -e 30 -r 3

# 自定义输出目录
bash run_tgn.sh -t all -g 0 -o ./my_results
```

---

## 🎯 输出说明

### 1. 预训练输出

**模型文件**:
- `saved_models/tgn-attn-phase1.pth` - 最佳预训练模型

**性能指标**:
- Validation AUC: ~0.88
- Validation AP: ~0.90
- Test AUC: ~0.89
- Test AP: ~0.91

### 2. 下游任务输出

**模型文件**:
- `saved_checkpoints/tgn-attn-phase1-{epoch}.pth` - 每个 epoch 的检查点
- `saved_checkpoints/tgn-attn-phase1-{epoch}-node-classification.pth` - decoder 检查点

**提交文件**:
- `results/tgn-attn_node_classification_submission_test.npy`
- Shape: `(354578, 2)`
- Dtype: `float32`
- 内容: `[prob_class0, prob_class1]` 每个测试样本的预测概率

**性能指标**:
- Validation AUC: ~0.784
- Test AUC:  (本地无法评估)

### 3. 日志文件

使用 `run_tgn.sh` 运行时，所有输出会保存在 `results/run_YYYYMMDD_HHMMSS/` 目录：

```
results/run_20251112_171323/
├── pretrain.log           # 预训练日志
├── downstream.log         # 下游任务日志
├── preprocess.log         # 预处理日志
├── params.txt             # 运行参数
└── RESULTS_SUMMARY.txt    # 结果摘要
```

---

## 🔧 高级用法

### 1. 超参数调优

**调整 pos_weight (类别不平衡权重)**:

```bash
# 尝试不同的 pos_weight 值
for pw in 20 40 60 80 100; do
    python train_supervised.py \
        -d phase1 --prefix tgn-attn --n_degree 10 --bs 1024 --n_epoch 20 \
        --n_layer 1 --lr 0.0001 --drop_out 0.1 --gpu 0 \
        --node_dim 64 --time_dim 64 --message_dim 64 --memory_dim 64 \
        --early_stop_metric auc --n_runs 1 --pos_weight $pw --generate_submission
done
```

**调整学习率**:

```bash
# 尝试不同的学习率
for lr in 0.00005 0.0001 0.0002; do
    python train_supervised.py \
        -d phase1 --prefix tgn-attn --n_degree 10 --bs 1024 --n_epoch 20 \
        --n_layer 1 --lr $lr --drop_out 0.1 --gpu 0 \
        --node_dim 64 --time_dim 64 --message_dim 64 --memory_dim 64 \
        --early_stop_metric auc --n_runs 1 --auto_pos_weight --generate_submission
done
```

**增加模型深度**:

```bash
# 尝试 2 层和 3 层 GNN
for layers in 2 3; do
    python train_supervised.py \
        -d phase1 --prefix tgn-attn --n_degree 10 --bs 1024 --n_epoch 30 \
        --n_layer $layers --lr 0.0001 --drop_out 0.1 --gpu 0 \
        --node_dim 64 --time_dim 64 --message_dim 64 --memory_dim 64 \
        --early_stop_metric auc --n_runs 1 --auto_pos_weight --generate_submission
done
```

### 2. 多次运行取平均

```bash
# 运行 5 次，取平均结果
python train_supervised.py \
    -d phase1 --prefix tgn-attn --n_degree 10 --bs 1024 --n_epoch 20 \
    --n_layer 1 --lr 0.0001 --drop_out 0.1 --gpu 0 \
    --node_dim 64 --time_dim 64 --message_dim 64 --memory_dim 64 \
    --early_stop_metric auc --n_runs 5 --auto_pos_weight --generate_submission
```

### 3. 使用内存模块

```bash
# 启用记忆模块 (需要更多内存，训练更慢，但可能效果更好)
python train_self_supervised.py \
    -d phase1 --prefix tgn-attn --n_degree 10 --bs 1024 --n_epoch 20 \
    --n_layer 1 --lr 0.001 --gpu 0 \
    --node_dim 64 --time_dim 64 --message_dim 64 --memory_dim 64 \
    --use_memory

python train_supervised.py \
    -d phase1 --prefix tgn-attn --n_degree 10 --bs 512 --n_epoch 20 \
    --n_layer 1 --lr 0.0001 --gpu 0 \
    --node_dim 64 --time_dim 64 --message_dim 64 --memory_dim 64 \
    --use_memory --auto_pos_weight --generate_submission
```

---

## ❓ 常见问题

### Q1: CUDA out of memory 错误

**解决方法**:
```bash
# 减小批量大小
--bs 512  # 原来是 1024 或 2048

# 或减小邻居采样数量
--n_degree 5  # 原来是 10

# 或减小嵌入维度
--node_dim 32 --time_dim 32 --message_dim 32 --memory_dim 32
```

### Q2: 找不到数据文件

**错误信息**: `FileNotFoundError: NPZ file not found`

**解决方法**:
```bash
# 检查文件是否存在
ls -la /data/shaozj/Code/ds/TGN-DGraphFin/data/phase1/phase1.npz

# 如果不存在，复制或创建软链接
cp /path/to/phase1_gdata.npz /data/shaozj/Code/ds/TGN-DGraphFin/data/phase1/phase1.npz

# 或运行转换脚本
python convert_phase1_data.py
```

### Q3: 训练速度太慢

**优化方法**:
```bash
# 1. 使用更大的批量大小 (如果显存够用)
--bs 4096

# 2. 减少 epoch 数量
--n_epoch 10

# 3. 使用更少的邻居采样
--n_degree 5

# 4. 减少运行次数
--n_runs 1
```

### Q4: 验证集 AUC 不提升

**可能原因和解决方法**:

1. **学习率过大**: 降低学习率到 `0.00005` 或 `0.00001`
2. **类别不平衡**: 启用 `--auto_pos_weight` 或手动设置 `--pos_weight`
3. **模型过拟合**: 增加 `--drop_out` 到 `0.2` 或 `0.3`
4. **训练数据不足**: 使用数据增强或调整训练/验证比例

### Q5: 测试集 AUC 显示 0.5

**说明**: 这是**正常现象**！

测试集的标签被竞赛平台隐藏 (标记为 -100)，本地无法计算真实 AUC。
- 以**验证集 AUC** 作为模型性能参考
- 生成提交文件后，上传到竞赛平台获得真实测试集 AUC

### Q6: 如何查看训练进度

**方法 1**: 实时查看日志
```bash
tail -f results/run_YYYYMMDD_HHMMSS/downstream.log
```

**方法 2**: 查看最后几行
```bash
tail -50 results/run_YYYYMMDD_HHMMSS/downstream.log
```

**方法 3**: 搜索关键指标
```bash
grep "val auc" results/run_YYYYMMDD_HHMMSS/downstream.log
grep "Best val" results/run_YYYYMMDD_HHMMSS/downstream.log
```

### Q7: 如何选择最佳模型

**判断标准**:
1. 验证集 AUC 越高越好 (通常 0.78-0.79 已经不错)
2. 训练 loss 持续下降且验证 AUC 上升说明模型在正常学习
3. 如果验证 AUC 停止提升，early stopping 会自动选择最佳 epoch

**查看最佳 epoch**:
```bash
grep "Loading the best model" results/run_YYYYMMDD_HHMMSS/downstream.log
```

---

## 📚 相关文档

- **项目介绍**: 查看 `PROJECT.md` 了解项目背景和技术细节
- **提交说明**: 查看 `TRAINING_SUMMARY.md` 了解训练结果和提交流程
- **原始 README**: 查看 `README.md` 了解原始项目信息

---

## 🆘 获取帮助

如果遇到问题：

1. 查看日志文件中的错误信息
2. 检查数据文件路径是否正确
3. 确认环境依赖是否完整安装
4. 查看 `常见问题` 章节
5. 参考 `PROJECT.md` 了解技术细节

---

**祝你使用愉快！** 🎉

如有任何问题，请查阅相关文档或检查日志文件排查错误。

