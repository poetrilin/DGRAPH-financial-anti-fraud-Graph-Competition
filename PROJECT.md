# TGN-DGraphFin 项目文档

**基于 Temporal Graph Network 的金融反欺诈图神经网络项目**

---

## 📋 目录

- [项目概述](#项目概述)
- [任务说明](#任务说明)
- [数据集说明](#数据集说明)
- [模型结构](#模型结构)
- [技术细节](#技术细节)
- [输入输出](#输入输出)
- [性能指标](#性能指标)
- [目录结构](#目录结构)

---

## 🎯 项目概述

### 项目背景

本项目基于 **DGraph 金融反欺诈图算法挑战赛**，使用 **Temporal Graph Network (TGN)** 模型在 **DGraph-Fin** 数据集上进行金融欺诈检测。

**关键特点**：
- 🌐 **动态时序图建模**: 处理时间演化的图结构数据
- 🔍 **欺诈检测**: 识别金融交易中的欺诈行为
- 📊 **类别不平衡处理**: 自动处理 1:100 的正负样本比例
- 🎓 **自监督预训练**: 使用链接预测任务预训练模型
- 📈 **节点分类**: 下游任务进行欺诈节点识别

### 数据集规模

- **节点数量**: 数百万级用户节点
- **边数量**: 大规模动态交互边
- **时间跨度**: 按天计算的时间戳
- **样本不平衡**: 欺诈用户占比约 1%

---

## 📖 任务说明

### 整体流程

本项目采用**两阶段训练**策略：

```
阶段 1: 自监督预训练 (Link Prediction)
   ↓
阶段 2: 下游节点分类 (Node Classification)
   ↓
生成提交文件
```

### 阶段 1: 自监督预训练

**任务**: 链接预测 (Link Prediction)

**目标**: 预测图中两个节点之间是否存在边

**训练数据**: 
- 正样本: 实际存在的边
- 负样本: 随机采样不存在的边

**评估指标**: 
- AUC (Area Under Curve)
- AP (Average Precision)

**输出**: 
- 预训练模型权重 `tgn-attn-phase1.pth`

**预期性能**:
- Validation AUC: ~0.88
- Test AUC: ~0.89

### 阶段 2: 下游节点分类

**任务**: 节点分类 (Node Classification)

**目标**: 将用户节点分类为正常 (Class 0) 或欺诈 (Class 1)

**训练数据**:
- 训练集: 744,613 个节点 (Class 0: 735,805 | Class 1: 8,808)
- 验证集: 82,734 个节点 (Class 0: 81,774 | Class 1: 960)
- 测试集: 354,578 个节点 (标签未公开)

**数据特点**:
- **极度不平衡**: 正负样本比例约 1:83
- **自动处理**: 使用 `pos_weight` 平衡损失函数

**评估指标**:
- AUC (二分类)
- Macro-F1 (多分类，仅用于对比)

**输出**:
- 提交文件 `*_submission_test.npy`
- 模型检查点

**预期性能**:
- Validation AUC: ~0.784

---

## 📊 数据集说明

### 原始数据格式

**文件**: `phase1_gdata.npz`

**数据结构**:
```python
{
    'x': (N_node, 17),          # 节点特征 (17 维)
    'y': (N_node,),             # 节点标签 (0, 1, 2, 3)
    'edge_index': (N_edge, 2),  # 边索引 (源节点, 目标节点)
    'edge_type': (N_edge,),     # 边类型
    'edge_timestamp': (N_edge,), # 边时间戳 (天)
    'train_mask': (N_train,),   # 训练样本索引
    'valid_mask': (N_val,),     # 验证样本索引
    'test_mask': (N_test,)      # 测试样本索引
}
```

**说明**:
- **节点特征 (x)**: 17 维用户特征向量
- **节点标签 (y)**: 
  - 原始有 4 类 (0, 1, 2, 3)
  - 训练/验证集只使用 0 和 1 (正常/欺诈)
  - 测试集标签为 -100 (未公开)
- **边信息**: 有向边，带时间戳
- **样本划分**: 通过 mask 指定训练/验证/测试集

### 预处理后数据

**目录**: `data/phase1/`

**文件列表**:
1. **图数据 CSV 文件**:
   - `ml_phase1.csv`: 完整图数据 (src, dst, timestamp, idx)
   - `ml_phase1_train.csv`: 训练集边数据
   - `ml_phase1_val.csv`: 验证集边数据
   - `ml_phase1_test.csv`: 测试集边数据
   - `ml_phase1_all_train.csv`: 训练+验证集合并

2. **特征 NPY 文件**:
   - `ml_phase1_node.npy`: 节点特征矩阵 (N_node, 17)
   - `ml_phase1_edge.npy`: 边类型向量 (N_edge,)

### 数据统计

| 数据集 | 节点数 | Class 0 | Class 1 | 不平衡比例 |
|--------|--------|---------|---------|------------|
| 训练集 | 744,613 | 735,805 (98.8%) | 8,808 (1.2%) | 1:83.5 |
| 验证集 | 82,734 | 81,774 (98.8%) | 960 (1.2%) | 1:85.2 |
| 测试集 | 354,578 | ? | ? | ? |

### 标签说明

**实际使用标签**:
- `0`: 正常用户
- `1`: 欺诈用户
- `-100`: 未标记 (仅测试集)

**原始 4 类标签** (0, 1, 2, 3):
- 原始数据集包含 4 类
- 但训练/验证集只使用类别 0 和 1
- 类别 2 和 3 作为背景节点，不直接参与监督学习

---

## 🧠 模型结构

### TGN (Temporal Graph Network)

TGN 是一种专为动态图设计的图神经网络，能够建模节点间的时序交互。

### 核心组件

#### 1. Memory Module (记忆模块)
- **功能**: 存储每个节点的历史状态
- **更新**: 每次交互后更新节点记忆
- **维度**: `memory_dim` (默认 64)

#### 2. Message Function (消息函数)
- **功能**: 计算节点间传递的消息
- **输入**: 源节点、目标节点、边特征、时间戳
- **输出**: 消息向量
- **类型**: MLP (Multi-Layer Perceptron)

#### 3. Message Aggregator (消息聚合器)
- **功能**: 聚合邻居节点的消息
- **类型**: Last (最后一条消息) / Mean (平均)
- **输出**: 聚合后的消息

#### 4. Memory Updater (记忆更新器)
- **功能**: 基于聚合消息更新节点记忆
- **类型**: GRU (Gated Recurrent Unit)
- **更新方式**: 序列更新

#### 5. Embedding Module (嵌入模块)
- **功能**: 生成节点的最终嵌入表示
- **类型**: Graph Attention (图注意力机制)
- **层数**: `n_layer` (默认 1)
- **注意力头数**: `n_heads` (默认 2)

#### 6. Time Encoding (时间编码)
- **功能**: 将时间戳编码为向量
- **方法**: Bochner's Time Encoding
- **维度**: `time_dim` (默认 64)

#### 7. Decoder (解码器)
- **预训练**: MLP + Sigmoid (边预测)
- **下游任务**: MLP + Sigmoid (二分类)
- **输入**: 节点嵌入
- **输出**: 预测概率

### 模型架构图

```
输入: 源节点, 目标节点, 时间戳, 边特征
   ↓
[节点特征嵌入] ← 节点原始特征 (17维)
   ↓
[时间编码] ← 时间戳 → 时间向量 (64维)
   ↓
[记忆检索] ← Memory Module → 历史状态
   ↓
[消息计算] ← Message Function → 消息向量
   ↓
[邻居采样] ← Neighbor Finder → K-hop 邻居
   ↓
[消息聚合] ← Message Aggregator → 聚合消息
   ↓
[记忆更新] ← Memory Updater (GRU) → 新记忆状态
   ↓
[图注意力] ← Graph Attention → 节点嵌入 (64维)
   ↓
[MLP 解码] ← Decoder → 预测输出
   ↓
输出: 预测概率 / 节点嵌入
```

### 关键参数

| 参数 | 说明 | 默认值 | 推荐范围 |
|------|------|--------|----------|
| `node_dim` | 节点嵌入维度 | 64 | 32-128 |
| `time_dim` | 时间编码维度 | 64 | 32-128 |
| `message_dim` | 消息维度 | 64 | 32-128 |
| `memory_dim` | 记忆维度 | 64 | 32-128 |
| `n_layer` | GNN 层数 | 1 | 1-3 |
| `n_heads` | 注意力头数 | 2 | 1-4 |
| `n_degree` | 邻居采样数 | 10 | 5-20 |
| `drop_out` | Dropout 比例 | 0.1 | 0.1-0.3 |

### 无记忆模式 (No Memory)

项目默认使用**无记忆模式** (`--use_memory` 未启用):
- 不使用 Memory Module
- 直接基于邻居节点计算嵌入
- 训练更快，显存占用更少
- 性能略低于记忆模式

**性能对比**:
- TGN-no-mem (本项目): Val AUC ~0.784
- TGN-mem: Val AUC ~0.79-0.80 (需要更多资源)

---

## 🔬 技术细节

### 1. 邻居采样策略

**方法**: Temporal Neighbor Sampling
- 根据时间戳采样历史邻居
- 采样数量: `n_degree` (默认 10)
- 采样范围: 指定时间戳之前的所有邻居
- 采样方式: 最近的 K 个邻居

### 2. 类别不平衡处理

**问题**: 正负样本比例 1:83.5

**解决方案**:
```python
pos_weight = neg_count / pos_count = 735805 / 8808 ≈ 83.54
```

**损失函数**:
```python
BCEWithLogitsLoss(pos_weight=pos_weight)
```

**效果**: 
- 平衡正负样本的损失贡献
- 避免模型退化为"全判负"
- 提升正类召回率

### 3. Early Stopping

**策略**: 基于验证集性能
- 监控指标: Validation AUC
- Patience: 5 个 epoch
- 触发条件: 连续 5 个 epoch 无提升

**选择模型**: 
- 保存每个 epoch 的检查点
- 加载验证集 AUC 最高的 epoch
- 用于最终测试和提交

### 4. 训练技巧

**预训练**:
- 批量大小: 2048 (较大)
- 学习率: 0.001 (较大)
- Epoch: 20
- Optimizer: Adam

**下游任务**:
- 批量大小: 1024 (较小，更精细)
- 学习率: 0.0001 (较小，微调)
- Epoch: 20 (通常 early stop 在 15-18)
- Optimizer: Adam
- 正类权重: 自动计算

---

## 📥 输入输出

### 输入

#### 1. 预训练阶段

**必需文件**:
- `data/phase1/ml_phase1.csv`: 完整图数据
- `data/phase1/ml_phase1_node.npy`: 节点特征
- `data/phase1/ml_phase1_edge.npy`: 边特征

**数据格式**:
```python
# CSV 列
src: int       # 源节点 ID
dst: int       # 目标节点 ID
timestamp: int # 时间戳 (天)
idx: int       # 边索引

# NPY 数组
node_features: (N_node, 17)
edge_features: (N_edge,)
```

#### 2. 下游任务阶段

**必需文件**:
- `data/phase1/ml_phase1_train.csv`: 训练集
- `data/phase1/ml_phase1_val.csv`: 验证集
- `data/phase1/ml_phase1_test.csv`: 测试集
- `data/phase1/ml_phase1_node.npy`: 节点特征
- `data/phase1/ml_phase1_edge.npy`: 边特征
- `saved_models/tgn-attn-phase1.pth`: 预训练模型 (可选)

**CSV 额外列**:
```python
label: int  # 节点标签 (0, 1, -100)
```

### 输出

#### 1. 预训练阶段输出

**模型文件**:
```
saved_models/
└── tgn-attn-phase1.pth  # 最佳预训练模型 (~50 MB)
```

**性能指标** (终端输出):
```
Validation AUC: 0.8818
Validation AP: 0.9081
Test AUC: 0.8890
Test AP: 0.9081
```

#### 2. 下游任务阶段输出

**模型检查点**:
```
saved_checkpoints/
├── tgn-attn-phase1-0.pth              # Epoch 0 TGN 模型
├── tgn-attn-phase1-0-node-classification.pth  # Epoch 0 Decoder
├── tgn-attn-phase1-1.pth              # Epoch 1 TGN 模型
├── tgn-attn-phase1-1-node-classification.pth  # Epoch 1 Decoder
...
├── tgn-attn-phase1-18.pth             # 最佳 Epoch
└── tgn-attn-phase1-18-node-classification.pth # 最佳 Decoder
```

**提交文件**:
```
results/
└── tgn-attn_node_classification_submission_test.npy
```

**提交文件格式**:
```python
shape: (354578, 2)
dtype: float32
content: [[prob_class0, prob_class1], ...]

# 示例
array([[0.2781, 0.7219],  # 72.19% 概率为欺诈
       [0.3695, 0.6305],  # 63.05% 概率为欺诈
       [0.5926, 0.4074],  # 40.74% 概率为欺诈
       ...], dtype=float32)
```

**性能指标** (日志输出):
```
Best Validation AUC: 0.7840
Test AUC: 0.5 (本地无法评估)
Best Epoch: 18
```

#### 3. 运行脚本输出

使用 `run_tgn.sh` 运行时：
```
results/run_20251112_171323/
├── pretrain.log           # 预训练完整日志
├── downstream.log         # 下游任务完整日志
├── preprocess.log         # 数据预处理日志
├── params.txt             # 运行参数记录
└── RESULTS_SUMMARY.txt    # 结果摘要
```

**结果摘要示例**:
```
================================================================================
TGN-DGraphFin 运行结果摘要
================================================================================
运行时间: 2025年11月12日 17:18:00
GPU: 7
训练轮数: 20 epochs (预训练) / 20 epochs (下游任务)

================================================================================
一、预训练阶段 (Self-Supervised Learning - Link Prediction)
================================================================================
INFO:root:val auc: 0.8817943933146575
INFO:root:Test statistics: Old nodes -- auc: 0.8889987420888026

================================================================================
二、下游任务阶段 (Node Classification)
================================================================================
INFO:root:Run 0, Best val auc: 0.7840181348391093
INFO:root:Final val auc: 0.7840181348391093 ± 0.0
```

---

## 📈 性能指标

### 评估指标说明

#### 1. AUC (Area Under Curve)
- **定义**: ROC 曲线下面积
- **范围**: 0.5 (随机) ~ 1.0 (完美)
- **解释**: 
  - 0.5: 随机猜测
  - 0.7-0.8: 良好
  - 0.8-0.9: 优秀
  - 0.9+: 极佳

#### 2. AP (Average Precision)
- **定义**: Precision-Recall 曲线下面积
- **范围**: 0 ~ 1.0
- **特点**: 对正类更敏感，适合不平衡数据

#### 3. Macro-F1
- **定义**: 各类别 F1 分数的算术平均
- **计算**: (F1_class0 + F1_class1) / 2
- **特点**: 平等对待每个类别，适合多分类

### 预期性能

| 阶段 | 数据集 | AUC | AP | 说明 |
|------|--------|-----|-----|------|
| 预训练 | Validation | 0.88 | 0.91 | 链接预测 |
| 预训练 | Test | 0.89 | 0.91 | 链接预测 |
| 下游任务 | Validation | 0.784 | - | 节点分类 |
| 下游任务 | Test | ? | - | 需提交获取 |

### 性能影响因素

1. **pos_weight**: 权重 83 左右较好，可调整到 20-100 之间
2. **学习率**: 预训练 0.001，下游任务 0.0001
3. **批量大小**: 显存允许的情况下越大越好
4. **嵌入维度**: 64 是性能和效率的平衡点
5. **层数**: 1 层足够，2-3 层可能提升但训练慢

---

## 📁 目录结构

```
TGN-DGraphFin/
├── data/                       # 数据目录
│   └── phase1/
│       ├── phase1.npz          # 原始数据文件
│       ├── ml_phase1.csv       # 预处理后的图数据
│       ├── ml_phase1_train.csv # 训练集
│       ├── ml_phase1_val.csv   # 验证集
│       ├── ml_phase1_test.csv  # 测试集
│       ├── ml_phase1_node.npy  # 节点特征
│       └── ml_phase1_edge.npy  # 边特征
│
├── model/                      # 模型定义
│   ├── tgn.py                  # TGN 主模型
│   ├── time_encoding.py        # 时间编码
│   └── temporal_attention.py   # 时序注意力
│
├── modules/                    # 模型组件
│   ├── embedding_module.py     # 嵌入模块
│   ├── memory.py               # 记忆模块
│   ├── message_function.py     # 消息函数
│   ├── message_aggregator.py   # 消息聚合器
│   └── memory_updater.py       # 记忆更新器
│
├── utils/                      # 工具函数
│   ├── data_processing.py      # 数据加载
│   ├── preprocess_dgraphfin.py # 数据预处理
│   └── utils.py                # 通用工具
│
├── evaluation/                 # 评估函数
│   └── evaluation.py           # 评估和预测
│
├── saved_models/               # 预训练模型
│   └── tgn-attn-phase1.pth
│
├── saved_checkpoints/          # 训练检查点
│   ├── tgn-attn-phase1-0.pth
│   ├── tgn-attn-phase1-1.pth
│   └── ...
│
├── results/                    # 训练结果
│   ├── run_YYYYMMDD_HHMMSS/    # 运行记录
│   │   ├── pretrain.log
│   │   ├── downstream.log
│   │   └── RESULTS_SUMMARY.txt
│   └── *.npy                   # 提交文件
│
├── train_self_supervised.py    # 预训练脚本
├── train_supervised.py         # 下游任务脚本
├── run_tgn.sh                  # 运行脚本
├── requirements.txt            # 依赖列表
├── TUTORIAL.md                 # 使用教程
├── PROJECT.md                  # 项目文档 (本文件)
├── TRAINING_SUMMARY.md         # 训练总结
└── README.md                   # 原始说明
```

---

## 🔗 参考资料

### 论文

1. **TGN**: Rossi, E., Chamberlain, B., Frasca, F., Eynard, D., Monti, F., & Bronstein, M. (2020). Temporal Graph Networks for Deep Learning on Dynamic Graphs. *ICML 2020 Workshop*.
   - 论文链接: https://arxiv.org/pdf/2006.10637.pdf

2. **DGraph-Fin**: Wang, Y., et al. (2022). DGraph: A Large-Scale Financial Dataset for Graph Anomaly Detection. *NeurIPS 2022 Datasets and Benchmarks*.
   - 数据集主页: https://dgraph.xinye.com/dataset

### 相关链接

- **DGraph 竞赛平台**: https://dgraph.xinye.com/
- **排行榜**: https://dgraph.xinye.com/leaderboards/dgraphfin
- **PyTorch 文档**: https://pytorch.org/docs/1.13/
- **原始代码仓库**: (如果有的话)

---

## 📝 开发日志

### 版本历史

**v1.0.0** (2025-11-12)
- ✅ 完成数据预处理脚本
- ✅ 实现 TGN 模型（无记忆模式）
- ✅ 完成自监督预训练流程
- ✅ 完成下游节点分类流程
- ✅ 添加类别不平衡处理
- ✅ 添加提交文件生成功能
- ✅ 创建自动化运行脚本
- ✅ 达成验证集 AUC 0.784

### 已知问题

1. **测试集 AUC 显示 0.5**: 正常现象，测试集标签未公开
2. **显存占用较高**: 可通过减小批量大小或嵌入维度优化
3. **训练时间较长**: 20 epoch 预训练约 15 分钟，可减少 epoch 数

### 未来改进

1. 支持更多图注意力机制 (GAT, GATv2)
2. 添加模型集成 (Ensemble)
3. 实现增量学习
4. 支持分布式训练
5. 添加可视化工具

---

## 💡 使用建议

1. **首次使用**: 
   - 按照 `TUTORIAL.md` 完整运行一次流程
   - 理解每个阶段的输入输出
   - 查看日志文件了解训练过程

2. **超参数调优**:
   - 从默认参数开始
   - 优先调整 `pos_weight` 和学习率
   - 使用验证集 AUC 作为选择标准

3. **资源优化**:
   - 显存不足时减小批量大小和维度
   - 时间有限时减少 epoch 数
   - 多次运行时使用 `--n_runs` 参数

4. **结果提交**:
   - 生成多个提交文件对比
   - 选择验证集 AUC 最高的提交
   - 记录超参数和性能指标

---

## 📧 联系方式

如有问题或建议，请：
- 查看 `TUTORIAL.md` 的常见问题章节
- 检查日志文件排查错误
- 参考原始论文和文档

---

**项目完成时间**: 2025-11-12  
**最佳验证集 AUC**: 0.7840  
**模型类型**: TGN (No Memory)  
**数据集**: DGraph-Fin Phase 1

---

**祝你使用愉快！** 🚀

如需了解详细使用方法，请参阅 `TUTORIAL.md` 文档。

