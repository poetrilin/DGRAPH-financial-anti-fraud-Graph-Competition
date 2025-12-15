#!/bin/bash

# TGN-DGraphFin 高级运行脚本
# 使用方法: bash run_tgn_advanced.sh [选项]
# 选项:
#   -t, --task: 任务类型 (preprocess, pretrain, downstream, all)
#   -g, --gpu: GPU ID (默认: 0)
#   -m, --memory: 是否使用内存 (true/false, 默认: false)
#   -b, --batch-size: 批量大小 (预训练默认: 2048, 下游默认: 1024)
#   -e, --epochs: 训练轮数 (预训练默认: 20, 下游默认: 20)
#   -l, --lr: 学习率 (预训练默认: 0.001, 下游默认: 0.0001)
#   -r, --runs: 运行次数 (默认: 1)
#   -d, --dim: 嵌入维度 (默认: 64)
#   -o, --output: 输出目录 (默认: ./results)
#   -h, --help: 显示帮助信息

# 默认参数
TASK="all"
GPU=7
USE_MEMORY=false
BATCH_SIZE_PRETRAIN=2048
BATCH_SIZE_DOWNSTREAM=1024
EPOCHS_PRETRAIN=20
EPOCHS_DOWNSTREAM=20
LR_PRETRAIN=0.001
LR_DOWNSTREAM=0.0001
RUNS=1
DIM=64
OUTPUT_DIR="./results"

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 打印带颜色的消息
print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_debug() {
    echo -e "${BLUE}[DEBUG]${NC} $1"
}

# 显示帮助信息
show_help() {
    echo "TGN-DGraphFin 高级运行脚本"
    echo ""
    echo "使用方法: bash run_tgn_advanced.sh [选项]"
    echo ""
    echo "选项:"
    echo "  -t, --task TASK          任务类型 (preprocess, pretrain, downstream, all)"
    echo "  -g, --gpu GPU            GPU ID (默认: 0)"
    echo "  -m, --memory             是否使用内存 (true/false, 默认: false)"
    echo "  -b, --batch-size SIZE    批量大小 (预训练默认: 2048, 下游默认: 1024)"
    echo "  -e, --epochs EPOCHS      训练轮数 (预训练默认: 10, 下游默认: 20)"
    echo "  -l, --lr LR              学习率 (预训练默认: 0.001, 下游默认: 0.0001)"
    echo "  -r, --runs RUNS          运行次数 (默认: 1)"
    echo "  -d, --dim DIM            嵌入维度 (默认: 64)"
    echo "  -o, --output DIR         输出目录 (默认: ./results)"
    echo "  -h, --help               显示帮助信息"
    echo ""
    echo "示例:"
    echo "  bash run_tgn_advanced.sh -t all -g 0 -m false -r 5"
    echo "  bash run_tgn_advanced.sh --task pretrain --gpu 1 --memory true --batch-size 1024"
}

# 解析命令行参数
parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            -t|--task)
                TASK="$2"
                shift 2
                ;;
            -g|--gpu)
                GPU="$2"
                shift 2
                ;;
            -m|--memory)
                USE_MEMORY="$2"
                shift 2
                ;;
            -b|--batch-size)
                BATCH_SIZE_PRETRAIN="$2"
                BATCH_SIZE_DOWNSTREAM="$2"
                shift 2
                ;;
            -e|--epochs)
                EPOCHS_PRETRAIN="$2"
                EPOCHS_DOWNSTREAM="$2"
                shift 2
                ;;
            -l|--lr)
                LR_PRETRAIN="$2"
                LR_DOWNSTREAM="$2"
                shift 2
                ;;
            -r|--runs)
                RUNS="$2"
                shift 2
                ;;
            -d|--dim)
                DIM="$2"
                shift 2
                ;;
            -o|--output)
                OUTPUT_DIR="$2"
                shift 2
                ;;
            -h|--help)
                show_help
                exit 0
                ;;
            *)
                print_error "未知选项: $1"
                show_help
                exit 1
                ;;
        esac
    done
}

# 检查数据目录是否存在
check_data() {
    DATA_DIR="/home/lzc/code/GTN/graph-master/data/phase2"
    if [ ! -d "$DATA_DIR" ]; then
        print_error "数据目录 $DATA_DIR 不存在，请先下载并放置 Phase2 数据集"
        exit 1
    fi
    
    # 检查phase2.npz文件是否存在
    if [ ! -f "$DATA_DIR/phase2.npz" ]; then
        print_error "数据文件 $DATA_DIR/phase2.npz 不存在，请先运行数据转换脚本"
        exit 1
    fi
    
    print_info "数据文件 $DATA_DIR/phase2.npz 存在，可以开始训练"
}

# 创建输出目录
create_output_dir() {
    if [ ! -d "$OUTPUT_DIR" ]; then
        mkdir -p "$OUTPUT_DIR"
        print_info "创建输出目录: $OUTPUT_DIR"
    fi
    
    # 创建带时间戳的子目录
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    OUTPUT_SUBDIR="$OUTPUT_DIR/run_$TIMESTAMP"
    mkdir -p "$OUTPUT_SUBDIR"
    # 转换为绝对路径
    OUTPUT_SUBDIR=$(cd "$OUTPUT_SUBDIR" && pwd)
    print_info "创建输出子目录: $OUTPUT_SUBDIR"
}

# 数据预处理
run_preprocess() {
    print_info "开始数据预处理..."
    cd utils/
    python3 preprocess_dgraphfin.py --data phase2 2>&1 | tee "$OUTPUT_SUBDIR/preprocess.log"
    local status=${PIPESTATUS[0]}
    cd ..
    if [ $status -eq 0 ]; then
        print_info "数据预处理完成"
    else
        print_error "数据预处理失败，请查看日志: $OUTPUT_SUBDIR/preprocess.log"
        exit 1
    fi
}

# 预训练
run_pretrain() {
    print_info "开始预训练..."
    cd scripts/
    
    # 创建自定义预训练脚本
    CUSTOM_PRETRAIN_SCRIPT="custom_pretrain.sh"
    cat > $CUSTOM_PRETRAIN_SCRIPT << EOF
cd "\$(dirname \$0)"

python3 ../train_self_supervised.py \\
-d phase2 \\
--n_degree 10 \\
--bs $BATCH_SIZE_PRETRAIN \\
--n_epoch $EPOCHS_PRETRAIN \\
--n_layer 1 \\
--lr $LR_PRETRAIN \\
--prefix tgn-attn \\
--n_runs $RUNS \\
--drop_out 0.1 \\
--gpu $GPU \\
--node_dim $DIM \\
--time_dim $DIM \\
--message_dim $DIM \\
--memory_dim $DIM \\
EOF

    # 添加内存选项
    if [ "$USE_MEMORY" = true ]; then
        echo "--use_memory" >> $CUSTOM_PRETRAIN_SCRIPT
        print_warning "使用内存模式进行预训练"
    else
        print_info "使用无内存模式进行预训练"
    fi
    
    # 运行脚本并记录日志
    bash $CUSTOM_PRETRAIN_SCRIPT 2>&1 | tee "$OUTPUT_SUBDIR/pretrain.log"
    local status=${PIPESTATUS[0]}
    
    # 清理临时脚本
    rm -f $CUSTOM_PRETRAIN_SCRIPT
    cd ..
    
    if [ $status -eq 0 ]; then
        print_info "预训练完成"
    else
        print_error "预训练失败，请查看日志: $OUTPUT_SUBDIR/pretrain.log"
        exit 1
    fi
}

# 下游任务
run_downstream() {
    print_info "开始下游任务..."
    cd scripts/
    
    # 创建自定义下游任务脚本
    CUSTOM_DOWNSTREAM_SCRIPT="custom_downstream.sh"
    cat > $CUSTOM_DOWNSTREAM_SCRIPT << EOF
cd "\$(dirname \$0)"

python3 ../train_supervised.py \\
-d phase2 \\
--n_degree 10 \\
--bs $BATCH_SIZE_DOWNSTREAM \\
--n_epoch $EPOCHS_DOWNSTREAM \\
--n_layer 1 \\
--lr $LR_DOWNSTREAM \\
--prefix tgn-attn \\
--n_runs $RUNS \\
--drop_out 0.1 \\
--gpu $GPU \\
--node_dim $DIM \\
--time_dim $DIM \\
--message_dim $DIM \\
--memory_dim $DIM \\
--num_classes 4 \\
--early_stop_metric macro_f1 \\
EOF

    # 添加内存选项
    if [ "$USE_MEMORY" = true ]; then
        echo "--use_memory" >> $CUSTOM_DOWNSTREAM_SCRIPT
        print_warning "使用内存模式运行下游任务"
    else
        print_info "使用无内存模式运行下游任务"
    fi
    
    # 运行脚本并记录日志
    bash $CUSTOM_DOWNSTREAM_SCRIPT 2>&1 | tee "$OUTPUT_SUBDIR/downstream.log"
    local status=${PIPESTATUS[0]}
    
    # 清理临时脚本
    rm -f $CUSTOM_DOWNSTREAM_SCRIPT
    cd ..
    
    if [ $status -eq 0 ]; then
        print_info "下游任务完成"
    else
        print_error "下游任务失败，请查看日志: $OUTPUT_SUBDIR/downstream.log"
        exit 1
    fi
}

# 保存运行参数
save_params() {
    cat > "$OUTPUT_SUBDIR/params.txt" << EOF
任务类型: $TASK
GPU ID: $GPU
使用内存: $USE_MEMORY
预训练批量大小: $BATCH_SIZE_PRETRAIN
下游任务批量大小: $BATCH_SIZE_DOWNSTREAM
预训练轮数: $EPOCHS_PRETRAIN
下游任务轮数: $EPOCHS_DOWNSTREAM
预训练学习率: $LR_PRETRAIN
下游任务学习率: $LR_DOWNSTREAM
运行次数: $RUNS
嵌入维度: $DIM
输出目录: $OUTPUT_DIR
EOF
    print_info "运行参数已保存到: $OUTPUT_SUBDIR/params.txt"
}

# 提取并保存最终结果
extract_results() {
    print_info "提取最终结果..."
    # 
    # 创建结果摘要文件
    cat > "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt" << 'SUMMARY_EOF'
================================================================================
TGN-DGraphFin 运行结果摘要
================================================================================
SUMMARY_EOF
    
    echo "运行时间: $(date '+%Y年%m月%d日 %H:%M:%S')" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
    echo "GPU: $GPU" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
    echo "训练轮数: $EPOCHS_PRETRAIN epochs (预训练) / $EPOCHS_DOWNSTREAM epochs (下游任务)" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
    echo "" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
    
    # 提取预训练结果
    if [ -f "$OUTPUT_SUBDIR/pretrain.log" ] && [ -s "$OUTPUT_SUBDIR/pretrain.log" ]; then
        echo "================================================================================
一、预训练阶段 (Self-Supervised Learning - Link Prediction)
================================================================================" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
        
        # 提取验证集结果
        grep "val auc:" "$OUTPUT_SUBDIR/pretrain.log" | tail -1 >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
        grep "val ap:" "$OUTPUT_SUBDIR/pretrain.log" | tail -1 >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
        
        # 提取测试集结果
        grep "Test statistics:" "$OUTPUT_SUBDIR/pretrain.log" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
        echo "" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
    fi
    
    # 提取下游任务结果
    if [ -f "$OUTPUT_SUBDIR/downstream.log" ] && [ -s "$OUTPUT_SUBDIR/downstream.log" ]; then
        echo "================================================================================
二、下游任务阶段 (Node Classification)
================================================================================" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
        
        # 提取最佳结果
        # 兼容二分类与四分类日志
        if grep -q "Best val macro_f1:" "$OUTPUT_SUBDIR/downstream.log"; then
            grep "Best val macro_f1:" "$OUTPUT_SUBDIR/downstream.log" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
            grep "Final.*macro_f1:" "$OUTPUT_SUBDIR/downstream.log" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
        else
            grep "Best val auc:" "$OUTPUT_SUBDIR/downstream.log" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
            grep "Final.*auc:" "$OUTPUT_SUBDIR/downstream.log" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
        fi
        echo "" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
    fi
    
    # 添加日志文件位置
    echo "================================================================================
三、详细日志文件
================================================================================" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
    echo "- 预训练日志: $OUTPUT_SUBDIR/pretrain.log" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
    echo "- 下游任务日志: $OUTPUT_SUBDIR/downstream.log" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
    echo "- 参数配置: $OUTPUT_SUBDIR/params.txt" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
    echo "" >> "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
    
    print_info "结果摘要已保存到: $OUTPUT_SUBDIR/RESULTS_SUMMARY.txt"
    
    # 显示摘要到终端
    echo ""
    print_info "============ 最终结果摘要 ============"
    cat "$OUTPUT_SUBDIR/RESULTS_SUMMARY.txt" | grep -E "(val auc|val ap|Test statistics|Best val|Final)" || echo "未找到结果指标"
    echo ""
}

# 主函数
main() {
    # 解析命令行参数
    parse_args "$@"
    
    print_info "TGN-DGraphFin 高级运行脚本启动"
    print_info "任务: $TASK"
    print_info "GPU: $GPU"
    print_info "使用内存: $USE_MEMORY"
    print_info "预训练批量大小: $BATCH_SIZE_PRETRAIN"
    print_info "下游任务批量大小: $BATCH_SIZE_DOWNSTREAM"
    print_info "预训练轮数: $EPOCHS_PRETRAIN"
    print_info "下游任务轮数: $EPOCHS_DOWNSTREAM"
    print_info "预训练学习率: $LR_PRETRAIN"
    print_info "下游任务学习率: $LR_DOWNSTREAM"
    print_info "运行次数: $RUNS"
    print_info "嵌入维度: $DIM"
    print_info "输出目录: $OUTPUT_DIR"
    
    # 检查数据
    check_data
    
    # 创建输出目录
    create_output_dir
    
    # 保存运行参数
    save_params
    
    # 根据任务执行相应步骤
    case $TASK in
        "preprocess")
            run_preprocess
            ;;
        "pretrain")
            run_pretrain
            ;;
        "downstream")
            run_downstream
            ;;
        "all")
            print_info "运行完整流程..."
            run_preprocess
            run_pretrain
            run_downstream
            print_info "完整流程执行完成"
            ;;
        *)
            print_error "未知任务: $TASK"
            print_info "可用选项: preprocess, pretrain, downstream, all"
            exit 1
            ;;
    esac
    
    # 提取并保存最终结果
    extract_results
    
    print_info "所有任务完成，结果保存在: $OUTPUT_SUBDIR"
}

# 运行主函数
main "$@"
