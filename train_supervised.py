import math
import logging
import time
import sys
import random
import argparse
import pickle
from pathlib import Path

import torch
import numpy as np

from model.tgn import TGN
from utils.utils import EarlyStopMonitor, get_neighbor_finder, MLP
from utils.data_processing import compute_time_statistics, get_data_node_classification
from evaluation.evaluation import eval_node_classification, eval_node_classification_multi, predict_node_probabilities_binary

from sklearn.metrics import average_precision_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm
import random
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# random.seed(0)
# np.random.seed(0)
# torch.manual_seed(0)

def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

### Argument and global variables
parser = argparse.ArgumentParser('TGN node classification training')
parser.add_argument('-d', '--data', type=str, help='Dataset name (eg. wikipedia or reddit)',
                    default='wikipedia')
parser.add_argument('--bs', type=int, default=100, help='Batch_size')
parser.add_argument('--prefix', type=str, default='', help='Prefix to name the checkpoints')
parser.add_argument('--n_degree', type=int, default=10, help='Number of neighbors to sample')
parser.add_argument('--n_head', type=int, default=2, help='Number of heads used in attention layer')
parser.add_argument('--n_epoch', type=int, default=10, help='Number of epochs')
parser.add_argument('--n_layer', type=int, default=1, help='Number of network layers')
parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
parser.add_argument('--patience', type=int, default=5, help='Patience for early stopping')
parser.add_argument('--n_runs', type=int, default=1, help='Number of runs')
parser.add_argument('--drop_out', type=float, default=0.1, help='Dropout probability')
parser.add_argument('--gpu', type=int, default=0, help='Idx for the gpu to use')
parser.add_argument('--node_dim', type=int, default=100, help='Dimensions of the node embedding')
parser.add_argument('--time_dim', type=int, default=100, help='Dimensions of the time embedding')
parser.add_argument('--backprop_every', type=int, default=1, help='Every how many batches to '
                                                                  'backprop')
parser.add_argument('--use_memory', action='store_true',
                    help='Whether to augment the model with a node memory')
parser.add_argument('--embedding_module', type=str, default="graph_attention", choices=[
    "graph_attention", "graph_sum", "identity", "time"], help='Type of embedding module')
parser.add_argument('--message_function', type=str, default="identity", choices=[
    "mlp", "identity"], help='Type of message function')
parser.add_argument('--aggregator', type=str, default="last", help='Type of message '
                                                                   'aggregator')
parser.add_argument('--memory_update_at_end', action='store_true',
                    help='Whether to update memory at the end or at the start of the batch')
parser.add_argument('--message_dim', type=int, default=100, help='Dimensions of the messages')
parser.add_argument('--memory_dim', type=int, default=172, help='Dimensions of the memory for '
                                                                'each user')
parser.add_argument('--different_new_nodes', action='store_true',
                    help='Whether to use disjoint set of new nodes for train and val')
parser.add_argument('--uniform', action='store_true',
                    help='take uniform sampling from temporal neighbors')
parser.add_argument('--randomize_features', action='store_true',
                    help='Whether to randomize node features')
parser.add_argument('--use_destination_embedding_in_message', action='store_true',
                    help='Whether to use the embedding of the destination node as part of the message')
parser.add_argument('--use_source_embedding_in_message', action='store_true',
                    help='Whether to use the embedding of the source node as part of the message')
parser.add_argument('--n_neg', type=int, default=1)
parser.add_argument('--use_validation', action='store_true',
                    help='Whether to use a validation set')
parser.add_argument('--new_node', action='store_true', help='model new node')
parser.add_argument('--seed', type=int, default=0, help='Seed for all')
# parser.add_argument('--node_dim', type=int, default=100, help='Dimensions of the node embedding')
parser.add_argument('--edge_dim', type=int, default=64, help='Dimensions of the node embedding')
parser.add_argument('--pos_weight', type=float, default=None,
                    help='(binary only) positive class weight; if omitted and自动检测到二分类时可结合 --auto_pos_weight 自动计算')
parser.add_argument('--auto_pos_weight', action='store_true',
                    help='在二分类场景下根据标签分布自动计算正类权重')
parser.add_argument('--num_classes', type=int, default=4, help='Number of classes (e.g., 4 for phase1)')
parser.add_argument('--early_stop_metric', type=str, default='macro_f1', choices=['auc', 'macro_f1'], help='Early stop metric')
parser.add_argument('--no_norm', action='store_true', help='Whether to use LayerNorm in MergeLayer')
parser.add_argument('--generate_submission', action='store_true',
                    help='生成竞赛提交文件（npy格式，shape为(N,2)）')
parser.add_argument('--submission_path', type=str, default=None,
                    help='提交文件保存路径，默认保存到results/{run_id}/submission_test.npy')

try:
    args = parser.parse_args()
except:
    parser.print_help()
    sys.exit(0)

set_seed(args.seed)

BATCH_SIZE = args.bs
NUM_NEIGHBORS = args.n_degree
NUM_NEG = 1
NUM_EPOCH = args.n_epoch
NUM_HEADS = args.n_head
DROP_OUT = args.drop_out
GPU = args.gpu
UNIFORM = args.uniform
NEW_NODE = args.new_node
SEQ_LEN = NUM_NEIGHBORS
DATA = args.data
NUM_LAYER = args.n_layer
LEARNING_RATE = args.lr
NODE_LAYER = 1
NODE_DIM = args.node_dim
TIME_DIM = args.time_dim
USE_MEMORY = args.use_memory
MESSAGE_DIM = args.message_dim
MEMORY_DIM = args.memory_dim

Path("./saved_models/").mkdir(parents=True, exist_ok=True)
Path("./saved_checkpoints/").mkdir(parents=True, exist_ok=True)
MODEL_SAVE_PATH = f'./saved_models/{args.prefix}-{args.data}' + '\
  node-classification.pth'
get_checkpoint_path = lambda \
        epoch: f'./saved_checkpoints/{args.prefix}-{args.data}-{epoch}-node-classification.pth'

### set up logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger()
logger.setLevel(logging.DEBUG)
Path("log/").mkdir(parents=True, exist_ok=True)
fh = logging.FileHandler('log/{}.log'.format(str(time.time())))
fh.setLevel(logging.DEBUG)
ch = logging.StreamHandler()
ch.setLevel(logging.WARN)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
fh.setFormatter(formatter)
ch.setFormatter(formatter)
logger.addHandler(fh)
logger.addHandler(ch)
logger.info(args)

full_data, node_features, edge_type, train_data, val_data, test_data = \
    get_data_node_classification(DATA, use_validation=args.use_validation)

# Inspect label distribution (ignore unlabeled节点 <0)
train_labels_all = train_data.labels
train_labels_all = train_labels_all[train_labels_all >= 0]
unique_train_labels = np.unique(train_labels_all)
is_binary_dataset = len(unique_train_labels) <= 2 and len(unique_train_labels) > 0
effective_num_classes = args.num_classes
positive_label = None
pos_weight_value = args.pos_weight
if is_binary_dataset:
    if args.num_classes != 1:
        logger.warning(f'Detected binary标签 {unique_train_labels.tolist()}，自动将 num_classes 从 {args.num_classes} '
                       f'调整为 1 以使用 BCEWithLogitsLoss。')
        effective_num_classes = 1
    positive_label = float(np.max(unique_train_labels))
    pos_count = float((train_labels_all == positive_label).sum())
    neg_count = float(len(train_labels_all) - pos_count)
    if pos_count <= 0:
        logger.warning('训练集中未找到正类标签，将禁用正类权重。')
        pos_count = 1.0
    if args.auto_pos_weight or pos_weight_value is None:
        pos_weight_value = neg_count / pos_count if pos_count > 0 else 1.0
        logger.info(f'Auto pos_weight={pos_weight_value:.4f} (neg={neg_count}, pos={pos_count}).')
    else:
        logger.info(f'使用用户指定的 pos_weight={pos_weight_value}。')
else:
    effective_num_classes = args.num_classes

if effective_num_classes == 1 and positive_label is None:
    positive_label = 1.0

max_idx = max(full_data.unique_nodes)

train_ngh_finder = get_neighbor_finder(full_data, uniform=UNIFORM, max_node_idx=max_idx)  # train_data

# Set device
device_string = 'cuda:{}'.format(GPU) if torch.cuda.is_available() else 'cpu'
device = torch.device(device_string)

# Compute time statistics
mean_time_shift_src, std_time_shift_src, mean_time_shift_dst, std_time_shift_dst = \
    compute_time_statistics(full_data.sources, full_data.destinations, full_data.timestamps)

final_val_aucs = []
final_test_aucs = []

for i in range(args.n_runs):
    results_path = "results/{}_node_classification_{}.pkl".format(args.prefix,
                                                                  i) if i > 0 else "results/{}_node_classification.pkl".format(
        args.prefix)
    Path("results/").mkdir(parents=True, exist_ok=True)
    logger.info('-'*50)
    logger.info(f'Run {i}:')
    set_seed(i)

    # Initialize Model
    tgn = TGN(neighbor_finder=train_ngh_finder, node_features=node_features, node_dim=args.node_dim, edge_dim=args.edge_dim,
              edge_type=edge_type, device=device,
              n_layers=NUM_LAYER,
              n_heads=NUM_HEADS, dropout=DROP_OUT, use_memory=USE_MEMORY,
              message_dimension=MESSAGE_DIM, memory_dimension=MEMORY_DIM,
              memory_update_at_start=not args.memory_update_at_end,
              embedding_module_type=args.embedding_module,
              message_function=args.message_function,
              aggregator_type=args.aggregator, n_neighbors=NUM_NEIGHBORS,
              mean_time_shift_src=mean_time_shift_src, std_time_shift_src=std_time_shift_src,
              mean_time_shift_dst=mean_time_shift_dst, std_time_shift_dst=std_time_shift_dst,
              use_destination_embedding_in_message=args.use_destination_embedding_in_message,
              use_source_embedding_in_message=args.use_source_embedding_in_message, use_norm=(not args.no_norm))

    print(sum(p.numel() for p in tgn.parameters()))
    tgn = tgn.to(device)

    num_instance = len(train_data.sources)
    num_batch = math.ceil(num_instance / BATCH_SIZE)

    logger.debug('Num of training instances: {}'.format(num_instance))
    logger.debug('Num of batches per epoch: {}'.format(num_batch))

    logger.info('Loading saved TGN model')
    model_path = f'./saved_models/{args.prefix}-{DATA}.pth'
    try:
        tgn.load_state_dict(torch.load(model_path))
        tgn.eval()
        logger.info('TGN models loaded')
    except Exception as e:
        logger.warning(f'Failed to load pre-trained TGN from {model_path}: {e}. Proceeding without preload.')
    logger.info('Start training node classification task')

    decoder_out_dim = effective_num_classes if effective_num_classes > 1 else 1
    decoder = MLP(args.node_dim, drop=DROP_OUT, out_dim=decoder_out_dim) # node_features.shape[1]
    decoder_optimizer = torch.optim.Adam(decoder.parameters(), lr=args.lr)
    decoder = decoder.to(device)
    if effective_num_classes == 1:
        pos_weight_tensor = torch.tensor([pos_weight_value], device=device) if pos_weight_value is not None else None
        decoder_loss_criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    else:
        decoder_loss_criterion = torch.nn.CrossEntropyLoss()

    val_aucs = []
    train_losses = []

    early_stopper = EarlyStopMonitor(max_round=args.patience)
    for epoch in range(args.n_epoch):
        start_epoch = time.time()

        # Initialize memory of the model at each epoch
        if USE_MEMORY:
            tgn.memory.__init_memory__()

        tgn = tgn.eval()
        decoder = decoder.train()
        loss = 0

        for k in tqdm(range(num_batch), desc=f"Run {i}, Epoch {epoch}"):
            s_idx = k * BATCH_SIZE
            e_idx = min(num_instance, s_idx + BATCH_SIZE)

            sources_batch = train_data.sources[s_idx: e_idx]
            destinations_batch = train_data.destinations[s_idx: e_idx]
            timestamps_batch = train_data.timestamps[s_idx: e_idx]
            edge_idxs_batch = train_data.edge_idxs[s_idx: e_idx]
            labels_batch = train_data.labels[s_idx: e_idx]

            size = len(sources_batch)

            decoder_optimizer.zero_grad()
            with torch.no_grad():
                source_embedding, destination_embedding, _ = tgn.compute_temporal_embeddings(sources_batch,
                                                                                             destinations_batch,
                                                                                             destinations_batch,
                                                                                             timestamps_batch,
                                                                                             edge_idxs_batch,
                                                                                             NUM_NEIGHBORS)

            if effective_num_classes == 1:
                labels_np = labels_batch
                valid_mask = labels_np >= 0
                if np.any(valid_mask):
                    binary_targets = (labels_np[valid_mask] == positive_label).astype(np.float32)
                    labels_batch_torch = torch.from_numpy(binary_targets).float().to(device)
                    logits = decoder(source_embedding[valid_mask]).squeeze(dim=1)
                    decoder_loss = decoder_loss_criterion(logits, labels_batch_torch)
                else:
                    decoder_loss = torch.tensor(0., device=device)
            else:
                # Filter out unknown labels (<0) for training batch
                labels_np = labels_batch
                valid_mask = labels_np >= 0
                if np.any(valid_mask):
                    labels_batch_torch = torch.from_numpy(labels_np[valid_mask]).long().to(device)
                    logits = decoder(source_embedding[valid_mask])
                    decoder_loss = decoder_loss_criterion(logits, labels_batch_torch)
                else:
                    decoder_loss = torch.tensor(0., device=device)
            decoder_loss.backward()
            decoder_optimizer.step()
            loss += decoder_loss.item()
        train_losses.append(loss / num_batch)

        if effective_num_classes == 1:
            val_auc = eval_node_classification(tgn, decoder, val_data, val_data.edge_idxs, BATCH_SIZE,
                                               n_neighbors=NUM_NEIGHBORS)
            val_aucs.append(val_auc)
            current_metric = val_auc
        else:
            val_macro_f1, val_acc = eval_node_classification_multi(tgn, decoder, val_data, val_data.edge_idxs, BATCH_SIZE,
                                                                   n_neighbors=NUM_NEIGHBORS)
            val_aucs.append(val_macro_f1)  # keep for result consistency
            current_metric = val_macro_f1

        # test_auc = eval_node_classification(tgn, decoder, test_data, full_data.edge_idxs, BATCH_SIZE,
        #                                     n_neighbors=NUM_NEIGHBORS)

        pickle.dump({
            "val_aps": val_aucs,
            "train_losses": train_losses,
            "epoch_times": [0.0],
            "new_nodes_val_aps": [],
        }, open(results_path, "wb"))

        if effective_num_classes == 1:
            logger.info(
                f'Epoch {epoch}: train loss: {loss / num_batch}, val auc: {current_metric}, time: {time.time() - start_epoch}')
        else:
            logger.info(
                f'Epoch {epoch}: train loss: {loss / num_batch}, val macro_f1: {current_metric}, time: {time.time() - start_epoch}')

        # if args.use_validation:
        if early_stopper.early_stop_check(current_metric):
            logger.info('No improvement over {} epochs, stop training'.format(early_stopper.max_round))
            break
        else:
            torch.save(decoder.state_dict(), get_checkpoint_path(epoch))

    # if args.use_validation:
    logger.info(f'Loading the best model at epoch {early_stopper.best_epoch}')
    best_model_path = get_checkpoint_path(early_stopper.best_epoch)
    decoder.load_state_dict(torch.load(best_model_path))
    logger.info(f'Loaded the best model at epoch {early_stopper.best_epoch} for inference')
    decoder.eval()

    best_val_auc = val_aucs[early_stopper.best_epoch]
    if effective_num_classes == 1:
        beat_test_auc = eval_node_classification(tgn, decoder, test_data, test_data.edge_idxs, BATCH_SIZE,
                                                n_neighbors=NUM_NEIGHBORS)
    else:
        beat_test_auc, beat_test_acc = eval_node_classification_multi(tgn, decoder, test_data, test_data.edge_idxs, BATCH_SIZE,
                                                                      n_neighbors=NUM_NEIGHBORS)
    # else:
    #     # If we are not using a validation set, the test performance is just the performance computed
    #     # in the last epoch
    #     test_auc = val_aucs[-1]

    pickle.dump({
        "val_aps": val_aucs,
        "test_ap": beat_test_auc,
        "train_losses": train_losses,
        "epoch_times": [0.0],
        "new_nodes_val_aps": [],
        "new_node_test_ap": 0,
    }, open(results_path, "wb"))

    if effective_num_classes == 1:
        logger.info(f'Run {i}, Best val auc: {best_val_auc}, test auc: {beat_test_auc}')
    else:
        logger.info(f'Run {i}, Best val macro_f1: {best_val_auc}, test macro_f1: {beat_test_auc}')
    final_val_aucs.append(best_val_auc)
    final_test_aucs.append(beat_test_auc)

    # Generate submission file if requested
    if args.generate_submission and effective_num_classes == 1:
        logger.info('Generating submission file for test set...')
        test_predictions = predict_node_probabilities_binary(tgn, decoder, test_data, test_data.edge_idxs, 
                                                             BATCH_SIZE, n_neighbors=NUM_NEIGHBORS)
        
        # Determine submission file path
        if args.submission_path:
            submission_file = args.submission_path
        else:
            submission_file = results_path.replace('.pkl', '_submission_test.npy')
        
        np.save(submission_file, test_predictions)
        logger.info(f'Submission file saved to: {submission_file}')
        logger.info(f'Submission shape: {test_predictions.shape}, dtype: {test_predictions.dtype}')
        logger.info(f'Sample predictions (first 5 rows):\n{test_predictions[:5]}')

logger.info(f'Final val auc: {np.mean(final_val_aucs)} ± {np.std(final_val_aucs)}')
logger.info(f'Final test auc: {np.mean(final_test_aucs)} ± {np.std(final_test_aucs)}')