import math

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, accuracy_score
from tqdm import tqdm


def eval_edge_prediction(model, negative_edge_sampler, data, n_neighbors, batch_size=2048):
    # Ensures the random sampler uses a seed for evaluation (i.e. we sample always the same
    # negatives for validation / test set)
    assert negative_edge_sampler.seed is not None
    negative_edge_sampler.reset_random_state()

    val_ap, val_auc = [], []
    with torch.no_grad():
        model = model.eval()
        # While usually the test batch size is as big as it fits in memory, here we keep it the same
        # size as the training batch size, since it allows the memory to be updated more frequently,
        # and later test batches to access information from interactions in previous test batches
        # through the memory
        TEST_BATCH_SIZE = batch_size
        num_test_instance = len(data.sources)
        num_test_batch = math.ceil(num_test_instance / TEST_BATCH_SIZE)

        for k in tqdm(range(num_test_batch), desc="Link prediction "):
            s_idx = k * TEST_BATCH_SIZE
            e_idx = min(num_test_instance, s_idx + TEST_BATCH_SIZE)
            sources_batch = data.sources[s_idx:e_idx]
            destinations_batch = data.destinations[s_idx:e_idx]
            timestamps_batch = data.timestamps[s_idx:e_idx]
            edge_idxs_batch = data.edge_idxs[s_idx: e_idx]

            size = len(sources_batch)
            _, negative_samples = negative_edge_sampler.sample(size)

            pos_prob, neg_prob = model.compute_edge_probabilities(sources_batch, destinations_batch,
                                                                  negative_samples, timestamps_batch,
                                                                  edge_idxs_batch, n_neighbors)

            pred_score = np.concatenate([(pos_prob).cpu().numpy(), (neg_prob).cpu().numpy()])
            true_label = np.concatenate([np.ones(size), np.zeros(size)])

            val_ap.append(average_precision_score(true_label, pred_score))
            val_auc.append(roc_auc_score(true_label, pred_score))

    return np.mean(val_ap), np.mean(val_auc)


def eval_node_classification(tgn, decoder, data, edge_idxs, batch_size, n_neighbors):
    pred_prob = np.zeros(len(data.sources))
    num_instance = len(data.sources)
    num_batch = math.ceil(num_instance / batch_size)

    with torch.no_grad():
        decoder.eval()
        tgn.eval()
        for k in tqdm(range(num_batch), desc='Node classification '):
            s_idx = k * batch_size
            e_idx = min(num_instance, s_idx + batch_size)

            sources_batch = data.sources[s_idx: e_idx]
            destinations_batch = data.destinations[s_idx: e_idx]
            timestamps_batch = data.timestamps[s_idx:e_idx]
            edge_idxs_batch = edge_idxs[s_idx: e_idx]

            source_embedding, destination_embedding, _ = tgn.compute_temporal_embeddings(sources_batch,
                                                                                         destinations_batch,
                                                                                         destinations_batch,
                                                                                         timestamps_batch,
                                                                                         edge_idxs_batch,
                                                                                         n_neighbors)
            pred_prob_batch = decoder(source_embedding).sigmoid()
            # Squeeze pred_prob_batch to match pred_prob shape
            pred_prob[s_idx: e_idx] = pred_prob_batch.squeeze(dim=1).cpu().numpy()

    try:
        auc_roc = roc_auc_score(data.labels, pred_prob)
    except ValueError as e:
        # Handle case when only one class is present in y_true
        if "Only one class present in y_true" in str(e):
            print(f"Warning: {e}. Returning AUC of 0.5 as default.")
            auc_roc = 0.5
        else:
            raise e
    return auc_roc


def eval_node_classification_multi(tgn, decoder, data, edge_idxs, batch_size, n_neighbors):
    """
    Multi-class node classification evaluation.
    - Uses logits directly from decoder (no sigmoid/softmax needed for metrics).
    - Filters out unknown labels (label < 0) before computing metrics.
    Returns (macro_f1, accuracy).
    """
    num_instance = len(data.sources)
    num_batch = math.ceil(num_instance / batch_size)
    all_logits = []
    all_labels = []

    with torch.no_grad():
        decoder.eval()
        tgn.eval()
        for k in tqdm(range(num_batch), desc='Node classification (multi) '):
            s_idx = k * batch_size
            e_idx = min(num_instance, s_idx + batch_size)

            sources_batch = data.sources[s_idx: e_idx]
            destinations_batch = data.destinations[s_idx: e_idx]
            timestamps_batch = data.timestamps[s_idx:e_idx]
            edge_idxs_batch = edge_idxs[s_idx: e_idx]
            labels_batch = data.labels[s_idx: e_idx]

            source_embedding, destination_embedding, _ = tgn.compute_temporal_embeddings(
                sources_batch,
                destinations_batch,
                destinations_batch,
                timestamps_batch,
                edge_idxs_batch,
                n_neighbors
            )
            logits_batch = decoder(source_embedding)

            # Collect only valid labels (>=0)
            valid_mask = labels_batch >= 0
            if np.any(valid_mask):
                all_logits.append(logits_batch[valid_mask].cpu().numpy())
                all_labels.append(labels_batch[valid_mask])

    if len(all_labels) == 0:
        # No valid labels available for evaluation
        return 0.0, 0.0

    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    # Predicted class indices via argmax on logits
    preds = logits.argmax(axis=1)

    macro_f1 = f1_score(labels, preds, average='macro')
    acc = accuracy_score(labels, preds)
    return macro_f1, acc


def predict_node_probabilities_binary(tgn, decoder, data, edge_idxs, batch_size, n_neighbors):
    """
    Generate binary classification probabilities for all nodes in data.
    Returns: np.array of shape (N, 2) where each row is [prob_class0, prob_class1]
    """
    pred_prob = np.zeros(len(data.sources))
    num_instance = len(data.sources)
    num_batch = math.ceil(num_instance / batch_size)

    with torch.no_grad():
        decoder.eval()
        tgn.eval()
        for k in tqdm(range(num_batch), desc='Generating predictions'):
            s_idx = k * batch_size
            e_idx = min(num_instance, s_idx + batch_size)

            sources_batch = data.sources[s_idx: e_idx]
            destinations_batch = data.destinations[s_idx: e_idx]
            timestamps_batch = data.timestamps[s_idx:e_idx]
            edge_idxs_batch = edge_idxs[s_idx: e_idx]

            source_embedding, destination_embedding, _ = tgn.compute_temporal_embeddings(sources_batch,
                                                                                         destinations_batch,
                                                                                         destinations_batch,
                                                                                         timestamps_batch,
                                                                                         edge_idxs_batch,
                                                                                         n_neighbors)
            pred_prob_batch = decoder(source_embedding).sigmoid()
            pred_prob[s_idx: e_idx] = pred_prob_batch.squeeze(dim=1).cpu().numpy()

    # Convert to (N, 2) format: [prob_class0, prob_class1]
    prob_class1 = pred_prob
    prob_class0 = 1.0 - pred_prob
    predictions = np.stack([prob_class0, prob_class1], axis=1).astype(np.float32)
    
    return predictions
