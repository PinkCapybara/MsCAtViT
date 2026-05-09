# -*- coding: utf-8 -*-
"""
SAR_utils.py — PolSAR data utilities

Memory strategy
---------------
The old approach extracted all (H*W or n_labeled) patches into a giant NumPy
array up front. For San Francisco that was ~2-4 GB, crashing Colab.

The new approach uses tf.data generators: only the raw image (~44 MB for SF)
stays in RAM, and patches are extracted on-the-fly one batch at a time.
Peak extra RAM per step = batch_size * win * win * C * 8 bytes ≈ 1-2 MB.

Public API
----------
  make_dataset(data, gt, windowSize, split, batch_size, seed)
      → tf.data.Dataset  (use instead of createImageCubes + splitTrainTestSet)

  predict_fullscene_rowwise(model, data, gt, windowSize, batch_size)
      → (Y_pred_map, new_map)   row-by-row inference, never >1 row in RAM

  createImageCubes   kept for backward compat / small datasets (FL_T)
  splitTrainTestSet  kept for backward compat / small datasets (FL_T)
"""

import gc
import random
from operator import truediv
from numpy.fft import fft2, fftshift

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

import complex_layers as cl


# ─────────────────────────────────────────────────────────────────────────────
# Activation
# ─────────────────────────────────────────────────────────────────────────────

def cart_gelu(x):
    return cl.cart_gelu(x)


# ─────────────────────────────────────────────────────────────────────────────
# Generator-based dataset  ←  USE THIS for large scenes
# ─────────────────────────────────────────────────────────────────────────────

def make_dataset(data, gt, windowSize, split='train',
                 test_ratio=0.99, batch_size=128,
                 seed=345, num_classes=None):
    """
    Build a tf.data.Dataset that extracts patches on-the-fly from the raw
    image.  No large patch array is ever allocated.

    Parameters
    ----------
    data        : (H, W, C) complex64 standardised PolSAR image
    gt          : (H, W) int label map  (0 = unlabelled)
    windowSize  : spatial patch size
    split       : 'train' or 'test'
    test_ratio  : fraction of labelled pixels used for testing
    batch_size  : number of patches per batch
    seed        : random seed for the split
    num_classes : number of output classes (for one-hot encoding)

    Returns
    -------
    ds          : tf.data.Dataset yielding (patch, one_hot_label) batches
    n_samples   : number of samples in this split (for steps_per_epoch)
    """
    margin  = int((windowSize - 1) / 2)
    H, W, C = data.shape

    # Pad once, keep in RAM (~44 MB for SF — fine)
    padded = np.zeros(
        (H + 2 * margin, W + 2 * margin, C), dtype='complex64'
    )
    padded[margin:H + margin, margin:W + margin, :] = data

    # Collect labelled pixel coordinates
    rows, cols   = np.where(gt > 0)
    labels_0base = gt[rows, cols].astype(np.int32) - 1   # 0-based

    # Deterministic train/test split on indices
    idx = np.arange(len(rows))
    idx_tr, idx_te = train_test_split(
        idx, test_size=test_ratio, random_state=seed,
        stratify=labels_0base
    )
    chosen = idx_tr if split == 'train' else idx_te
    chosen_rows   = rows[chosen]
    chosen_cols   = cols[chosen]
    chosen_labels = labels_0base[chosen]

    n_samples  = len(chosen)
    n_cls      = num_classes or int(labels_0base.max()) + 1

    # --- generator ---------------------------------------------------------
    # Close over padded, chosen_rows, chosen_cols, chosen_labels
    # shuffle=True only for training
    do_shuffle = (split == 'train')

    def _generator():
        order = np.arange(n_samples)
        if do_shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(order)
        for i in order:
            r, c = chosen_rows[i], chosen_cols[i]
            patch = padded[r:r + windowSize, c:c + windowSize, :]   # (win,win,C)
            patch = patch[:, :, :, np.newaxis]                       # (win,win,C,1)
            yield patch, chosen_labels[i]

    # Output signature
    patch_shape = (windowSize, windowSize, data.shape[2], 1)
    out_sig = (
        tf.TensorSpec(shape=patch_shape, dtype=tf.complex64),
        tf.TensorSpec(shape=(),          dtype=tf.int32),
    )

    ds = tf.data.Dataset.from_generator(_generator, output_signature=out_sig)

    if do_shuffle:
        ds = ds.shuffle(buffer_size=min(n_samples, 4096), seed=seed)

    ds = ds.batch(batch_size)
    ds = ds.map(
        lambda x, y: (x, tf.one_hot(y, n_cls)),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds, n_samples


def split_labeled_indices(gt, test_ratio=0.99, randomState=345):
    """
    Stratified split over labelled pixel coordinates without extracting patches.

    Returns 0-based labels and row/column coordinate arrays for train/test.
    This is the memory-safe replacement for createImageCubes + splitTrainTestSet
    on larger scenes such as San Francisco.
    """
    rows, cols = np.where(gt > 0)
    labels = gt[rows, cols].astype(np.int32) - 1
    idx = np.arange(len(labels))
    idx_tr, idx_te = train_test_split(
        idx, test_size=test_ratio, random_state=randomState,
        stratify=labels
    )
    return (
        rows[idx_tr], cols[idx_tr], labels[idx_tr],
        rows[idx_te], cols[idx_te], labels[idx_te],
    )


def _pad_for_patches(data, windowSize):
    margin = int((windowSize - 1) / 2)
    H, W, C = data.shape
    padded = np.zeros(
        (H + 2 * margin, W + 2 * margin, C), dtype='complex64'
    )
    padded[margin:H + margin, margin:W + margin, :] = data
    return padded


def extract_patches_from_indices(data, rows, cols, windowSize):
    """Materialise patches only for the requested coordinates."""
    padded = _pad_for_patches(data, windowSize)
    rows = np.asarray(rows)
    cols = np.asarray(cols)
    patches = np.empty(
        (len(rows), windowSize, windowSize, data.shape[2], 1),
        dtype='complex64',
    )
    for i, (r, c) in enumerate(zip(rows, cols)):
        patches[i, :, :, :, 0] = padded[r:r + windowSize, c:c + windowSize, :]
    return patches


def iter_patch_batches_from_indices(data, rows, cols, windowSize, batch_size):
    """Yield patch batches for coordinate arrays without storing all patches."""
    padded = _pad_for_patches(data, windowSize)
    rows = np.asarray(rows)
    cols = np.asarray(cols)
    batch_size = max(1, int(batch_size))

    for start in range(0, len(rows), batch_size):
        end = min(start + batch_size, len(rows))
        batch = np.empty(
            (end - start, windowSize, windowSize, data.shape[2], 1),
            dtype='complex64',
        )
        for j, (r, c) in enumerate(zip(rows[start:end], cols[start:end])):
            batch[j, :, :, :, 0] = padded[r:r + windowSize, c:c + windowSize, :]
        yield start, end, batch


def predict_indices_by_batching(model, data, rows, cols, windowSize,
                                batch_size=512, verbose=0):
    """Predict coordinate-indexed patches in batches without materialising all."""
    rows = np.asarray(rows)
    n = len(rows)
    predictions = []
    total_batches = int(np.ceil(n / max(1, int(batch_size))))

    for k, (start, end, batch) in enumerate(
        iter_patch_batches_from_indices(data, rows, cols, windowSize, batch_size)
    ):
        print(f"  Predict batch {k + 1}/{total_batches} ({start}/{n})")
        predictions.append(model.predict(batch, verbose=verbose))

    return np.concatenate(predictions, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# Full-scene row-by-row inference  ←  USE THIS instead of createImageCubes
# ─────────────────────────────────────────────────────────────────────────────

def predict_fullscene_rowwise(model, data, gt, windowSize, batch_size=512):
    """
    Predict every pixel without materialising the full patch array.
    Peak extra RAM = one row of W patches ≈ a few MB.
    """
    margin = int((windowSize - 1) / 2)
    H, W   = data.shape[0], data.shape[1]

    padded = np.zeros(
        (H + 2 * margin, W + 2 * margin, data.shape[2]), dtype='complex64'
    )
    padded[margin:H + margin, margin:W + margin, :] = data

    predictions = np.zeros(H * W, dtype=np.uint8)
    pixel_idx   = 0

    for r in range(H):
        row_patches = np.stack(
            [padded[r:r + windowSize, c:c + windowSize] for c in range(W)],
            axis=0
        )                                              # (W, win, win, C)
        row_patches = row_patches[:, :, :, :, np.newaxis]  # (W, win, win, C, 1)

        row_preds = []
        for i in range(0, W, batch_size):
            row_preds.append(model.predict(row_patches[i:i + batch_size], verbose=0))
        row_preds = np.concatenate(row_preds, axis=0)

        predictions[pixel_idx:pixel_idx + W] = np.argmax(row_preds, axis=1).astype(np.uint8)
        pixel_idx += W

        if r % 50 == 0:
            print(f"  Row {r}/{H}")

    Y_pred_map = predictions.reshape(gt.shape) + 1
    gt_binary  = (gt > 0).astype(np.uint8)
    return Y_pred_map, Y_pred_map * gt_binary


# ─────────────────────────────────────────────────────────────────────────────
# Semi-supervised pseudo-label helpers
# ─────────────────────────────────────────────────────────────────────────────

def predict_by_batching(model, input_tensor, batch_size, verbose=0):
    """Predict a NumPy tensor in chunks and concatenate the probabilities."""
    n = input_tensor.shape[0]
    batch_size = max(1, int(batch_size))
    predictions = []

    for k, i in enumerate(range(0, n, batch_size)):
        print(f"  Predict batch {k + 1}/{int(np.ceil(n / batch_size))} ({i}/{n})")
        predictions.append(
            model.predict(input_tensor[i:i + batch_size], verbose=verbose)
        )

    return np.concatenate(predictions, axis=0)


def class_balanced_pseudo_indices(candidate_indices, pseudo_labels,
                                  confidences, seed=345,
                                  max_per_class=None):
    """
    Keep high-confidence pseudo labels while limiting dominant classes.

    The report uses N_cap = 2 * min_c |D_PL^(c)|. Classes with zero selected
    pseudo labels are ignored for the minimum so one missing class does not
    discard the whole pseudo-label set.
    """
    if len(candidate_indices) == 0:
        return candidate_indices

    candidate_indices = np.asarray(candidate_indices)
    selected_labels = pseudo_labels[candidate_indices]
    present_classes = np.unique(selected_labels)
    class_counts = np.array([
        np.sum(selected_labels == cls) for cls in present_classes
    ])
    cap = int(2 * np.min(class_counts))

    if max_per_class is not None:
        cap = min(cap, int(max_per_class))
    cap = max(1, cap)

    rng = np.random.default_rng(seed)
    keep = []
    for cls in present_classes:
        cls_indices = candidate_indices[selected_labels == cls]
        cls_indices = cls_indices[rng.permutation(len(cls_indices))]
        order = np.argsort(confidences[cls_indices])[::-1]
        keep.append(cls_indices[order[:cap]])

    keep = np.concatenate(keep, axis=0)
    keep = keep[rng.permutation(len(keep))]
    return keep


def make_pseudo_labels(model, X_unlabeled, threshold=0.95,
                       batch_size=512, seed=345, balance=True,
                       max_per_class=None, log_prefix="Pseudo-label"):
    """
    Predict unlabeled samples and return confident pseudo labels.

    Returns
    -------
    selected_indices : indices into X_unlabeled
    selected_labels  : hard pseudo labels, 0-based
    selected_conf    : confidence for each selected pseudo label
    """
    probs = predict_by_batching(model, X_unlabeled, batch_size, verbose=0)
    confidences = np.max(probs, axis=1)
    pseudo_labels = np.argmax(probs, axis=1).astype(np.int32)
    candidate_indices = np.where(confidences >= threshold)[0]

    if log_prefix:
        print(
            f"{log_prefix}: threshold={threshold}, "
            f"candidates={len(candidate_indices)} / {len(X_unlabeled)}"
        )
        if len(candidate_indices) > 0:
            candidate_counts = np.bincount(
                pseudo_labels[candidate_indices], minlength=probs.shape[1]
            )
            candidate_conf = confidences[candidate_indices]
            print(
                f"{log_prefix}: candidate confidence "
                f"min/mean/max = {candidate_conf.min():.4f} / "
                f"{candidate_conf.mean():.4f} / {candidate_conf.max():.4f}"
            )
            print(
                f"{log_prefix}: candidate class counts = "
                f"{candidate_counts.tolist()}"
            )

    if balance:
        candidate_indices = class_balanced_pseudo_indices(
            candidate_indices, pseudo_labels, confidences,
            seed=seed, max_per_class=max_per_class,
        )

    if log_prefix and len(candidate_indices) > 0:
        selected_counts = np.bincount(
            pseudo_labels[candidate_indices], minlength=probs.shape[1]
        )
        selected_conf = confidences[candidate_indices]
        print(
            f"{log_prefix}: selected confidence "
            f"min/mean/max = {selected_conf.min():.4f} / "
            f"{selected_conf.mean():.4f} / {selected_conf.max():.4f}"
        )
        print(
            f"{log_prefix}: selected class counts = "
            f"{selected_counts.tolist()}"
        )

    return (
        candidate_indices,
        pseudo_labels[candidate_indices],
        confidences[candidate_indices],
    )


def make_pseudo_labels_from_indices(model, data, rows, cols, windowSize,
                                    threshold=0.95, batch_size=512,
                                    seed=345, balance=True,
                                    max_per_class=None,
                                    log_prefix="Pseudo-label"):
    """
    Memory-safe pseudo-label generation for coordinate-indexed samples.

    Returns selected indices relative to rows/cols, hard labels, and confidence.
    """
    probs = predict_indices_by_batching(
        model, data, rows, cols, windowSize,
        batch_size=batch_size, verbose=0,
    )
    confidences = np.max(probs, axis=1)
    pseudo_labels = np.argmax(probs, axis=1).astype(np.int32)
    candidate_indices = np.where(confidences >= threshold)[0]

    if log_prefix:
        print(
            f"{log_prefix}: threshold={threshold}, "
            f"candidates={len(candidate_indices)} / {len(rows)}"
        )
        if len(candidate_indices) > 0:
            candidate_counts = np.bincount(
                pseudo_labels[candidate_indices], minlength=probs.shape[1]
            )
            candidate_conf = confidences[candidate_indices]
            print(
                f"{log_prefix}: candidate confidence "
                f"min/mean/max = {candidate_conf.min():.4f} / "
                f"{candidate_conf.mean():.4f} / {candidate_conf.max():.4f}"
            )
            print(
                f"{log_prefix}: candidate class counts = "
                f"{candidate_counts.tolist()}"
            )

    if balance:
        candidate_indices = class_balanced_pseudo_indices(
            candidate_indices, pseudo_labels, confidences,
            seed=seed, max_per_class=max_per_class,
        )

    if log_prefix and len(candidate_indices) > 0:
        selected_counts = np.bincount(
            pseudo_labels[candidate_indices], minlength=probs.shape[1]
        )
        selected_conf = confidences[candidate_indices]
        print(
            f"{log_prefix}: selected confidence "
            f"min/mean/max = {selected_conf.min():.4f} / "
            f"{selected_conf.mean():.4f} / {selected_conf.max():.4f}"
        )
        print(
            f"{log_prefix}: selected class counts = "
            f"{selected_counts.tolist()}"
        )

    return (
        candidate_indices,
        pseudo_labels[candidate_indices],
        confidences[candidate_indices],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Legacy helpers  (still used for small datasets like FL_T)
# ─────────────────────────────────────────────────────────────────────────────

def padWithZeros(X, margin=2):
    newX = np.zeros(
        (X.shape[0] + 2 * margin, X.shape[1] + 2 * margin, X.shape[2]),
        dtype='complex64'
    )
    newX[margin:X.shape[0] + margin, margin:X.shape[1] + margin, :] = X
    return newX


def createImageCubes(X, y, windowSize=5, removeZeroLabels=True):
    """
    Legacy function — still fine for small datasets (Flevoland ~0.5 GB).
    For large datasets (SF, Oberpfaffenhofen) use make_dataset() instead.
    """
    margin = int((windowSize - 1) / 2)
    padded = padWithZeros(X, margin=margin)
    H, W, C = X.shape

    if removeZeroLabels:
        rows, cols = np.where(y > 0)
        n = len(rows)
        patchesData   = np.zeros((n, windowSize, windowSize, C), dtype='complex64')
        patchesLabels = np.zeros(n, dtype=np.float32)
        for idx in range(n):
            r, c = rows[idx], cols[idx]
            patchesData[idx]   = padded[r:r + windowSize, c:c + windowSize]
            patchesLabels[idx] = y[r, c] - 1
        return patchesData, patchesLabels
    else:
        patchesData   = np.zeros((H * W, windowSize, windowSize, C), dtype='complex64')
        patchesLabels = np.zeros(H * W, dtype=np.float32)
        idx = 0
        for r in range(H):
            for c in range(W):
                patchesData[idx]   = padded[r:r + windowSize, c:c + windowSize]
                patchesLabels[idx] = y[r, c]
                idx += 1
        return patchesData, patchesLabels


def splitTrainTestSet(X, y, testRatio, randomState=345):
    """Legacy — index-based to keep peak RAM at 2× instead of 3×."""
    idx = np.arange(len(y))
    idx_tr, idx_te, y_train, y_test = train_test_split(
        idx, y, test_size=testRatio, random_state=randomState, stratify=y
    )
    X_train, X_test = X[idx_tr], X[idx_te]
    del idx, idx_tr, idx_te
    gc.collect()
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def AA_andEachClassAccuracy(confusion_matrix):
    list_diag    = np.diag(confusion_matrix)
    list_raw_sum = np.sum(confusion_matrix, axis=1)
    each_acc     = np.nan_to_num(truediv(list_diag, list_raw_sum))
    return each_acc, np.mean(each_acc)


def target(name):
    if name in ('FL_T', 'FL_C'):
        return ['Unassigned', 'Water', 'Forest', 'Lucerne', 'Grass', 'Rapeseed',
                'Beet', 'Potatoes', 'Peas', 'Stem Beans', 'Bare Soil',
                'Wheat', 'Wheat 2', 'Wheat 3', 'Barley', 'Buildings']
    elif name == 'SF':
        return ['Unassigned', 'Bare Soil', 'Mountain', 'Water', 'Urban', 'Vegetation']


def num_classes(dataset):
    if dataset in ('FL_T', 'FL_T_real'): return 15
    if dataset in ('SF',   'SF_real'):   return 5
    if dataset in ('ober', 'ober_real'): return 3


def Standardize_data(X):
    new_X = np.zeros(X.shape, dtype=X.dtype)
    for i in range(X.shape[2]):
        new_X[:, :, i] = (X[:, :, i] - np.mean(X[:, :, i])) / np.std(X[:, :, i])
    return new_X


def getFFT(X):
    X_fft = np.zeros(X.shape, dtype='complex64')
    for ii in range(len(X)):
        for jj in range(X.shape[3]):
            X_fft[ii, :, :, jj] = fftshift(fft2(X[ii, :, :, jj]))
    return X_fft


def GlobalCmplxAveragePooling2D(inputs):
    out_r = tf.keras.layers.GlobalAveragePooling2D()(tf.math.real(inputs))
    out_i = tf.keras.layers.GlobalAveragePooling2D()(tf.math.imag(inputs))
    if inputs.dtype in ('complex', 'complex64'):
        return tf.complex(out_r, out_i)
    return out_r
