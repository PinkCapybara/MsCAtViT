"""
main_CV_MsAtViT.py — Multi-Scale Attention Vision Transformer for PolSAR
(Complex-valued, pure TensorFlow — no cvnn dependency)

ROOT CAUSE OF "KerasTensor cannot be used as input to a TensorFlow function":
  Keras 3 builds Functional models symbolically.  Any raw tf.* call on a
  KerasTensor (outside a layer's call()) raises this error.
  Fix: every tf.math.real, tf.complex, tf.concat, etc. that appears in
  model-building code is replaced by a Keras layer from complex_layers.py.
"""

import tensorflow as tf
import numpy as np
import scipy.io as sio
from sklearn.metrics import confusion_matrix, accuracy_score, cohen_kappa_score

from Load_Data import load_data
from SAR_utils import (
    Standardize_data, createImageCubes, splitTrainTestSet,
    AA_andEachClassAccuracy, num_classes, cart_gelu,
    make_pseudo_labels, predict_fullscene_rowwise,
)
from CoordAttention import CoordAtt_cmplx
from net_flops import net_flops
from complex_layers import (
    complex_input,
    ComplexConv2D, ComplexConv3D, ComplexDense,
    ComplexDropout, ComplexFlatten, ComplexReshape,
    GetReal, GetImag, ToComplex, ComplexAdd,
    ComplexCrossBranchAttentionFusion,
)
from tensorflow.keras import layers
from tensorflow.keras.optimizers import Adam


# ─────────────────────────────────────────────────────────────────────────────
# Batch prediction helper
# ─────────────────────────────────────────────────────────────────────────────

def predict_by_batching(model, input_tensor, batch_size):
    n, predictions = input_tensor.shape[0], []
    for k, i in enumerate(range(0, n, batch_size)):
        print(f"Batch {k}/{n // batch_size}  ({k * batch_size}/{n})")
        predictions.append(model.predict(input_tensor[i:i + batch_size], verbose=1))
    return np.concatenate(predictions, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset configuration
# ─────────────────────────────────────────────────────────────────────────────

dataset    = 'FL_T'
windowSize = 15
test_ratio = 0.99

pseudo_label_rounds        = 2
pseudo_label_threshold     = 0.96
pseudo_label_weight        = 0.65
pseudo_label_balance       = True
pseudo_label_max_per_class = None
random_seed                = 345

data, gt = load_data(dataset)
lr       = 0.0001 if dataset == 'ober' else 0.001
n_cls    = num_classes(dataset)

data = Standardize_data(data)

X_coh, y = createImageCubes(data, gt, windowSize)
X_coh    = np.expand_dims(X_coh, axis=4)

X_train, X_test, y_train, y_test = splitTrainTestSet(
    X_coh, y, test_ratio, randomState=random_seed
)
del X_coh

for i in range(int(np.max(y_test) + 1)):
    print(f"Class #{i}: {int(np.sum(y_test == i))}")

y_train_int = y_train.astype(np.int32)
y_test_int  = y_test.astype(np.int32)
y_train = tf.keras.utils.to_categorical(y_train_int, n_cls)
y_test  = tf.keras.utils.to_categorical(y_test_int, n_cls)


# ─────────────────────────────────────────────────────────────────────────────
# ViT hyper-parameters
# ─────────────────────────────────────────────────────────────────────────────

patch_size         = 3
num_patches        = (windowSize // patch_size) ** 2
projection_dim     = 32
num_heads          = 4
transformer_units  = [projection_dim * 2, projection_dim]
transformer_layers = 4
mlp_head_units     = [1024, 512]


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

def cmplx_mlp(x, hidden_units, dropout_rate):
    for units in hidden_units:
        x = ComplexDense(units, activation=cart_gelu)(x)
        x = ComplexDropout(dropout_rate)(x)
    return x


class Patches(layers.Layer):
    """Extract patches — handles complex64 by operating on real/imag in call()."""
    def __init__(self, patch_size, **kwargs):
        super().__init__(**kwargs)
        self._autocast = False
        self.patch_size = patch_size

    def call(self, images):
        batch_size = tf.shape(images)[0]
        params = dict(
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1], padding='VALID',
        )
        p_r = tf.image.extract_patches(tf.math.real(images), **params)
        p_i = tf.image.extract_patches(tf.math.imag(images), **params)
        d   = tf.shape(p_r)[-1]
        return tf.complex(
            tf.reshape(p_r, [batch_size, -1, d]),
            tf.reshape(p_i, [batch_size, -1, d]),
        )


class PatchEncoder(layers.Layer):
    """Linear projection + positional embedding for complex patch tokens."""
    def __init__(self, num_patches, projection_dim, **kwargs):
        super().__init__(**kwargs)
        self._autocast = False
        self.num_patches        = num_patches
        self.projection         = ComplexDense(units=projection_dim)
        self.position_embedding = layers.Embedding(num_patches, projection_dim)

    def call(self, patch):
        pos = tf.range(start=0, limit=self.num_patches, delta=1)
        return (
            self.projection(patch)
            + tf.cast(self.position_embedding(pos), tf.complex64)
        )


def MultiScaleFeatureExtractor(inputs):
    """Three parallel Conv3D paths: spatial, polarimetric, joint.
    Fuses the branches with complex cross-branch attention."""
    x1 = ComplexConv3D(8, (3,3,1), activation='cart_relu', padding='same')(inputs)
    x1 = ComplexConv3D(8, (3,3,1), activation='cart_relu', padding='same')(x1)
    x2 = ComplexConv3D(8, (1,1,3), activation='cart_relu', padding='same')(inputs)
    x2 = ComplexConv3D(8, (1,1,3), activation='cart_relu', padding='same')(x2)
    x3 = ComplexConv3D(8, (3,3,3), activation='cart_relu', padding='same')(inputs)
    x3 = ComplexConv3D(8, (3,3,3), activation='cart_relu', padding='same')(x3)
    return ComplexCrossBranchAttentionFusion(
        output_channels=24,
        attention_dim=8,
        name="cross_branch_attention_fusion",
    )([x1, x2, x3])


def cmplx_ViT(x):
    """Complex ViT encoder. GetReal/GetImag/ToComplex/ComplexAdd replace
    tf.math.real/imag/tf.complex/+ in the model graph — all graph-safe."""
    encoded = PatchEncoder(num_patches, projection_dim)(Patches(patch_size)(x))

    for _ in range(transformer_layers):
        x1_r = layers.LayerNormalization(epsilon=1e-6)(GetReal()(encoded))
        x1_i = layers.LayerNormalization(epsilon=1e-6)(GetImag()(encoded))

        attn_r = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=projection_dim, dropout=0.1
        )(x1_r, x1_r)
        attn_i = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=projection_dim, dropout=0.1
        )(x1_i, x1_i)

        attn   = ToComplex()([attn_r, attn_i])
        x2     = ComplexAdd()([attn, encoded])

        x3 = ToComplex()([\
            layers.LayerNormalization(epsilon=1e-6)(GetReal()(x2)),
            layers.LayerNormalization(epsilon=1e-6)(GetImag()(x2)),
        ])
        x3      = cmplx_mlp(x3, transformer_units, dropout_rate=0.1)
        encoded = ComplexAdd()([x3, x2])

    rep = ToComplex()([\
        layers.LayerNormalization(epsilon=1e-6)(GetReal()(encoded)),
        layers.LayerNormalization(epsilon=1e-6)(GetImag()(encoded)),
    ])
    rep = ComplexFlatten()(rep)
    rep = ComplexDropout(0.5)(rep)
    return cmplx_mlp(rep, mlp_head_units, dropout_rate=0.3)


def MsAtViT(img_list, num_class):
    inputs  = complex_input(shape=img_list.shape[1:])
    x       = MultiScaleFeatureExtractor(inputs)
    x_shape = x.shape
    # ComplexReshape wraps tf.reshape inside a layer — graph-safe
    x = ComplexReshape((x_shape[1], x_shape[2], x_shape[3] * x_shape[4]))(x)
    x = ComplexConv2D(24, (3,3), activation='cart_relu', padding='same')(x)
    x = CoordAtt_cmplx(x, 4)
    x = cmplx_ViT(x)
    z = ComplexFlatten()(x)
    logits = ComplexDense(num_class, activation='softmax_real_with_abs')(z)

    model = tf.keras.Model(inputs=[inputs], outputs=logits)
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

class TrainingLogger(tf.keras.callbacks.Callback):
    def __init__(self, round_name):
        super().__init__()
        self.round_name = round_name

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        loss = logs.get('loss', float('nan'))
        acc = logs.get('accuracy', float('nan'))
        print(
            f"[{self.round_name}] epoch {epoch + 1:03d} | "
            f"loss={loss:.4f} | accuracy={acc:.4f}"
        )


def fit_with_early_stopping(model, X, y, sample_weight=None, round_name="Train"):
    print(
        f"[{round_name}] samples={X.shape[0]}, batch_size=128, "
        f"epochs<=100"
    )
    if sample_weight is not None:
        real_count = int(np.sum(sample_weight == 1.0))
        pseudo_count = int(np.sum(sample_weight < 1.0))
        print(
            f"[{round_name}] real={real_count}, pseudo={pseudo_count}, "
            f"pseudo_weight={pseudo_label_weight}"
        )

    return model.fit(
        X, y,
        batch_size=128, verbose=0, epochs=100, shuffle=True,
        sample_weight=sample_weight,
        callbacks=[
            TrainingLogger(round_name),
            tf.keras.callbacks.EarlyStopping(
                monitor='accuracy', patience=10, restore_best_weights=True
            )
        ],
    )


model = MsAtViT(X_train, n_cls)
model.summary()
net_flops(model)

print("\nRound 0: supervised warm-up on the 1% labeled split")
history = fit_with_early_stopping(
    model, X_train, y_train, round_name="Round 0 warm-up"
)
histories = [history]

for round_idx in range(1, pseudo_label_rounds + 1):
    print(f"\nRound {round_idx}: generating pseudo labels from the 99% split")
    pseudo_idx, pseudo_y_int, pseudo_conf = make_pseudo_labels(
        model, X_test,
        threshold=pseudo_label_threshold,
        batch_size=max(1, X_test.shape[0] // 16),
        seed=random_seed + round_idx,
        balance=pseudo_label_balance,
        max_per_class=pseudo_label_max_per_class,
        log_prefix=f"Round {round_idx} pseudo-labels",
    )

    print(
        f"Round {round_idx}: kept {len(pseudo_idx)} / {X_test.shape[0]} "
        f"pseudo labels at threshold {pseudo_label_threshold}"
    )
    if len(pseudo_idx) == 0:
        print("No pseudo labels met the confidence threshold; stopping.")
        break

    pseudo_y = tf.keras.utils.to_categorical(pseudo_y_int, n_cls)
    X_aug = np.concatenate([X_train, X_test[pseudo_idx]], axis=0)
    y_aug = np.concatenate([y_train, pseudo_y], axis=0)
    sample_weight = np.concatenate([
        np.ones(X_train.shape[0], dtype=np.float32),
        np.full(len(pseudo_idx), pseudo_label_weight, dtype=np.float32),
    ])

    class_counts = np.bincount(pseudo_y_int, minlength=n_cls)
    print(f"Round {round_idx}: pseudo-label class counts = {class_counts.tolist()}")
    print(
        f"Round {round_idx}: retraining on {X_train.shape[0]} real + "
        f"{len(pseudo_idx)} pseudo-labeled samples"
    )

    history = fit_with_early_stopping(
        model, X_aug, y_aug, sample_weight=sample_weight,
        round_name=f"Round {round_idx} retrain",
    )
    histories.append(history)

    del X_aug, y_aug, pseudo_y, sample_weight


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

Y_pred_test  = predict_by_batching(model, X_test, X_test.shape[0] // 16)
y_pred_test  = np.argmax(Y_pred_test, axis=1)
y_true       = np.argmax(y_test, axis=1)

kappa        = cohen_kappa_score(y_true, y_pred_test)
oa           = accuracy_score(y_true, y_pred_test)
conf_mat     = confusion_matrix(y_true, y_pred_test)
each_acc, aa = AA_andEachClassAccuracy(conf_mat)

print(f"OA    = {oa    * 100:.2f}%")
print(f"AA    = {aa    * 100:.2f}%")
print(f"Kappa = {kappa * 100:.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# Full-scene classification map
# ─────────────────────────────────────────────────────────────────────────────

del X_train, X_test

Y_pred_map, new_map = predict_fullscene_rowwise(
    model, data, gt, windowSize, batch_size=512
)

sio.savemat(
    'CV_MsAtViT_Full.mat',
    {'CV_MsAtViT_Full': Y_pred_map},
    do_compression=True,
)
sio.savemat(
    'CV_MsAtViT.mat',
    {'CV_MsAtViT': new_map},
    do_compression=True,
)
