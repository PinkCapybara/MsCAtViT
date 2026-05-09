"""
complex_layers.py
=================
Pure TensorFlow / Keras implementation of every complex-valued layer and
utility previously provided by `cvnn`.

Works on any TF/Keras version Colab ships (TF 2.16 + Keras 3).

WHY self._autocast = False
  Keras's Layer.__call__ wrapper auto-casts every input to the layer's
  compute_dtype (float32 by default).  For a complex64 input that cast fires:
    tf.cast(complex64_tensor, float32)
  which produces the warning "casting complex64 to float32 will discard the
  imaginary part".  Setting self._autocast = False on each custom layer
  tells Keras to skip that cast entirely — our call() methods already extract
  real/imag parts themselves, so no information is ever lost.

This file provides three categories of exports:

1. COMPLEX-VALUED LAYERS (computational):
     complex_input, ComplexConv2D, ComplexConv3D, ComplexDense,
     ComplexDropout, ComplexFlatten, ComplexAvgPooling2D,
     ComplexBatchNormalization, ComplexReshape

2. FUNCTIONAL-API UTILITY LAYERS (graph-safe wrappers):
     GetReal, GetImag, ToComplex,
     ComplexAdd, ComplexConcat, ComplexCrossBranchAttentionFusion,
     ComplexTranspose, ComplexSplitSelect

3. ACTIVATION FUNCTIONS (callables):
     cart_relu, cart_sigmoid, cart_gelu, softmax_real_with_abs
"""

import tensorflow as tf


# ─────────────────────────────────────────────────────────────────────────────
# Activation helpers
# ─────────────────────────────────────────────────────────────────────────────

def cart_relu(x, max_value=None):
    """ReLU applied independently to real and imaginary parts."""
    r = tf.keras.activations.relu(tf.math.real(x), max_value=max_value)
    i = tf.keras.activations.relu(tf.math.imag(x), max_value=max_value)
    return tf.complex(r, i)


def cart_sigmoid(x):
    """Sigmoid applied independently to real and imaginary parts."""
    return tf.complex(tf.math.sigmoid(tf.math.real(x)),
                      tf.math.sigmoid(tf.math.imag(x)))


def cart_gelu(x):
    """GELU applied independently to real and imaginary parts."""
    r = tf.keras.activations.gelu(tf.math.real(x), approximate=False)
    i = tf.keras.activations.gelu(tf.math.imag(x), approximate=False)
    return tf.complex(r, i)


def softmax_real_with_abs(x):
    """Abs → softmax: produces a real-valued probability vector."""
    return tf.keras.activations.softmax(tf.math.abs(x))


_ACTIVATION_REGISTRY = {
    'cart_relu':             cart_relu,
    'cart_sigmoid':          cart_sigmoid,
    'cart_gelu':             cart_gelu,
    'softmax_real_with_abs': softmax_real_with_abs,
}


def _apply_activation(x, activation):
    if activation is None:
        return x
    if callable(activation):
        return activation(x)
    fn = _ACTIVATION_REGISTRY.get(activation)
    if fn is None:
        raise ValueError(f"Unknown activation '{activation}'. "
                         f"Available: {list(_ACTIVATION_REGISTRY)}")
    return fn(x)


# ─────────────────────────────────────────────────────────────────────────────
# Input helper
# ─────────────────────────────────────────────────────────────────────────────

def complex_input(shape):
    """Keras Input with dtype=complex64."""
    return tf.keras.Input(shape=shape, dtype=tf.complex64)


# ─────────────────────────────────────────────────────────────────────────────
# Functional-API utility layers
# ─────────────────────────────────────────────────────────────────────────────

class GetReal(tf.keras.layers.Layer):
    """Extract the real part of a complex64 tensor → float32."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._autocast = False   # don't cast complex64 → float32 before call()

    def call(self, x):
        return tf.math.real(x)


class GetImag(tf.keras.layers.Layer):
    """Extract the imaginary part of a complex64 tensor → float32."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._autocast = False

    def call(self, x):
        return tf.math.imag(x)


class ToComplex(tf.keras.layers.Layer):
    """Combine two float32 tensors [r, i] into a complex64 tensor."""
    def call(self, inputs):
        r, i = inputs
        return tf.complex(r, i)


class ComplexAdd(tf.keras.layers.Layer):
    """Element-wise add two complex64 tensors: ComplexAdd()([a, b])."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._autocast = False

    def call(self, inputs):
        a, b = inputs
        return a + b


class ComplexConcat(tf.keras.layers.Layer):
    """Concatenate a list of complex64 tensors along `axis`.

    Applied independently to real and imaginary parts.
    Usage:  z = ComplexConcat(axis=4)([x1, x2, x3])
    """
    def __init__(self, axis=-1, **kwargs):
        super().__init__(**kwargs)
        self._autocast = False
        self.axis = axis

    def call(self, inputs):
        reals = tf.concat([tf.math.real(t) for t in inputs], axis=self.axis)
        imags = tf.concat([tf.math.imag(t) for t in inputs], axis=self.axis)
        return tf.complex(reals, imags)


class ComplexCrossBranchAttentionFusion(tf.keras.layers.Layer):
    """
    Fuse three complex Conv3D branches with lightweight branch attention.

    At each spatial/polarimetric location, the three branch feature vectors are
    treated as three tokens. Attention is computed across this small branch axis
    only, avoiding the huge spatial-token attention matrix that can exhaust GPU
    RAM in Colab. The result still lets spatial, polarimetric, and joint
    branches exchange information before fusion.
    """
    def __init__(self, output_channels=24, attention_dim=None, **kwargs):
        super().__init__(**kwargs)
        self._autocast = False
        self.output_channels = output_channels
        self.attention_dim = attention_dim

    def build(self, input_shape):
        if len(input_shape) != 3:
            raise ValueError(
                "ComplexCrossBranchAttentionFusion expects exactly three "
                "branch tensors."
            )

        branch_dim = int(input_shape[0][-1])
        attn_dim = self.attention_dim or branch_dim
        out_channels = self.output_channels or branch_dim * len(input_shape)
        self._out_channels = int(out_channels)
        self._scale = tf.cast(tf.math.sqrt(tf.cast(attn_dim, tf.float32)), tf.float32)

        self.q_layers = [
            ComplexDense(attn_dim, use_bias=False, name=f"branch_{i}_q")
            for i in range(3)
        ]
        self.k_layers = [
            ComplexDense(attn_dim, use_bias=False, name=f"branch_{i}_k")
            for i in range(3)
        ]
        self.v_layers = [
            ComplexDense(attn_dim, use_bias=False, name=f"branch_{i}_v")
            for i in range(3)
        ]
        self.output_projection = ComplexDense(
            self._out_channels, name="branch_fusion_projection"
        )
        self.update_projection = ComplexDense(
            branch_dim, use_bias=False, name="branch_update_projection"
        )
        self.branch_logits = self.add_weight(
            name="branch_logits",
            shape=(3,),
            initializer="zeros",
            dtype=tf.float32,
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        branch_stack = tf.stack(inputs, axis=-2)  # (..., branches=3, channels)
        queries = tf.stack([self.q_layers[i](inputs[i]) for i in range(3)], axis=-2)
        keys = tf.stack([self.k_layers[i](inputs[i]) for i in range(3)], axis=-2)
        values = tf.stack([self.v_layers[i](inputs[i]) for i in range(3)], axis=-2)

        q_shape = tf.shape(queries)
        attn_dim = q_shape[-1]
        flat_queries = tf.reshape(queries, [-1, 3, attn_dim])
        flat_keys = tf.reshape(keys, [-1, 3, attn_dim])
        flat_values = tf.reshape(values, [-1, 3, attn_dim])

        logits = tf.matmul(flat_queries, flat_keys, adjoint_b=True)
        logits = tf.math.real(logits) / self._scale

        self_mask = tf.cast(tf.eye(3), tf.bool)
        logits = tf.where(self_mask, tf.constant(-1.0e9, logits.dtype), logits)
        weights = tf.nn.softmax(logits, axis=-1)
        attended = tf.matmul(tf.cast(weights, tf.complex64), flat_values)
        attended = tf.reshape(attended, q_shape)
        attended = self.update_projection(attended)
        updated = branch_stack + attended

        branch_weights = tf.nn.softmax(self.branch_logits)
        branch_weights = tf.reshape(branch_weights, [1, 1, 1, 1, 3, 1])
        fused = tf.reduce_sum(
            updated * tf.cast(branch_weights, tf.complex64),
            axis=-2,
        )

        projected = self.output_projection(fused)
        return projected

    def get_config(self):
        config = super().get_config()
        config.update({
            "output_channels": self.output_channels,
            "attention_dim": self.attention_dim,
        })
        return config


class ComplexTranspose(tf.keras.layers.Layer):
    """Transpose a complex64 tensor (applied to real/imag independently).

    Usage:  y = ComplexTranspose(perm=[0, 2, 1, 3])(x)
    """
    def __init__(self, perm, **kwargs):
        super().__init__(**kwargs)
        self._autocast = False
        self.perm = perm

    def call(self, x):
        return tf.complex(
            tf.transpose(tf.math.real(x), self.perm),
            tf.transpose(tf.math.imag(x), self.perm),
        )


class ComplexSplitSelect(tf.keras.layers.Layer):
    """Split a complex64 tensor and return ONE piece.

    The Functional API cannot handle a layer that returns a Python list, so
    each desired piece requires its own layer instance.

    Parameters
    ----------
    splits : int | list[int]   → passed to tf.split num_or_size_splits
    axis   : int               → axis along which to split
    index  : int               → which piece to return (0-based)

    Usage:
        x_h = ComplexSplitSelect([h, w], axis=1, index=0)(y)
        x_w = ComplexSplitSelect([h, w], axis=1, index=1)(y)
    """
    def __init__(self, splits, axis, index, **kwargs):
        super().__init__(**kwargs)
        self._autocast = False
        self.splits = splits
        self.axis   = axis
        self.index  = index

    def call(self, x):
        parts_r = tf.split(tf.math.real(x), self.splits, axis=self.axis)
        parts_i = tf.split(tf.math.imag(x), self.splits, axis=self.axis)
        return tf.complex(parts_r[self.index], parts_i[self.index])


class ComplexReshape(tf.keras.layers.Layer):
    """Reshape a complex64 tensor (applied to real/imag independently).

    Usage:  y = ComplexReshape((h, w, c))(x)
    """
    def __init__(self, target_shape, **kwargs):
        super().__init__(**kwargs)
        self._autocast = False
        self.target_shape = tuple(target_shape)

    def call(self, x):
        r = tf.reshape(tf.math.real(x), (-1,) + self.target_shape)
        i = tf.reshape(tf.math.imag(x), (-1,) + self.target_shape)
        return tf.complex(r, i)


# ─────────────────────────────────────────────────────────────────────────────
# Complex-valued computational layers
# ─────────────────────────────────────────────────────────────────────────────

class ComplexConv2D(tf.keras.layers.Layer):
    """Complex-valued 2-D convolution.

    W⊛x = (W_r⊛x_r − W_i⊛x_i) + j(W_r⊛x_i + W_i⊛x_r)

    Two real Conv2D sub-layers share the same spatial kernel shape but have
    independent weight tensors W_r and W_i.
    """
    def __init__(self, filters, kernel_size, strides=(1, 1),
                 padding='valid', activation=None, use_bias=True, **kwargs):
        super().__init__(**kwargs)
        self._autocast = False   # ← prevent complex64 → float32 auto-cast
        ks = kernel_size if isinstance(kernel_size, (tuple, list)) else (kernel_size, kernel_size)
        self.filters   = filters
        self._act      = activation
        self._use_bias = use_bias
        # Sublayers are explicitly float32 — they only ever receive real/imag parts
        self._conv_r   = tf.keras.layers.Conv2D(
            filters, ks, strides=strides, padding=padding,
            use_bias=False, dtype=tf.float32)
        self._conv_i   = tf.keras.layers.Conv2D(
            filters, ks, strides=strides, padding=padding,
            use_bias=False, dtype=tf.float32)

    def build(self, input_shape):
        if self._use_bias:
            self._b_r = self.add_weight(
                shape=(self.filters,), initializer='zeros', name='bias_r',
                dtype=tf.float32)
            self._b_i = self.add_weight(
                shape=(self.filters,), initializer='zeros', name='bias_i',
                dtype=tf.float32)
        super().build(input_shape)

    def call(self, inputs):
        x_r, x_i = tf.math.real(inputs), tf.math.imag(inputs)
        out_r = self._conv_r(x_r) - self._conv_i(x_i)
        out_i = self._conv_r(x_i) + self._conv_i(x_r)
        if self._use_bias:
            out_r, out_i = out_r + self._b_r, out_i + self._b_i
        return _apply_activation(tf.complex(out_r, out_i), self._act)


class ComplexConv3D(tf.keras.layers.Layer):
    """Complex-valued 3-D convolution — same maths as ComplexConv2D."""
    def __init__(self, filters, kernel_size, strides=(1, 1, 1),
                 padding='valid', activation=None, use_bias=True, **kwargs):
        super().__init__(**kwargs)
        self._autocast = False
        ks = kernel_size if isinstance(kernel_size, (tuple, list)) else (kernel_size,) * 3
        self.filters   = filters
        self._act      = activation
        self._use_bias = use_bias
        self._conv_r   = tf.keras.layers.Conv3D(
            filters, ks, strides=strides, padding=padding,
            use_bias=False, dtype=tf.float32)
        self._conv_i   = tf.keras.layers.Conv3D(
            filters, ks, strides=strides, padding=padding,
            use_bias=False, dtype=tf.float32)

    def build(self, input_shape):
        if self._use_bias:
            self._b_r = self.add_weight(
                shape=(self.filters,), initializer='zeros', name='bias_r',
                dtype=tf.float32)
            self._b_i = self.add_weight(
                shape=(self.filters,), initializer='zeros', name='bias_i',
                dtype=tf.float32)
        super().build(input_shape)

    def call(self, inputs):
        x_r, x_i = tf.math.real(inputs), tf.math.imag(inputs)
        out_r = self._conv_r(x_r) - self._conv_i(x_i)
        out_i = self._conv_r(x_i) + self._conv_i(x_r)
        if self._use_bias:
            out_r, out_i = out_r + self._b_r, out_i + self._b_i
        return _apply_activation(tf.complex(out_r, out_i), self._act)


class ComplexDense(tf.keras.layers.Layer):
    """Complex-valued fully-connected layer.

    Hermitian matrix-vector product via two real Dense sub-layers.
    """
    def __init__(self, units, activation=None, use_bias=True, **kwargs):
        super().__init__(**kwargs)
        self._autocast = False
        self.units     = units
        self._act      = activation
        self._use_bias = use_bias
        self._dense_r  = tf.keras.layers.Dense(units, use_bias=False, dtype=tf.float32)
        self._dense_i  = tf.keras.layers.Dense(units, use_bias=False, dtype=tf.float32)

    def build(self, input_shape):
        if self._use_bias:
            self._b_r = self.add_weight(
                shape=(self.units,), initializer='zeros', name='bias_r',
                dtype=tf.float32)
            self._b_i = self.add_weight(
                shape=(self.units,), initializer='zeros', name='bias_i',
                dtype=tf.float32)
        super().build(input_shape)

    def call(self, inputs):
        x_r, x_i = tf.math.real(inputs), tf.math.imag(inputs)
        out_r = self._dense_r(x_r) - self._dense_i(x_i)
        out_i = self._dense_r(x_i) + self._dense_i(x_r)
        if self._use_bias:
            out_r, out_i = out_r + self._b_r, out_i + self._b_i
        return _apply_activation(tf.complex(out_r, out_i), self._act)


class ComplexDropout(tf.keras.layers.Layer):
    """Dropout for complex64 tensors.

    A single binary mask is applied to both real and imaginary parts so that
    entire complex units are dropped (not just one component).
    Uses inverted dropout: kept values are scaled by 1 / (1 - rate).
    """
    def __init__(self, rate, **kwargs):
        super().__init__(**kwargs)
        self._autocast = False
        self.rate = rate

    def call(self, inputs, training=False):
        if not training or self.rate == 0.0:
            return inputs
        x_r       = tf.math.real(inputs)
        keep_prob = 1.0 - self.rate
        mask      = tf.cast(
            tf.random.uniform(tf.shape(x_r)) < keep_prob, tf.float32
        ) / keep_prob
        return tf.complex(x_r * mask, tf.math.imag(inputs) * mask)


class ComplexFlatten(tf.keras.layers.Layer):
    """Flatten all spatial/channel dims while preserving complex64 dtype."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._autocast = False
        # Create sublayers here, NOT inside call() — recreating layers on every
        # forward pass causes weight and graph-tracing issues.
        self._flatten_r = tf.keras.layers.Flatten(dtype=tf.float32)
        self._flatten_i = tf.keras.layers.Flatten(dtype=tf.float32)

    def call(self, inputs):
        return tf.complex(
            self._flatten_r(tf.math.real(inputs)),
            self._flatten_i(tf.math.imag(inputs)),
        )


class ComplexAvgPooling2D(tf.keras.layers.Layer):
    """2-D average pooling applied independently to real and imaginary parts."""
    def __init__(self, pool_size=(2, 2), strides=None,
                 padding='valid', data_format=None, **kwargs):
        super().__init__(**kwargs)
        self._autocast = False
        kw = dict(pool_size=pool_size, strides=strides,
                  padding=padding, data_format=data_format,
                  dtype=tf.float32)
        self._pool_r = tf.keras.layers.AveragePooling2D(**kw)
        self._pool_i = tf.keras.layers.AveragePooling2D(**kw)

    def call(self, inputs):
        return tf.complex(
            self._pool_r(tf.math.real(inputs)),
            self._pool_i(tf.math.imag(inputs)),
        )


class ComplexBatchNormalization(tf.keras.layers.Layer):
    """Naïve complex batch normalisation: BN applied to real/imag independently."""
    def __init__(self, trainable=True, **kwargs):
        super().__init__(trainable=trainable, **kwargs)
        self._autocast = False
        self._bn_r = tf.keras.layers.BatchNormalization(
            trainable=trainable, dtype=tf.float32)
        self._bn_i = tf.keras.layers.BatchNormalization(
            trainable=trainable, dtype=tf.float32)

    def call(self, inputs, training=None):
        return tf.complex(
            self._bn_r(tf.math.real(inputs), training=training),
            self._bn_i(tf.math.imag(inputs), training=training),
        )
