import tensorflow as tf
from complex_layers import (
    ComplexConv2D, ComplexAvgPooling2D, ComplexBatchNormalization,
    ComplexTranspose, ComplexSplitSelect, ComplexConcat,
    cart_relu,
)


def CoordAtt_cmplx(x, reduction=8):
    """
    Complex-valued Coordinate Attention block.

    All operations that receive complex tensors use complex-safe wrapper layers
    with autocast disabled, so Keras does not silently cast complex64 to float32.
    """

    class _CoordAct(tf.keras.layers.Layer):
        """Cartesian hard-swish: x * relu6(x+3) / 6, applied to complex x."""
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._autocast = False

        def call(self, x):
            tmpx = cart_relu((x + 3), max_value=6) / 6
            return x * tmpx

    class _CoordAttMul(tf.keras.layers.Layer):
        """Element-wise multiply x by (a_h * a_w)."""
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._autocast = False

        def call(self, inputs):
            x, a_h, a_w = inputs
            return x * (a_h * a_w)

    x_shape = list(x.shape)
    [b, h, w, c] = x_shape

    x_h = ComplexAvgPooling2D(
        pool_size=(1, w), strides=(1, 1), data_format='channels_last'
    )(x)

    x_w = ComplexAvgPooling2D(
        pool_size=(h, 1), strides=(1, 1), data_format='channels_last'
    )(x)
    x_w = ComplexTranspose(perm=[0, 2, 1, 3])(x_w)

    y = ComplexConcat(axis=1)([x_h, x_w])

    mip = max(8, c // reduction)
    y = ComplexConv2D(
        filters=mip, kernel_size=(1, 1), strides=(1, 1), padding='valid'
    )(y)
    y = ComplexBatchNormalization(trainable=False)(y)
    y = _CoordAct()(y)

    x_h = ComplexSplitSelect([h, w], axis=1, index=0)(y)
    x_w = ComplexSplitSelect([h, w], axis=1, index=1)(y)
    x_w = ComplexTranspose(perm=[0, 2, 1, 3])(x_w)

    a_h = ComplexConv2D(
        filters=c, kernel_size=(1, 1), strides=(1, 1),
        padding='valid', activation='cart_sigmoid'
    )(x_h)
    a_w = ComplexConv2D(
        filters=c, kernel_size=(1, 1), strides=(1, 1),
        padding='valid', activation='cart_sigmoid'
    )(x_w)

    return _CoordAttMul()([x, a_h, a_w])
