"""
net_flops.py  —  Keras 3 compatible FLOP estimator
Original by Christos Kyrkou, PhD (2019). Updated for Keras 3 compatibility.

Root cause of AttributeError:
  Keras 2: l.input is a Tensor  → .get_shape() returns TensorShape → .as_list() works.
  Keras 3: l.input is already a plain list/tuple, or .shape returns a tuple directly.
  Fix: replaced all .get_shape()[...].as_list() calls with a single _shape() helper
  that normalises whatever Keras returns into a plain Python list.
"""


def _shape(tensor_or_shape, start=1, end=4):
    """
    Safely extract a shape slice from whatever Keras hands us.

    Handles:
      - Keras 2 Tensor   → .get_shape() → TensorShape → slice → .as_list()
      - Keras 3 tuple    → direct slice
      - Already a list   → direct slice
    Returns a list of ints (None for dynamic dims).
    """
    # If it's a real tensor-like object with .shape
    if hasattr(tensor_or_shape, 'shape'):
        s = tensor_or_shape.shape
    elif hasattr(tensor_or_shape, 'get_shape'):
        s = tensor_or_shape.get_shape()
    else:
        s = tensor_or_shape

    # Normalise to a plain list
    if hasattr(s, 'as_list'):
        s = s.as_list()
    else:
        s = list(s)

    return s[start:end]


def net_flops(model, table=False):
    if table:
        print('%25s | %16s | %16s | %16s | %16s | %6s | %6s' % (
            'Layer Name', 'Input Shape', 'Output Shape',
            'Kernel Size', 'Filters', 'Strides', 'FLOPS'))
        print('-' * 170)

    t_flops = 0
    t_macc  = 0
    out_vec = 1   # tracks flattened size for subsequent Dense layers

    for l in model.layers:
        o_shape = ['', '', '']
        i_shape = ['', '', '']
        strides = [1, 1]
        ks      = [0, 0]
        filters = [0, 0]
        flops   = 0
        macc    = 0
        name    = l.name

        ltype = str(type(l))   # use type string — more reliable than layer name

        try:
            if 'InputLayer' in ltype:
                i_shape = _shape(l.output, 1, 4)
                o_shape = i_shape

            elif 'Reshape' in ltype:
                i_shape = _shape(l.input,  1, 4)
                o_shape = _shape(l.output, 1, 4)

            elif any(k in ltype for k in ('Add', 'Maximum', 'Concatenate')):
                inp = l.input if isinstance(l.input, (list, tuple)) else [l.input]
                i_shape = _shape(inp[0], 1, 4) + [len(inp)]
                o_shape = _shape(l.output, 1, 4)
                flops   = (len(inp) - 1) * (i_shape[0] or 0) * (i_shape[1] or 0) * (i_shape[2] or 0)

            elif 'Average' in ltype and 'pool' not in ltype.lower():
                inp = l.input if isinstance(l.input, (list, tuple)) else [l.input]
                i_shape = _shape(inp[0], 1, 4) + [len(inp)]
                o_shape = _shape(l.output, 1, 4)
                flops   = len(inp) * (i_shape[0] or 0) * (i_shape[1] or 0) * (i_shape[2] or 0)

            elif 'BatchNormalization' in ltype:
                i_shape = _shape(l.input,  1, 4)
                o_shape = _shape(l.output, 1, 4)
                bflops  = 1
                for v in i_shape:
                    bflops *= (v or 1)
                flops = 0   # BN ops are cheap; kept at 0 as in original

            elif 'Activation' in ltype or 'activation' in name:
                i_shape = _shape(l.input,  1, 4)
                o_shape = _shape(l.output, 1, 4)
                flops   = 0

            elif 'pool' in ltype.lower() and 'global' not in ltype.lower():
                i_shape = _shape(l.input, 1, 4)
                strides = list(l.strides)
                ks      = list(l.pool_size)
                s0, s1  = strides[0] or 1, strides[1] or 1
                h, w, c = i_shape[0] or 0, i_shape[1] or 0, i_shape[2] or 0
                flops   = (h // s0) * (w // s1) * ks[0] * ks[1] * c

            elif 'Flatten' in ltype:
                i_shape = _shape(l.input, 1, 4)
                out_vec = 1
                for v in i_shape:
                    out_vec *= (v or 1)
                o_shape = [out_vec]
                flops   = 0

            elif 'Dense' in ltype:
                raw = _shape(l.input, 1, 4)
                i_sz = raw[0] if (raw and raw[0] is not None) else out_vec
                o_shape = _shape(l.output, 1, 4)
                units   = o_shape[0] or 0
                flops   = 2 * units * i_sz
                macc    = flops // 2

            elif 'Padding' in ltype:
                flops = 0

            elif 'Global' in ltype:
                i_shape = _shape(l.input, 1, 4)
                h, w, c = i_shape[0] or 0, i_shape[1] or 0, i_shape[2] or 0
                flops   = h * w * c
                o_shape = [_shape(l.output, 1, 4), 1, 1]
                out_vec = o_shape

            elif 'Conv2D' in ltype and 'DepthwiseConv2D' not in ltype and 'SeparableConv2D' not in ltype:
                strides = list(l.strides)
                ks      = list(l.kernel_size)
                filters = l.filters
                i_shape = _shape(l.input,  1, 4)
                o_shape = _shape(l.output, 1, 4)
                if filters is None:
                    filters = i_shape[2] or 0
                s0, s1  = strides[0] or 1, strides[1] or 1
                h, w, c = i_shape[0] or 0, i_shape[1] or 0, i_shape[2] or 0
                flops   = 2 * filters * ks[0] * ks[1] * c * (h // s0) * (w // s1)
                macc    = flops // 2

            elif 'DepthwiseConv2D' in ltype and 'SeparableConv2D' not in ltype:
                strides = list(l.strides)
                ks      = list(l.kernel_size)
                filters = l.filters
                i_shape = _shape(l.input,  1, 4)
                o_shape = _shape(l.output, 1, 4)
                if filters is None:
                    filters = i_shape[2] or 0
                s0, s1  = strides[0] or 1, strides[1] or 1
                h, w, c = i_shape[0] or 0, i_shape[1] or 0, i_shape[2] or 0
                flops   = 2 * ks[0] * ks[1] * c * (h // s0) * (w // s1)
                macc    = flops // 2

        except Exception:
            # If a layer type is unsupported, skip it silently
            pass

        t_macc  += macc
        t_flops += flops

        if table:
            print('%25s | %16s | %16s | %16s | %16s | %6s | %5.4f' % (
                name, str(i_shape), str(o_shape),
                str(ks), str(filters), str(strides), flops))

    print(f'\nTotal FLOPS: {int(t_flops)}')
    print(f'Total MACCs: {int(t_macc)}')