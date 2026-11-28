
import numpy as np
import torch


def custom_symmetric_quantize(tensor, bits):
    """
    Symmetrically quantize a tensor using the requested bit width.

    Returns:
        quantized_tensor: Integer tensor represented as int32.
        scale: Quantization scale.
    """
    if bits not in (4, 8, 16):
        raise ValueError("Supported bit widths are 4, 8, and 16.")

    qmax = (2 ** (bits - 1)) - 1
    qmin = -(2 ** (bits - 1))

    max_abs = tensor.abs().max().item()

    scale = max_abs / qmax if max_abs > 0 else 1.0

    quantized_tensor = torch.round(tensor / scale)
    quantized_tensor = torch.clamp(quantized_tensor, qmin, qmax)
    quantized_tensor = quantized_tensor.to(torch.int32)

    return quantized_tensor, scale


def pack_int4(tensor):
    """Pack signed INT4 values into bytes using two's-complement nibbles."""
    values = tensor.detach().cpu().numpy().astype(np.int8).reshape(-1)

    if np.any(values < -8) or np.any(values > 7):
        raise ValueError("INT4 values must be in the range [-8, 7].")

    # Convert signed values to their four-bit two's-complement form.
    nibbles = values.astype(np.int16) & 0x0F

    # Pad odd-length arrays with a zero nibble.
    if len(nibbles) % 2:
        nibbles = np.append(nibbles, 0)

    packed = (nibbles[0::2] << 4) | nibbles[1::2]
    return packed.astype(np.uint8).tobytes()


def unpack_int4(packed_data, original_numel):
    """Unpack bytes into signed INT4 values."""
    packed = np.frombuffer(packed_data, dtype=np.uint8)

    values = np.empty(len(packed) * 2, dtype=np.int8)
    values[0::2] = (packed >> 4) & 0x0F
    values[1::2] = packed & 0x0F

    # Convert four-bit two's-complement values to signed integers.
    values = np.where(values >= 8, values - 16, values).astype(np.int8)

    return torch.from_numpy(values[:original_numel].copy())


def pack_int8(tensor):
    """Pack signed INT8 values into bytes."""
    values = tensor.detach().cpu().numpy().astype(np.int8).reshape(-1)
    return values.tobytes()


def unpack_int8(packed_data, original_shape):
    """Unpack bytes into a signed INT8 tensor."""
    values = np.frombuffer(packed_data, dtype=np.int8).copy()
    return torch.from_numpy(values.reshape(original_shape))


def pack_int16(tensor):
    """Pack signed INT16 values into bytes."""
    values = tensor.detach().cpu().numpy().astype(np.int16).reshape(-1)
    return values.tobytes()


def unpack_int16(packed_data, original_shape):
    """Unpack bytes into a signed INT16 tensor."""
    values = np.frombuffer(packed_data, dtype=np.int16).copy()
    return torch.from_numpy(values.reshape(original_shape))


def custom_activation_quantize(tensor, bits):
    """
    Quantize ReLU6 activation values to unsigned integer levels.

    The expected activation range is [0, 6].
    """
    if bits not in (4, 8, 16):
        raise ValueError("Supported bit widths are 4, 8, and 16.")

    qmax = (2 ** bits) - 1
    scale = 6.0 / qmax

    quantized = torch.round(tensor / scale)
    quantized = torch.clamp(quantized, 0, qmax)

    return quantized.to(torch.int32), scale
