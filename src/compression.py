
import torch

from src.quantization import (
    custom_symmetric_quantize,
    pack_int4,
    unpack_int4,
    pack_int8,
    unpack_int8,
    pack_int16,
    unpack_int16,
)


def compress_model_weights(model, bits=8):
    """
    Quantize and pack every model parameter independently.

    Returns a dictionary containing packed parameter data,
    per-tensor scales, original shapes, and bit-width metadata.
    """
    if bits not in (4, 8, 16):
        raise ValueError("Supported bit widths are 4, 8, and 16.")

    compressed = {}

    for name, parameter in model.named_parameters():
        original_tensor = parameter.detach().cpu()
        quantized, scale = custom_symmetric_quantize(
            original_tensor, bits
        )

        if bits == 4:
            packed_data = pack_int4(quantized)
        elif bits == 8:
            packed_data = pack_int8(quantized)
        else:
            packed_data = pack_int16(quantized)

        compressed[name] = {
            "packed_data": packed_data,
            "scale": scale,
            "shape": tuple(original_tensor.shape),
            "bits": bits,
            "numel": original_tensor.numel(),
        }

    return compressed


def decompress_model_weights(compressed):
    """
    Reconstruct approximate FP32 parameter tensors
    from the packed representation.
    """
    reconstructed = {}

    for name, item in compressed.items():
        bits = item["bits"]
        shape = item["shape"]
        numel = item["numel"]
        packed_data = item["packed_data"]

        if bits == 4:
            quantized = unpack_int4(packed_data, numel)
        elif bits == 8:
            quantized = unpack_int8(packed_data, shape)
        elif bits == 16:
            quantized = unpack_int16(packed_data, shape)
        else:
            raise ValueError(f"Unsupported bit width: {bits}")

        reconstructed[name] = (
            quantized.reshape(shape).to(torch.float32)
            * item["scale"]
        )

    return reconstructed


def packed_parameter_bytes(compressed):
    """Return the total packed parameter payload in bytes."""
    return sum(
        len(item["packed_data"])
        for item in compressed.values()
    )


def parameter_scale_bytes(compressed):
    """Estimate scale storage using one FP32 scale per parameter tensor."""
    return len(compressed) * 4
