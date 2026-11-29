
"""
GPU-resident INT8 activation compression for MobileNetV2.

Activations are quantized using symmetric, per-tensor INT8 quantization.
The quantized representation and its FP32 scale are retained on the
original device.

Note:
    The inference helper dequantizes each feature-stage output to FP32
    before passing it to the next stage. It does not implement native
    INT8 arithmetic kernels.
"""

import torch
import torch.nn.functional as F


def quantize_activation(tensor):
    """
    Quantize a floating-point activation tensor to signed INT8.

    Returns:
        quantized: INT8 tensor on the original device.
        scale: FP32 scalar tensor on the original device.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("Input must be a torch.Tensor")

    if not tensor.is_floating_point():
        raise TypeError("Activation input must be floating point")

    max_abs = tensor.detach().abs().amax()
    scale = torch.clamp(max_abs / 127.0, min=1e-12)

    quantized = torch.round(tensor / scale)
    quantized = quantized.clamp(-127, 127).to(torch.int8)

    return quantized, scale


def dequantize_activation(quantized, scale):
    """
    Reconstruct an FP32 activation tensor from INT8 values.
    """
    if quantized.dtype != torch.int8:
        raise TypeError("Expected an INT8 tensor")

    return quantized.to(torch.float32) * scale


def forward_with_int8_activations(model, inputs):
    """
    Run MobileNetV2 while quantizing each complete feature-stage output.

    Each stage output is quantized to INT8 and immediately reconstructed
    to FP32 before the next stage.

    This preserves the model's feature-stage execution structure while
    simulating INT8 activation representation.
    """
    x = inputs

    for stage in model.features:
        x = stage(x)
        quantized, scale = quantize_activation(x)
        x = dequantize_activation(quantized, scale)

    x = F.adaptive_avg_pool2d(x, (1, 1))
    x = torch.flatten(x, 1)
    x = model.classifier(x)

    return x


def capture_gpu_resident_activations(model, inputs):
    """
    Capture all MobileNetV2 feature-stage outputs as GPU INT8 tensors.

    Returns:
        quantized_activations: list of INT8 CUDA tensors.
        scales: list of FP32 CUDA scale tensors.

    This function is intended for persistent representation and storage
    audits. It retains all stage outputs simultaneously.
    """
    if not inputs.is_cuda:
        raise ValueError("Inputs must be on CUDA for this GPU audit")

    quantized_activations = []
    scales = []
    hooks = []

    def make_hook():
        def hook(module, module_inputs, output):
            if not isinstance(output, torch.Tensor):
                return

            quantized, scale = quantize_activation(output.detach())
            quantized_activations.append(quantized)
            scales.append(scale)
        return hook

    try:
        for stage in model.features:
            hooks.append(stage.register_forward_hook(make_hook()))

        with torch.no_grad():
            _ = model(inputs)

    finally:
        for hook_handle in hooks:
            hook_handle.remove()

    return quantized_activations, scales


def activation_storage_bytes(tensors):
    """
    Count unique underlying tensor storage in bytes.
    """
    seen = set()
    total_bytes = 0

    for tensor in tensors:
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())

        if key not in seen:
            seen.add(key)
            total_bytes += storage.nbytes()

    return total_bytes


def activation_compression_report(quantized_activations, scales):
    """
    Return activation representation storage statistics.
    """
    int8_bytes = activation_storage_bytes(quantized_activations)
    scale_bytes = activation_storage_bytes(scales)

    return {
        "activation_tensors": len(quantized_activations),
        "int8_payload_bytes": int8_bytes,
        "scale_metadata_bytes": scale_bytes,
        "total_compressed_bytes": int8_bytes + scale_bytes,
        "all_activations_cuda": all(
            tensor.is_cuda for tensor in quantized_activations
        ),
        "all_activations_int8": all(
            tensor.dtype == torch.int8
            for tensor in quantized_activations
        ),
        "all_scales_cuda": all(
            scale.is_cuda for scale in scales
        ),
    }
