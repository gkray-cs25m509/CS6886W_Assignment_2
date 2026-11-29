
"""
Genuine GPU-resident INT8 weight compression for MobileNetV2.

INT8 weights and FP32 scales remain resident on the GPU.
Weights are reconstructed layer by layer for FP32 computation.

Important:
- This implements compressed weight storage.
- It does not implement native INT8 arithmetic.
- Activations remain FP32.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import build_mobilenetv2


class GPUResidentINT8MobileNetV2:
    """
    MobileNetV2 inference using GPU-resident INT8 parameters.

    Parameters
    ----------
    quantized_weights : dict
        Parameter-name to INT8 CUDA tensor mapping.
    scales : dict
        Parameter-name to FP32 CUDA scale mapping.
    buffers : dict
        Model buffers, including BatchNorm running statistics.
    device : str
        Inference device.
    """

    def __init__(
        self,
        quantized_weights,
        scales,
        buffers,
        device="cuda",
    ):
        self.weights = quantized_weights
        self.scales = scales
        self.buffers = buffers
        self.device = torch.device(device)

        if len(self.weights) != len(self.scales):
            raise ValueError("Weight and scale counts do not match.")

        for name, tensor in self.weights.items():
            if tensor.dtype != torch.int8:
                raise TypeError(f"{name} is not INT8.")

            if not tensor.is_cuda:
                raise ValueError(f"{name} is not resident on CUDA.")

            if name not in self.scales:
                raise KeyError(f"Missing scale for {name}.")

        for name, tensor in self.scales.items():
            if tensor.dtype != torch.float32:
                raise TypeError(f"Scale for {name} is not FP32.")

        for name, tensor in self.buffers.items():
            if not tensor.is_cuda:
                raise ValueError(f"Buffer {name} is not on CUDA.")

        # Architecture only; no trained FP32 checkpoint is loaded.
        self.architecture = build_mobilenetv2().cpu().eval()

        expected = {
            name for name, _ in self.architecture.named_parameters()
        }

        actual = set(self.weights.keys())

        if expected != actual:
            raise ValueError(
                f"Parameter mismatch. Missing: {expected - actual}; "
                f"Unexpected: {actual - expected}"
            )

    def weight(self, name):
        """Reconstruct one parameter tensor on demand."""
        return self.weights[name].to(torch.float32) * self.scales[name]

    def conv(self, x, module, prefix):
        """Execute one convolution using reconstructed weights."""
        w = self.weight(prefix + ".weight")

        bias_name = prefix + ".bias"
        b = (
            self.weight(bias_name)
            if bias_name in self.weights else None
        )

        y = F.conv2d(
            x,
            w,
            b,
            stride=module.stride,
            padding=module.padding,
            dilation=module.dilation,
            groups=module.groups,
        )

        del w, b
        return y

    def bn(self, x, module, prefix):
        """Execute BatchNorm using reconstructed affine parameters."""
        weight = self.weight(prefix + ".weight")
        bias = self.weight(prefix + ".bias")

        return F.batch_norm(
            x,
            self.buffers[prefix + ".running_mean"],
            self.buffers[prefix + ".running_var"],
            weight,
            bias,
            training=False,
            momentum=module.momentum,
            eps=module.eps,
        )

    def run_sequential(self, x, module, prefix):
        """Recursively execute nested MobileNetV2 modules."""

        if isinstance(module, nn.Conv2d):
            return self.conv(x, module, prefix)

        if isinstance(module, nn.BatchNorm2d):
            return self.bn(x, module, prefix)

        if isinstance(module, nn.ReLU6):
            return F.relu6(x, inplace=False)

        if isinstance(module, (nn.Identity, nn.Dropout)):
            return x

        children = list(module.named_children())

        if children:
            for child_name, child in children:
                child_prefix = f"{prefix}.{child_name}"
                x = self.run_sequential(
                    x, child, child_prefix
                )
            return x

        raise TypeError(
            f"Unsupported module: {prefix} ({type(module)})"
        )

    @torch.inference_mode()
    def forward(self, x):
        """Run MobileNetV2 inference with layer-wise FP32 reconstruction."""

        x = self.run_sequential(
            x,
            self.architecture.features[0],
            "features.0",
        )

        for index in range(1, 18):
            block = self.architecture.features[index]
            residual = x

            x = self.run_sequential(
                x,
                block.conv,
                f"features.{index}.conv",
            )

            if block.use_res_connect:
                x = x + residual

        x = self.run_sequential(
            x,
            self.architecture.features[18],
            "features.18",
        )

        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)

        return F.linear(
            x,
            self.weight("classifier.1.weight"),
            self.weight("classifier.1.bias"),
        )


def unique_tensor_storage_bytes(tensors):
    """
    Count unique underlying tensor storage bytes.

    Avoids double-counting tensors that share the same storage.
    """
    seen = set()
    total = 0

    for tensor in tensors:
        storage = tensor.untyped_storage()

        key = (
            tensor.device.type,
            tensor.device.index,
            storage.data_ptr(),
        )

        if key not in seen:
            seen.add(key)
            total += storage.nbytes()

    return total


def audit_gpu_storage(weights, scales, buffers):
    """Return actual unique GPU tensor storage measurements."""

    weight_bytes = unique_tensor_storage_bytes(
        list(weights.values())
    )

    scale_bytes = unique_tensor_storage_bytes(
        list(scales.values())
    )

    buffer_bytes = unique_tensor_storage_bytes(
        list(buffers.values())
    )

    total_bytes = weight_bytes + scale_bytes + buffer_bytes

    return {
        "weight_bytes": weight_bytes,
        "scale_bytes": scale_bytes,
        "buffer_bytes": buffer_bytes,
        "total_bytes": total_bytes,
        "total_mib": total_bytes / (1024 ** 2),
        "weight_tensor_count": len(weights),
        "scale_tensor_count": len(scales),
        "buffer_tensor_count": len(buffers),
    }
