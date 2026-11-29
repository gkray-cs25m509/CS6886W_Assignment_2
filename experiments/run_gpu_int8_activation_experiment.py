
import argparse
import gc
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.model import build_mobilenetv2
from src.dataset import build_dataloaders
from src.activation_compression import (
    forward_with_int8_activations,
    capture_gpu_resident_activations,
    activation_compression_report,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate GPU-resident INT8 MobileNetV2 activations."
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/mobilenetv2_baseline_best.pth",
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Directory containing CIFAR-10 data.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/csv",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this GPU activation experiment."
        )

    device = torch.device("cuda")
    checkpoint_path = REPO / args.checkpoint
    output_dir = REPO / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    print("=" * 65)
    print("GPU-RESIDENT INT8 ACTIVATION EXPERIMENT")
    print("=" * 65)
    print("Device:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Checkpoint:", checkpoint_path)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # Load the trained baseline checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    state_dict = checkpoint.get(
        "model_state_dict", checkpoint
    )

    model = build_mobilenetv2().to(device)
    model.load_state_dict(state_dict)
    model.eval()

    print("Checkpoint epoch:", checkpoint.get("epoch", "unknown"))
    print("Validation accuracy:",
          checkpoint.get("val_accuracy", "unknown"))

    del checkpoint, state_dict
    gc.collect()
    torch.cuda.empty_cache()

    # Load the deterministic CIFAR-10 test loader.
    _, _, test_loader, _ = build_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        download=False,
    )

    # Capture persistent INT8 activation representations
    # using one representative test batch.
    sample_images, _ = next(iter(test_loader))
    sample_images = sample_images.to(device)

    torch.cuda.synchronize()
    memory_before_capture = torch.cuda.memory_allocated(device)

    quantized_activations, activation_scales = (
        capture_gpu_resident_activations(model, sample_images)
    )

    torch.cuda.synchronize()
    memory_after_capture = torch.cuda.memory_allocated(device)

    activation_report = activation_compression_report(
        quantized_activations,
        activation_scales,
    )

    fp32_activation_bytes = sum(
        tensor.numel() * 4
        for tensor in [
            # The feature-stage output shapes are represented
            # by the corresponding INT8 tensors.
            # FP32 uses four bytes per element.
            q_tensor for q_tensor in quantized_activations
        ]
    )

    int8_activation_bytes = activation_report[
        "int8_payload_bytes"
    ]

    scale_metadata_bytes = activation_report[
        "scale_metadata_bytes"
    ]

    compressed_activation_bytes = activation_report[
        "total_compressed_bytes"
    ]

    activation_compression_ratio = (
        fp32_activation_bytes / compressed_activation_bytes
    )

    activation_storage_reduction = (
        1.0 - compressed_activation_bytes / fp32_activation_bytes
    ) * 100.0

    print("\nGPU-resident activation representation:")
    for key, value in activation_report.items():
        print(f"{key}: {value}")

    print("FP32 equivalent bytes:", fp32_activation_bytes)
    print("Compression ratio:", activation_compression_ratio)
    print("Storage reduction (%):", activation_storage_reduction)

    print(
        "CUDA allocation increase during capture (MiB):",
        (memory_after_capture - memory_before_capture) / 1024**2,
    )

    # Release the retained representation before full-set evaluation.
    quantized_activations.clear()
    activation_scales.clear()
    del quantized_activations, activation_scales
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    del sample_images
    gc.collect()

    # Warm up both inference paths.
    sample_images, _ = next(iter(test_loader))
    sample_images = sample_images.to(device)

    with torch.inference_mode():
        for _ in range(3):
            model(sample_images)
            forward_with_int8_activations(model, sample_images)

    torch.cuda.synchronize()
    del sample_images
    gc.collect()

    # Full CIFAR-10 test evaluation.
    fp32_correct = 0
    int8_correct = 0
    prediction_matches = 0
    total = 0

    fp32_loss_sum = 0.0
    int8_loss_sum = 0.0

    max_logit_difference = 0.0
    sum_logit_difference = 0.0
    total_logits = 0

    torch.cuda.reset_peak_memory_stats(device)
    memory_before_inference = torch.cuda.memory_allocated(device)

    start_time = time.perf_counter()

    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            fp32_logits = model(images)

            int8_logits = forward_with_int8_activations(
                model, images
            )

            fp32_loss_sum += F.cross_entropy(
                fp32_logits, labels, reduction="sum"
            ).item()

            int8_loss_sum += F.cross_entropy(
                int8_logits, labels, reduction="sum"
            ).item()

            fp32_predictions = fp32_logits.argmax(dim=1)
            int8_predictions = int8_logits.argmax(dim=1)

            fp32_correct += (
                fp32_predictions == labels
            ).sum().item()

            int8_correct += (
                int8_predictions == labels
            ).sum().item()

            prediction_matches += (
                fp32_predictions == int8_predictions
            ).sum().item()

            differences = (fp32_logits - int8_logits).abs()

            max_logit_difference = max(
                max_logit_difference,
                differences.max().item(),
            )

            sum_logit_difference += differences.sum().item()
            total_logits += differences.numel()
            total += labels.size(0)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time

    peak_memory = torch.cuda.max_memory_allocated(device)
    memory_after_inference = torch.cuda.memory_allocated(device)

    fp32_accuracy = 100.0 * fp32_correct / total
    int8_accuracy = 100.0 * int8_correct / total

    result = {
        "experiment": "GPU_resident_INT8_activations",
        "device": torch.cuda.get_device_name(0),
        "pytorch_version": torch.__version__,
        "test_images": total,
        "fp32_accuracy_percent": fp32_accuracy,
        "int8_accuracy_percent": int8_accuracy,
        "accuracy_difference_percentage_points": (
            int8_accuracy - fp32_accuracy
        ),
        "fp32_average_loss": fp32_loss_sum / total,
        "int8_average_loss": int8_loss_sum / total,
        "prediction_agreement_percent": (
            100.0 * prediction_matches / total
        ),
        "max_logit_difference": max_logit_difference,
        "mean_logit_difference": (
            sum_logit_difference / total_logits
        ),
        "activation_stage_count": activation_report[
            "activation_tensors"
        ],
        "fp32_activation_bytes": fp32_activation_bytes,
        "int8_activation_bytes": int8_activation_bytes,
        "scale_metadata_bytes": scale_metadata_bytes,
        "compressed_activation_bytes": compressed_activation_bytes,
        "activation_compression_ratio": activation_compression_ratio,
        "activation_storage_reduction_percent": (
            activation_storage_reduction
        ),
        "memory_before_capture_bytes": memory_before_capture,
        "memory_after_capture_bytes": memory_after_capture,
        "memory_before_inference_bytes": memory_before_inference,
        "memory_after_inference_bytes": memory_after_inference,
        "peak_allocated_bytes": peak_memory,
        "peak_additional_bytes": (
            peak_memory - memory_before_inference
        ),
        "inference_time_seconds": elapsed,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }

    output_file = (
        output_dir / "gpu_int8_activation_reproducible_results.csv"
    )

    pd.DataFrame([result]).to_csv(output_file, index=False)

    print("\n" + "=" * 65)
    print("ACTIVATION EXPERIMENT RESULTS")
    print("=" * 65)

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nSaved:", output_file)


if __name__ == "__main__":
    main()
