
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
from src.quantization import custom_symmetric_quantize
from src.in_memory_compression import (
    GPUResidentINT8MobileNetV2,
    audit_gpu_storage,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate genuine GPU-resident INT8 MobileNetV2."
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
            "CUDA is required for this GPU-resident experiment."
        )

    device = torch.device("cuda")
    checkpoint_path = REPO / args.checkpoint
    output_dir = REPO / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    print("=" * 65)
    print("GPU-RESIDENT INT8 MOBILENETV2 EXPERIMENT")
    print("=" * 65)
    print("Device:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Checkpoint:", checkpoint_path)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # Load checkpoint on CPU.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    state_dict = checkpoint.get(
        "model_state_dict", checkpoint
    )

    architecture = build_mobilenetv2().cpu().eval()
    architecture.load_state_dict(state_dict)

    # Quantize parameters and transfer INT8 tensors to GPU.
    quantized_weights = {}
    scales = {}

    for name, parameter in architecture.named_parameters():
        quantized, scale = custom_symmetric_quantize(
            parameter.detach().cpu(), 8
        )

        quantized_weights[name] = (
            quantized.to(torch.int8).to(device)
        )
        scales[name] = torch.tensor(
            scale, dtype=torch.float32, device=device
        )

    # Preserve model buffers on GPU.
    buffers = {
        name: tensor.detach().to(device).clone()
        for name, tensor in architecture.named_buffers()
    }

    del architecture, checkpoint, state_dict
    gc.collect()
    torch.cuda.empty_cache()

    # Construct the compressed inference model.
    model = GPUResidentINT8MobileNetV2(
        quantized_weights,
        scales,
        buffers,
        device=device,
    )

    storage = audit_gpu_storage(
        quantized_weights, scales, buffers
    )

    print("\nGPU tensor storage:")
    for key, value in storage.items():
        print(f"{key}: {value}")

    # Load the deterministic CIFAR-10 test loader.
    _, _, test_loader, _ = build_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        download=False,
    )

    model.architecture.eval()

    # Warm-up.
    sample_images, _ = next(iter(test_loader))
    sample_images = sample_images.to(device)

    with torch.inference_mode():
        for _ in range(5):
            model.forward(sample_images)

    torch.cuda.synchronize()

    # Measure inference memory and time.
    memory_before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    correct = 0
    total = 0
    total_loss = 0.0
    elapsed = 0.0

    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            start = time.perf_counter()
            outputs = model.forward(images)
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - start

            total_loss += F.cross_entropy(
                outputs, labels, reduction="sum"
            ).item()

            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()

            total += labels.size(0)

    torch.cuda.synchronize()

    peak_memory = torch.cuda.max_memory_allocated()
    memory_after = torch.cuda.memory_allocated()

    accuracy = 100.0 * correct / total
    average_loss = total_loss / total

    result = {
        "experiment": "GPU_resident_INT8_layerwise",
        "device": torch.cuda.get_device_name(0),
        "pytorch_version": torch.__version__,
        "test_images": total,
        "correct_predictions": correct,
        "accuracy_percent": accuracy,
        "average_loss": average_loss,
        "weight_bytes": storage["weight_bytes"],
        "scale_bytes": storage["scale_bytes"],
        "buffer_bytes": storage["buffer_bytes"],
        "total_tensor_bytes": storage["total_bytes"],
        "total_tensor_mib": storage["total_mib"],
        "memory_before_inference_bytes": memory_before,
        "memory_after_inference_bytes": memory_after,
        "peak_allocated_bytes": peak_memory,
        "peak_additional_bytes": peak_memory - memory_before,
        "inference_time_seconds": elapsed,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }

    output_file = output_dir / "gpu_int8_reproducible_results.csv"
    pd.DataFrame([result]).to_csv(output_file, index=False)

    print("\n" + "=" * 65)
    print("EXPERIMENT RESULTS")
    print("=" * 65)

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nSaved:", output_file)


if __name__ == "__main__":
    main()
