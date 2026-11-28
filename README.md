# CS6886W Assignment 2: Profiling and Optimizing MobileNetV2

## 1. Project Overview

This project investigates model compression and memory representation techniques for MobileNetV2 trained on CIFAR-10.

The work evaluates the effect of different weight and activation precision configurations on:
- Classification accuracy
- Model parameter representation size
- Activation representation size
- Combined estimated storage requirements
- GPU memory usage

The implementation uses custom quantization and packing functions rather than built-in model compression APIs.

## 2. Model and Dataset

**Architecture:** MobileNetV2  
**Dataset:** CIFAR-10  
**Number of classes:** 10  
**Input resolution:** 32 × 32  
**Width multiplier:** 1.0  
**Dropout:** 0.2  
**Trainable parameter elements:** 2,236,682

The first convolutional layer uses stride (1, 1), adapting MobileNetV2 for CIFAR-10.

### Dataset split

| Split | Images |
|---|---:|
| Training | 45,000 |
| Validation | 5,000 |
| Test | 10,000 |

Training preprocessing:
- RandomCrop (32, padding=4)
- RandomHorizontalFlip
- ToTensor
- CIFAR-10 normalization

Validation and test preprocessing use tensor conversion and normalization without random augmentation.

Normalization mean: (0.4914, 0.4822, 0.4465)  
Normalization standard deviation: (0.2470, 0.2435, 0.2616)

## 3. Baseline Training Configuration

| Parameter | Value |
|---|---:|
| Epochs | 20 |
| Batch size | 128 |
| Optimizer | SGD |
| Learning rate | 0.05 |
| Momentum | 0.9 |
| Nesterov momentum | Enabled |
| Weight decay | 0.0005 |
| Scheduler | CosineAnnealingLR |
| Random seed | 42 |

### Baseline results

| Metric | Result |
|---|---:|
| Best validation accuracy | 87.98% |
| Test accuracy | 87.48% |
| Test loss | 0.380289 |
| Training accuracy | 90.87% |

The best validation checkpoint is included under `checkpoints/`.

## 4. Custom Compression Methods

### Weight quantization

Custom symmetric quantization is implemented for:
- INT4
- INT8
- INT16

Each parameter tensor is quantized independently using its own scale.

Custom packing and unpacking functions are implemented for the integer representations, including two's-complement nibble packing for INT4.

### Activation quantization

ReLU6 activations are quantized to unsigned integer levels over the range [0, 6].

The supported activation precision configurations are INT4, INT8 and INT16.

### Important implementation note

The inference experiments use fake quantization: values are quantized and dequantized, then computation is performed using FP32 operations.

The reported compressed representation sizes are estimates of packed payloads and associated metadata. They do not demonstrate native low-bit inference or equivalent reductions in peak runtime memory.

## 5. Experimental Results

Eight configurations were evaluated, including the FP32 baseline.

| Experiment | Weight bits | Activation bits | Test accuracy | Accuracy drop |
|---|---:|---:|---:|---:|
| Baseline | 32 | 32 | 87.48% | 0.00 pp |
| EXP_01 | 16 | 16 | 87.48% | 0.00 pp |
| EXP_02 | 8 | 8 | 87.48% | 0.00 pp |
| EXP_03 | 8 | 16 | 87.34% | 0.14 pp |
| EXP_04 | 16 | 8 | 87.44% | 0.04 pp |
| EXP_05 | 4 | 8 | 53.02% | 34.46 pp |
| EXP_06 | 8 | 4 | 72.39% | 15.09 pp |
| EXP_07 | 4 | 4 | 43.59% | 43.89 pp |

### Combined estimated representation size

| Experiment | Combined size (MiB) | Compression ratio |
|---|---:|---:|
| Baseline FP32/32 | 252.038 | 1.000× |
| EXP_01 16/16 | 126.093 | 1.999× |
| EXP_02 8/8 | 63.116 | 3.993× |
| EXP_03 8/16 | 123.960 | 2.033× |
| EXP_04 16/8 | 65.249 | 3.863× |
| EXP_05 4/8 | 62.050 | 4.062× |
| EXP_06 8/4 | 32.694 | 7.709× |
| EXP_07 4/4 | 31.628 | 7.969× |

### Main finding

EXP_02 (INT8 weights and INT8 activations) is the strongest accuracy-compression candidate among the evaluated configurations.

It achieves:
- 87.48% test accuracy
- No observed test accuracy drop against the baseline
- Approximately 3.993× lower estimated combined representation size

The 4-bit configurations produce substantial accuracy degradation.

## 6. Weight-Only INT8 Representation Audit

The custom packed INT8 weight representation was also evaluated independently.

| Measurement | Result |
|---|---:|
| Parameter tensors | 158 |
| Parameter elements | 2,236,682 |
| Packed parameter payload | 2,236,682 bytes |
| Scale metadata | 632 bytes |
| Additional FP32 buffers | 136,864 bytes |
| Total payload | 2,374,178 bytes |
| Payload size | 2.2642 MiB |

All 158 parameter tensors were reconstructed successfully.

The measured maximum absolute reconstruction error in the final trained-model audit was approximately 0.0101. A separate fresh-model validation also confirmed successful reconstruction.

## 7. Runtime GPU Memory Considerations

The GPU memory experiment compared baseline FP32 execution with execution using reconstructed FP32 parameters.

For batch size 128:

| Measurement | Baseline | Reconstructed INT8 weights, FP32 execution |
|---|---:|---:|
| GPU memory before | 72.896 MiB | 81.871 MiB |
| GPU memory after | 72.901 MiB | 81.876 MiB |
| Peak GPU memory | 176.896 MiB | 185.871 MiB |
| Peak additional memory | 104 MiB | 104 MiB |

These results do not show a runtime GPU memory reduction. The reconstructed model still executes with FP32 tensors, and the original model remained in memory during the comparison.

Therefore, the packed representation size and actual runtime memory usage must be interpreted separately.

## 8. Repository Structure

```text
CS6886W_A2/
├── configs/
│   └── baseline_config.json
├── notebooks/
│   └── Assignment_2_Colab.ipynb
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── dataset.py
│   ├── train.py
│   ├── quantization.py
│   ├── compression.py
│   ├── evaluation.py
│   └── utils.py
├── results/
│   ├── csv/
│   └── figures/
├── checkpoints/
│   └── mobilenetv2_baseline_best.pth
├── reports/
├── requirements.txt
├── .gitignore
└── README.md
```

The CIFAR-10 dataset is not included in this repository.

## 9. Environment and Installation

The experiments were developed in Google Colab using a Tesla T4 GPU.

Install dependencies:

```bash
pip install -r requirements.txt
```

The notebook is the primary end-to-end experiment record.

To reproduce the workflow:

1. Open `notebooks/Assignment_2_Colab.ipynb` in Google Colab.
2. Connect a GPU runtime if available.
3. Mount Google Drive.
4. Place the CIFAR-10 dataset in the configured data directory.
5. Run the notebook cells in order.
6. Review the generated CSV files and figures.

The modular source files can also be imported independently.

Example:

```python
from src.model import build_mobilenetv2
from src.compression import compress_model_weights
from src.evaluation import evaluate_model

model = build_mobilenetv2()
compressed = compress_model_weights(model, bits=8)
```

The dataset module supports downloading CIFAR-10 when called with `download=True`, provided the environment has internet access.

## 10. Experiment Tracking

Weights & Biases was used to record the eight experiment configurations and results.

Project:
[CS6886W Assignment 2 - Weights & Biases](https://wandb.ai/cs25m509-indian-institute-of-technology-madras/CS6886W_Assignment_2)

A Parallel Coordinates visualization was created to compare experiment parameters and outcomes.

## 11. Results and Figures

The `results/csv/` directory contains experiment metrics, compression measurements, memory audits, and classification results.

The `results/figures/` directory contains:
- Baseline accuracy curves
- Baseline loss curves
- Learning-rate schedule
- Validation confusion matrix
- Test accuracy comparisons
- Combined representation-size comparisons

## 12. Reproducibility

The project uses random seed 42 for the main experiment setup.

The baseline configuration is stored in `configs/baseline_config.json`.

The trained baseline checkpoint is stored in `checkpoints/`.

The notebook preserves the experimental workflow, while the `src/` directory contains reusable implementations of the model, dataset, training, quantization, compression, evaluation, and utility functions.

## 13. Limitations

- Fake quantization is used for inference experiments; native low-bit kernels are not implemented.
- Combined representation sizes are estimates, not direct measurements of peak runtime memory.
- The reconstructed INT8 parameter representation is converted back to FP32 for execution.
- Actual deployment performance on low-bit hardware is not established by these experiments.
- The dataset is excluded from the Git repository.

## 14. Conclusion

The experiments show that INT8 weight and activation quantization can preserve the baseline test accuracy while substantially reducing the estimated combined representation size.

More aggressive 4-bit configurations reduce the estimated representation size further but produce significant accuracy degradation.

EXP_02 (INT8/INT8) provides the best observed balance between classification accuracy and estimated compression among the tested configurations.
