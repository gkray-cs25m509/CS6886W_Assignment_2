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
│   ├── in_memory_compression.py
│   ├── evaluation.py
│   └── utils.py
├── experiments/
│   └── run_gpu_int8_experiment.py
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

### Tested environment

| Component | Version / Configuration |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.14.1+cu130 |
| Torchvision | 0.29.1+cu130 |
| PyTorch CUDA build | 13.0 |
| GPU | NVIDIA Tesla T4 |

The versions above describe the environment used for the reported experiments.
The `requirements.txt` file specifies minimum dependency versions rather than
an exact, fully pinned environment.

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

---

## Appendix A. Genuine GPU-Resident INT8 Weight Experiment

This is a separate experiment from the original eight fake-quantization runs.

### Actual GPU-resident tensor storage

| Measurement | Result |
|---|---:|
| INT8 parameter tensors | 158 |
| Parameter elements | 2,236,682 |
| INT8 weight storage | 2,236,682 bytes |
| FP32 scale storage | 632 bytes |
| FP32 model buffers | 136,864 bytes |
| Total unique tensor storage | 2,374,178 bytes |
| Total storage | 2.2642 MiB |

The FP32 parameter and buffer representation occupies 9,083,592 bytes (8.6628 MiB).
The INT8 representation uses approximately 3.826 times less tensor storage,
a reduction of approximately 73.86%.

### CIFAR-10 test results

| Measurement | Result |
|---|---:|
| Test images | 10,000 |
| Correct predictions | 8,734 |
| Test accuracy | 87.34% |
| Average test loss | 0.382164 |
| FP32 baseline accuracy | 87.48% |
| Accuracy difference | -0.14 percentage points |

### Standalone GPU measurement

| Measurement | Result |
|---|---:|
| GPU allocation before inference | 12.06 MiB |
| GPU allocation after inference | 12.24 MiB |
| Peak allocated GPU memory | 117.54 MiB |
| Peak additional allocation | 105.48 MiB |
| Total test-set inference time | 2.1608 seconds |

The notebook and standalone memory measurements were taken in separate runs.
Their CUDA allocation baselines differ and should not be directly compared.

### Reproduction command

This experiment requires a CUDA-enabled GPU and a local CIFAR-10 dataset.

```bash
python experiments/run_gpu_int8_experiment.py \
    --checkpoint checkpoints/mobilenetv2_baseline_best.pth \
    --data-dir /path/to/cifar-10-data \
    --output-dir results/csv \
    --batch-size 128 \
    --num-workers 2 \
    --seed 42
```

The script writes `gpu_int8_reproducible_results.csv` to the output directory.

### Implementation and limitations

- Implementation: `src/in_memory_compression.py`
- Experiment script: `experiments/run_gpu_int8_experiment.py`
- All model parameters are stored as INT8 CUDA tensors.
- Individual layers are reconstructed into FP32 immediately before computation.
- Activations and BatchNorm running-statistic buffers remain FP32.
- Native INT8 arithmetic and low-bit convolution kernels are not implemented.
- The experiment demonstrates reduced persistent parameter-and-buffer tensor storage.
- It does not demonstrate reduced peak inference memory.
- Python object overhead and temporary FP32 layer reconstruction are excluded from the tensor-storage audit.

This result is separate from the original fake-quantization experiments.
It should not be interpreted as native INT8 execution.
---

## Appendix B. Genuine GPU-Resident INT8 Activation Experiment

This experiment evaluates GPU-resident INT8 activation representations
for MobileNetV2. It is separate from the original fake-quantization
experiments and the weight-only INT8 experiment in Appendix A.

### Activation quantization method

The 19 MobileNetV2 feature stages are captured individually.
Each output uses symmetric, per-tensor signed INT8 quantization:

`scale = max(abs(X)) / 127`

`Q = clamp(round(X / scale), -127, 127)`

The INT8 tensor and its FP32 scale are retained on CUDA.

### Actual GPU-resident activation storage

| Measurement | Result |
|---|---:|
| Feature stages captured | 19 |
| FP32 activation storage | 43,319,296 bytes |
| INT8 activation payload | 10,829,824 bytes |
| FP32 scale metadata | 76 bytes |
| Total INT8 representation | 10,829,900 bytes |
| Compression ratio | Approximately 4.0x |
| Storage reduction | Approximately 75.00% |

These measurements represent a batch of 128 test images with all 19
stage outputs retained simultaneously.

### Controlled GPU allocation audit

| Measurement | FP32 | INT8 |
|---|---:|---:|
| Allocation above baseline | 41.3125 MiB | 10.3374 MiB |

This demonstrates reduced persistent activation representation storage.
It does not establish a 75% reduction in total inference peak memory.

### CIFAR-10 test results

| Measurement | Result |
|---|---:|
| Test images | 10,000 |
| FP32 accuracy | 87.48% |
| INT8 activation accuracy | 87.48% |
| Accuracy difference | 0.00 percentage points |
| FP32 average loss | 0.380289 |
| INT8 average loss | 0.382097 |
| Prediction agreement | 99.01% |
| Maximum logit difference | 0.793612 |
| Mean logit difference | 0.068142 |
| Inference time | 3.5959 seconds |

### Standalone GPU measurements

| Measurement | Result |
|---|---:|
| CUDA allocation increase during capture | 18.4624 MiB |
| GPU allocation before inference | 16.8645 MiB |
| GPU allocation after inference | 17.0567 MiB |
| Peak allocated GPU memory | 124.75 MiB |
| Peak additional inference allocation | 107.88 MiB |

Capture-time allocation includes execution-related allocations in
addition to the retained INT8 representation. It is not the size of
the compressed representation alone.

### Reproduction command

This experiment requires a CUDA-enabled GPU and a local CIFAR-10 dataset.

```bash
python experiments/run_gpu_int8_activation_experiment.py \
    --checkpoint checkpoints/mobilenetv2_baseline_best.pth \
    --data-dir /path/to/cifar-10-data \
    --output-dir results/csv \
    --batch-size 128 \
    --num-workers 2 \
    --seed 42
```

The script writes `gpu_int8_activation_reproducible_results.csv`.

### Implementation and limitations

- Implementation: `src/activation_compression.py`
- Experiment: `experiments/run_gpu_int8_activation_experiment.py`
- All 19 captured activation tensors are CUDA INT8 tensors.
- Each activation stage has an FP32 scale tensor stored on CUDA.
- The storage audit retains all captured stage outputs simultaneously.
- Inference dequantizes each stage output to FP32 before the next stage.
- Native INT8 arithmetic and low-bit activation kernels are not implemented.
- The experiment demonstrates approximately 75% reduction in persistent
  activation representation storage.
- It does not demonstrate a 75% reduction in total inference peak memory.
- CUDA allocation overhead and temporary execution tensors are distinct
  from the persistent activation representation size.

This result is separate from the original fake-quantization experiments
and the GPU-resident INT8 weight experiment in Appendix A.
