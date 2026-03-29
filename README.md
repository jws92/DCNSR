# DCNSR (Deformable Convolutional Network for Super-Resolution)

This repository provides the implementation of DCNSR, a lightweight super-resolution model based on the DCNv4 operator. This repository also supports TensorRT conversion, although it may lead to some degradation in SR quality.

## Getting Started

Follow the steps below to set up the environment and run the model.

### 1. DCNv4 Installation

DCNSR requires the DCNv4 module. Build and install the operator by executing the following commands:

```bash
cd DCNv4/DCNv4_op
sh make.sh
```

### 2. BasicSR Installation

Navigate to the `BasicSR` directory and install the necessary dependencies:

```bash
cd ../../BasicSR
python setup.py install
```

### 3. Training

To initiate the training process for DCNSR (x2 scale), use the command below:

```bash
python basicsr/train.py -opt options/train/DCNSR/train_dcnsr_x2.yml
```

DCNSR is trained on the DIV2K dataset. For detailed data preparation instructions, please refer to the [official BasicSR documentation](https://github.com/XPixelGroup/BasicSR/blob/master/docs/DatasetPreparation.md).

### 4. Testing

To evaluate the model using pre-trained weights, run the following command:

```bash
python basicsr/test.py -opt options/test/DCNSR/test_dcnsr_x2.yml
```

Pre-trained weights are provided in the `BasicSR/weights` directory.

### 5. Test Results (x2 Scale)

#### 5.1 Test Environments

| Category | Specification |
| :--- | :--- |
| **CPU** | AMD Ryzen 5 5600X |
| **GPU** | NVIDIA GeForce RTX 3060 12GB |
| **RAM** | 16GB |
| **Framework** | PyTorch 2.10.0+cu126 |

#### 5.2 Model Parameters and Inference Time

| Metric | Results |
| :--- | :--- |
| **Model Parameters** | 0.28 M |
| **Inference Time (FHD)** | 160.03 ms (960x540 → 1920x1080) |
| **Inference Time (HD)** | 72.70 ms (640x360 → 1280x720) |

#### 5.3 Quantitative Results

The performance of DCNSR on standard benchmark datasets is summarized below:

| Dataset | PSNR (dB) | SSIM |
| :--- | :---: | :---: |
| Set5 | 38.0668 | 0.9612 |
| Set14 | 33.5881 | 0.9178 |
| Urban100 | 31.5347 | 0.9312 |

### 6. TensorRT Conversion

Optimize inference by converting the trained DCNSR model to TensorRT.
Since the DCNv4 module in DCNSR uses customized CUDA kernels, the conversion is based on [DL4AGX](https://github.com/NVIDIA/DL4AGX/tree/master/AV-Solutions/dcnv4-trt).
The model weights, ONNX graph, and TensorRT engine are already stored in `deploy/dcnv4-trt/tools/weights`, but it is recommended to follow the conversion steps below to create a TensorRT engine.

#### 6.1 Environment Setup

Use a Docker image for easier TensorRT conversion. Build the Docker image using the `Dockerfile` in the `deploy/dcnv4-trt` directory:

```bash
./run_docker.sh     # Build and run the Docker image
```

#### 6.2 PyTorch to ONNX Conversion

After running the Docker image, convert the PyTorch weights to ONNX.

```bash
# In the deploy/dcnv4-trt directory
python tools/export_onnx.py
```

You can change the input image size in the `export_onnx.py` code.
```python
torch.onnx.export(model,
                  torch.rand(1, 3, 128, 128).cuda(),    # -> Can be modified to 256x256, etc.
                  onnx_name,
                  input_names=['input'],
                  output_names=['output'],
                  opset_version=23,
                  do_constant_folding=False,
                  training=torch.onnx.TrainingMode.EVAL,
                  dynamo=False)
```

#### 6.3 ONNX to TensorRT Conversion

##### Build the DCNv4 Module Plugin

Build the plugin by executing `build.sh` in the `deploy/dcnv4-trt` directory.

```bash
./build.sh x86_64 -DUSE_PTX=0   # Error occurred with -DUSE_PTX=1, so use -DUSE_PTX=0
```

Note) The DCNv4 plugin from [here](https://github.com/NVIDIA/DL4AGX/tree/master/AV-Solutions/dcnv4-trt) was originally written for CUDA 11.4 + TensorRT 8.6. Since it is not compatible with the current environment (NVIDIA CUDA 12.6.3 + TensorRT 10.7.0.23), the code in `plugins` has been modified.

Once the DCNv4 plugin is successfully built, convert it to a TensorRT engine using the `trtexec` command below.

```bash
trtexec --onnx=./tools/weights/dcnsr_x2.onnx \  # Path to the converted ONNX from PyTorch
        --best \    # FP16 + FP32
        --staticPlugins=libDCNv4_plugin.so  # Path to the DCNv4 plugin
        --skipInference \
        --saveEngine=./tools/weights/dcnsr_x2.engine    # Save path for the TensorRT engine
```

#### DCNSR TensorRT Inference

Run `predict_trt.py` in `deploy/dcnv4-trt/tools/` to verify the inference.

```bash
python predict_trt.py --engine ./weights/dcnsr_x2.engine \  # Engine path
                      --plugin ../build/x86_64/plugins/libDCNv4_plugin.so \     # Plugin path
                      --img ./baby.png \    # Path to the input image
                      --out ./baby_up.png   # Save path for the result
```

Notes)
- There may be a slight quality degradation compared to the original, likely due to the TensorRT conversion process.
- Since TensorRT typically requires fixed input tensor sizes, tiling inference is performed by default. This may cause noise near the boundaries, so additional boundary handling is required.
- To further increase speed, tiling with batch inference should be performed, which requires modifications to the `predict_trt.py` code.

## References
- [BasicSR](https://github.com/XPixelGroup/BasicSR)
- [DCNv4](https://github.com/OpenGVLab/DCNv4)
- [DL4AGX - DCNv4](https://github.com/NVIDIA/DL4AGX/tree/master/AV-Solutions/dcnv4-trt)