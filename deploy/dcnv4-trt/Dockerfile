FROM nvcr.io/nvidia/tensorrt:24.12-py3

RUN apt-get update && apt-get install -y \
    libgl1 \
    libglx-mesa0 \
    libeigen3-dev \
    build-essential \
    cmake \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    opencv-python==4.5.5.64 \
    onnx \
    onnxsim \
    onnxruntime-gpu \
    timm \
    pycuda

RUN pip uninstall torch torchvision torchaudio -y
RUN pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu126

WORKDIR /workspace
COPY DCNv4 ./DCNv4

RUN sed -i 's/torch.cuda.is_available()/True/g' DCNv4/DCNv4_op/setup.py
ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9"
ENV FORCE_CUDA="1"

RUN cd DCNv4/DCNv4_op && sh make.sh