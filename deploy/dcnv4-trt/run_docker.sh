# !/bin/bash

docker build --tag trt .
docker run --privileged --gpus all -it --rm --ipc=host -v $(pwd):/workspace trt