import tensorrt as trt
import torch
import cv2
import numpy as np
import ctypes
import time
import os
import argparse


def center_crop_128(img):
    h, w = img.shape[:2]
    if h < 128 or w < 128:
        # If image is smaller than 128, padding may be needed.
        img = cv2.copyMakeBorder(img, 0, max(0, 128-h), 0, max(0, 128-w), cv2.BORDER_CONSTANT, value=0)
        h, w = img.shape[:2]

    start_h = (h - 128) // 2
    start_w = (w - 128) // 2
    return img[start_h:start_h+128, start_w:start_w+128, :]


def predict_tiled(self, img_bgr, tile_size=128, upscale=2):
    h, w, c = img_bgr.shape
    
    # 1. Pad the image to be a multiple of tile_size (will be cropped later)
    pad_h = (tile_size - h % tile_size) % tile_size
    pad_w = (tile_size - w % tile_size) % tile_size
    img_padded = cv2.copyMakeBorder(img_bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    
    h_p, w_p, _ = img_padded.shape
    
    # 2. Create a canvas for the result (output size = input * upscale)
    res_h, res_w = h_p * upscale, w_p * upscale
    result_canvas = np.zeros((res_h, res_w, c), dtype=np.uint8)
    
    # 3. Loop through tiles
    for y in range(0, h_p, tile_size):
        for x in range(0, w_p, tile_size):
            # Extract tile
            tile = img_padded[y:y+tile_size, x:x+tile_size, :]
            
            # Single tile inference (reuse predict function)
            # predict should be designed to handle 128x128 already
            res_tile = self.predict(tile) 
            
            # Place in result canvas
            result_canvas[y*upscale:(y+tile_size)*upscale, 
                          x*upscale:(x+tile_size)*upscale, :] = res_tile
            
    # 4. Remove padded area and return final result
    final_res = result_canvas[:h*upscale, :w*upscale, :]
    return final_res


class DCNSR_TRT:
    def __init__(self, engine_path, plugin_path, warmup_iters=10):
        self.engine_path = engine_path
        self.plugin_path = plugin_path
        self.warmup_iters = warmup_iters
        
        self.fp16 = False
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.inputs = []
        self.outputs = []
        
        self._init_engine()
        self.warmup()
        
    def _init_engine(self):
        if not os.path.exists(self.plugin_path):
            raise FileNotFoundError(f"Plugin not found: {self.plugin_path}")
        ctypes.CDLL(self.plugin_path)
        
        logger = trt.Logger(trt.Logger.INFO)
        trt.init_libnvinfer_plugins(logger, namespace="")
        
        # 2. Load and deserialize engine file
        print(f"Loading TensorRT engine from {self.engine_path} ...")
        with open(self.engine_path, 'rb') as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
            
        self.context = self.engine.create_execution_context()
        
        # 3. Configure input/output tensor bindings
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            
            is_input = (self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT)
            if is_input and dtype == np.float16:
                self.fp16 = True
                
            shape = self.context.get_tensor_shape(name)
            
            # Support Dynamic Shape: bind to Max size if (-1) is present
            if is_input and -1 in shape:
                profile_shape = self.engine.get_profile_shape(0, name)
                # profile_shape = (min_shape, opt_shape, max_shape)
                # Specify opt or max shape for testing here.
                opt_shape = profile_shape[1] 
                self.context.set_binding_shape(i, opt_shape)
                shape = self.context.get_tensor_shape(name)
            
            # Allocate tensors directly in GPU memory (Zero-copy)
            tensor = torch.empty(tuple(shape), dtype=torch.float16 if self.fp16 else torch.float32, device=self.device)
            tensor_ptr = int(tensor.data_ptr())
            
            binding = {
                'index': i,
                'name': name,
                'dtype': dtype,
                'shape': list(shape),
                'tensor': tensor,
                'tensor_ptr': tensor_ptr
            }
            
            if is_input:
                self.inputs.append(binding)
            else:
                self.outputs.append(binding)
            
    def warmup(self):
        print("Starting Warmup...")
        dummy_shape = self.inputs[0]['shape']
        x = torch.randn(dummy_shape, 
                        dtype=torch.float16 if self.fp16 else torch.float32, 
                        device=self.device)
        
        self.inputs[0]['tensor'].copy_(x)
        tensors_ptr = [_input['tensor_ptr'] for _input in self.inputs] + \
                      [_output['tensor_ptr'] for _output in self.outputs]
            
        for _ in range(self.warmup_iters):
            self.context.execute_v2(tensors_ptr)
            
        print("Warmup completed!")
    
    def predict(self, img_bgr):
        # ==========================================
        # 1. Pre-processing
        # ==========================================
        s = time.time()
        # BGR -> RGB conversion
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # Convert Numpy array to PyTorch tensor and move to GPU (HWC -> CHW)
        # Normalize values from 0~255 to 0~1
        img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
        
        if self.fp16:
            img_tensor = img_tensor.half()
            
        # Note: An error will occur if the input resolution differs from the TRT engine shape.
        # If dynamic batch is supported, set_binding_shape should be updated.
        self.inputs[0]['tensor'].copy_(img_tensor)
        
        tensors_ptr = [_input['tensor_ptr'] for _input in self.inputs] + \
                      [_output['tensor_ptr'] for _output in self.outputs]
        print("Elapsed time for preprocessing: %.2f ms" % ((time.time() - s) * 1000))
        
        # ==========================================
        # 2. Inference
        # ==========================================
        s = time.time()
        self.context.execute_v2(tensors_ptr)
        torch.cuda.synchronize() # Synchronize for accurate time measurement
        print("Elapsed time for inference: %.2f ms" % ((time.time() - s) * 1000))
        
        # ==========================================
        # 3. Post-processing
        # ==========================================
        s = time.time()
        res_tensor = self.outputs[0]['tensor']
        
        # Remove batch dimension -> Convert CHW to HWC -> Clamp values to 0~1 -> Scale to 0~255
        out_tensor = res_tensor.squeeze(0).permute(1, 2, 0).clamp(0, 1) * 255.0
        
        # Move from GPU to CPU and convert to Numpy uint8 array
        out_img = out_tensor.cpu().numpy().astype(np.uint8)
        
        # RGB -> BGR conversion (for saving)
        out_img_bgr = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
        print("Elapsed time for postprocessing: %.2f ms" % ((time.time() - s) * 1000))
        
        return out_img_bgr
    
    # --- Addition: Center crop mode ---
    def predict_with_crop(self, img_bgr):
        cropped = center_crop_128(img_bgr)
        return self.predict(cropped)

    # --- Addition: Tiling mode (restore full image) ---
    def predict_full(self, img_bgr, upscale=2):
        tile_size = 128
        h, w, _ = img_bgr.shape
        
        pad_h = (tile_size - h % tile_size) % tile_size
        pad_w = (tile_size - w % tile_size) % tile_size
        img_padded = cv2.copyMakeBorder(img_bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        
        h_p, w_p, _ = img_padded.shape
        result_canvas = np.zeros((h_p * upscale, w_p * upscale, 3), dtype=np.uint8)
        
        for y in range(0, h_p, tile_size):
            for x in range(0, w_p, tile_size):
                tile = img_padded[y:y+tile_size, x:x+tile_size, :]
                res_tile = self.predict(tile) # TRT inference happens here
                result_canvas[y*upscale:(y+tile_size)*upscale, 
                              x*upscale:(x+tile_size)*upscale, :] = res_tile
                              
        return result_canvas[:h*upscale, :w*upscale, :]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', type=str, default='./tools/weights/dcnsr_x2.engine', help='Path to TRT engine')
    parser.add_argument('--plugin', type=str, default='./build/std/plugins/libDCNv4_plugin.so', help='Path to DCNv4 plugin .so file')
    parser.add_argument('--img', type=str, required=True, help='Path to input image')
    parser.add_argument('--out', type=str, default='./result.png', help='Path to output image')
    args = parser.parse_args()

    # 1. Model initialization
    model = DCNSR_TRT(engine_path=args.engine, plugin_path=args.plugin)

    # 2. Load image
    img = cv2.imread(args.img)
    if img is None:
        raise ValueError(f"Failed to load image from {args.img}")
    
    print(f"Input image shape: {img.shape}")

    # 3. Perform inference
    print("\nStarting inference...")
    # result_img = model.predict(img)
    # result_img = model.predict_with_crop(img)
    result_img = model.predict_full(img)

    # 4. Save result
    cv2.imwrite(args.out, result_img)
    print(f"\nResult successfully saved to {args.out}")
    print(f"Output image shape: {result_img.shape}")
