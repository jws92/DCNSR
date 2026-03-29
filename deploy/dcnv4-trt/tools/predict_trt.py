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
        # 이미지가 128보다 작으면 패딩이 필요할 수 있습니다.
        img = cv2.copyMakeBorder(img, 0, max(0, 128-h), 0, max(0, 128-w), cv2.BORDER_CONSTANT, value=0)
        h, w = img.shape[:2]

    start_h = (h - 128) // 2
    start_w = (w - 128) // 2
    return img[start_h:start_h+128, start_w:start_w+128, :]


def predict_tiled(self, img_bgr, tile_size=128, upscale=2):
    h, w, c = img_bgr.shape
    
    # 1. 이미지가 tile_size의 배수가 되도록 패딩 (나중에 잘라냄)
    pad_h = (tile_size - h % tile_size) % tile_size
    pad_w = (tile_size - w % tile_size) % tile_size
    img_padded = cv2.copyMakeBorder(img_bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    
    h_p, w_p, _ = img_padded.shape
    
    # 2. 결과물을 담을 캔버스 생성 (결과 크기는 입력 * upscale)
    res_h, res_w = h_p * upscale, w_p * upscale
    result_canvas = np.zeros((res_h, res_w, c), dtype=np.uint8)
    
    # 3. 타일 단위로 루프 실행
    for y in range(0, h_p, tile_size):
        for x in range(0, w_p, tile_size):
            # 타일 추출
            tile = img_padded[y:y+tile_size, x:x+tile_size, :]
            
            # 단일 타일 추론 (위에서 만든 predict 함수 재사용)
            # predict 내부에서 이미 128x128을 처리하도록 짜여 있어야 함
            res_tile = self.predict(tile) 
            
            # 결과 캔버스에 배치
            result_canvas[y*upscale:(y+tile_size)*upscale, 
                          x*upscale:(x+tile_size)*upscale, :] = res_tile
            
    # 4. 패딩되었던 영역 제거 후 최종 반환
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
        
        # 2. 엔진 파일 로드 및 역직렬화
        print(f"Loading TensorRT engine from {self.engine_path} ...")
        with open(self.engine_path, 'rb') as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
            
        self.context = self.engine.create_execution_context()
        
        # 3. 입출력 텐서 바인딩 설정
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            
            is_input = (self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT)
            if is_input and dtype == np.float16:
                self.fp16 = True
                
            shape = self.context.get_tensor_shape(name)
            
            # 동적 해상도(Dynamic Shape) 대응: (-1)이 포함된 경우 Max 크기로 바인딩
            if is_input and -1 in shape:
                profile_shape = self.engine.get_profile_shape(0, name)
                # profile_shape = (min_shape, opt_shape, max_shape)
                # 여기서는 테스트를 위해 최적(opt) 혹은 최대(max) 쉐이프를 지정합니다.
                opt_shape = profile_shape[1] 
                self.context.set_binding_shape(i, opt_shape)
                shape = self.context.get_tensor_shape(name)
            
            # GPU 메모리에 직접 텐서 할당 (Zero-copy)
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
        # BGR -> RGB 변환
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # Numpy 배열을 PyTorch 텐서로 변환 후 GPU로 이동 (HWC -> CHW)
        # 0~255 값을 0~1 사이로 정규화
        img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
        
        if self.fp16:
            img_tensor = img_tensor.half()
            
        # 주의: 입력 이미지의 해상도가 TRT 엔진의 shape과 다르면 여기서 에러가 발생합니다.
        # 동적 배치를 지원하게 만들었다면 set_binding_shape을 업데이트해야 합니다.
        self.inputs[0]['tensor'].copy_(img_tensor)
        
        tensors_ptr = [_input['tensor_ptr'] for _input in self.inputs] + \
                      [_output['tensor_ptr'] for _output in self.outputs]
        print("Elapsed time for preprocessing: %.2f ms" % ((time.time() - s) * 1000))
        
        # ==========================================
        # 2. Inference
        # ==========================================
        s = time.time()
        self.context.execute_v2(tensors_ptr)
        torch.cuda.synchronize() # 정확한 시간 측정을 위한 동기화
        print("Elapsed time for inference: %.2f ms" % ((time.time() - s) * 1000))
        
        # ==========================================
        # 3. Post-processing
        # ==========================================
        s = time.time()
        res_tensor = self.outputs[0]['tensor']
        
        # Batch 차원 제거 -> CHW를 HWC로 변환 -> 0~1 사이로 값 제한(clamp) -> 0~255 확장
        out_tensor = res_tensor.squeeze(0).permute(1, 2, 0).clamp(0, 1) * 255.0
        
        # GPU에서 CPU로 내리고 Numpy uint8 배열로 변환
        out_img = out_tensor.cpu().numpy().astype(np.uint8)
        
        # RGB -> BGR 변환 (저장용)
        out_img_bgr = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
        print("Elapsed time for postprocessing: %.2f ms" % ((time.time() - s) * 1000))
        
        return out_img_bgr
    
    # --- 추가: 중앙 크롭 모드 ---
    def predict_with_crop(self, img_bgr):
        cropped = center_crop_128(img_bgr)
        return self.predict(cropped)

    # --- 추가: 타일링 모드 (전체 이미지 복원) ---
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
                res_tile = self.predict(tile) # 여기서 TRT 추론 발생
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

    # 1. 모델 초기화
    model = DCNSR_TRT(engine_path=args.engine, plugin_path=args.plugin)

    # 2. 이미지 로드
    img = cv2.imread(args.img)
    if img is None:
        raise ValueError(f"Failed to load image from {args.img}")
    
    print(f"Input image shape: {img.shape}")

    # 3. 추론 수행
    print("\nStarting inference...")
    # result_img = model.predict(img)
    # result_img = model.predict_with_crop(img)
    result_img = model.predict_full(img)

    # 4. 결과 저장
    cv2.imwrite(args.out, result_img)
    print(f"\nResult successfully saved to {args.out}")
    print(f"Output image shape: {result_img.shape}")