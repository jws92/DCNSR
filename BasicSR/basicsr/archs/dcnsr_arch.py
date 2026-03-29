import torch
from torch import nn as nn
from torch.nn import functional as F

import DCNv4
from timm.layers import trunc_normal_, DropPath

from basicsr.utils.registry import ARCH_REGISTRY


def reparam_residual_dwconv(conv):
    h, w = conv.weight.shape[2:]
    
    reparam_conv = nn.Conv2d(
		conv.in_channels,
		conv.out_channels,
		kernel_size=conv.kernel_size,
		stride=conv.stride,
		padding=conv.padding,
        groups=conv.groups,
        dilation=conv.dilation,
		bias=True if conv.bias is not None else False).requires_grad_(False).to(conv.weight.device)
    
    C = conv.weight.shape[0]  # out_channels == in_channels in depthwise
    identity_kernel = torch.zeros_like(conv.weight, dtype=conv.weight.dtype)
    for c in range(C):
        identity_kernel[c, 0, h//2, w//2] = 1.0
    
    reparam_conv.weight.copy_(conv.weight.clone() + identity_kernel)
    if conv.bias is not None:
        reparam_conv.bias.copy_(conv.bias.clone())
    
    return reparam_conv


class Upsampler(nn.Module):
    def __init__(self,
                 hidden_dim,
                 num_feats=64,
                 num_out_ch=3,
                 upscale=2):
        super().__init__()
        
        self.upscale = nn.Sequential(
            nn.Conv2d(hidden_dim, num_feats*(upscale**2), 3, 1, 1),
            nn.PixelShuffle(upscale))
        self.conv_last = nn.Conv2d(num_feats, num_out_ch, 3, 1, 1)

    def forward(self, x):
        x = self.upscale(x)
        x = self.conv_last(x)
        
        return x


class UpsamplerOneStep(nn.Module):
    def __init__(self,
                 hidden_dim,
                 num_out_ch=3,
                 upscale=2):
        super().__init__()
        
        self.upscale = nn.Sequential(
            nn.Conv2d(hidden_dim, num_out_ch*(upscale**2), 3, 1, 1),
            nn.PixelShuffle(upscale))

    def forward(self, x):
        x = self.upscale(x)
        
        return x


class DynamicHPF(nn.Module):
    def __init__(self, in_channels, pooling_size=3, hidden_feat=64):
        super().__init__()
        
        self.expansion = nn.Sequential(
            nn.Conv2d(in_channels, hidden_feat, 1),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_feat, in_channels, 1),
            nn.Sigmoid())
        
        self.low_pass = nn.AvgPool2d(pooling_size, 1, pooling_size//2)

    def forward(self, x):
        attn = self.expansion(x)
        
        high_freq = x - self.low_pass(x)
        
        return x + (high_freq * attn)


class Mlp(nn.Module):
    def __init__(self, dim, exp_dim):
        super().__init__()
        
        self.fc1 = nn.Linear(dim, exp_dim)
        self.fc2 = nn.Linear(exp_dim, dim)
        
    def forward(self, x):
        x = self.fc1(x)
        x = x * F.silu(x)
        x = self.fc2(x)
        
        return x


class ChannelAttention(nn.Module):
    def __init__(self, num_feat, squeeze_factor=16):
        super().__init__()
        
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_feat, num_feat // squeeze_factor, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(num_feat // squeeze_factor, num_feat, 1),
            nn.Sigmoid())

    def forward(self, x):
        return x * self.attention(x)


class CAB(nn.Module):
    def __init__(self, num_feat, 
                 compress_ratio=8, squeeze_factor=8):
        super().__init__()

        self.cab = nn.Sequential(
            nn.Conv2d(num_feat, num_feat // compress_ratio, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(num_feat // compress_ratio, num_feat, 3, 1, 1),
            ChannelAttention(num_feat, squeeze_factor))

    def forward(self, x, shape):
        C = x.shape[-1]
        x = x.transpose(-1, -2).contiguous().view(-1, C, *shape)
        x = self.cab(x)
        x = x.flatten(2).transpose(-1, -2)
        
        return x


class DWConvAttnBlock(nn.Module):
    def __init__(self, num_feat):
        super().__init__()

        self.cab = nn.Sequential(
            nn.Conv2d(num_feat, num_feat, 5, 1, 2, groups=num_feat),
            nn.SiLU(inplace=True),
            nn.Conv2d(num_feat, num_feat, 1))

    def forward(self, x, shape):
        C = x.shape[-1]
        x = x.transpose(-1, -2).contiguous().view(-1, C, *shape)
        x = self.cab(x)
        x = x.flatten(2).transpose(-1, -2)
        
        return x


class Attention(nn.Module):
    def __init__(self, dim, group=6,
                 compress_ratio=16, 
                 squeeze_factor=16, 
                 ls_value=None):
        super().__init__()
        
        assert dim // group % 16 == 0, "dimension per group must be divisible by 16."
        
        self.mix1 = nn.Linear(dim, dim)
        self.dcn = DCNv4.DCNv4(channels=dim, group=group, 
                               dw_kernel_size=3,
                               offset_scale=1.0,
                               without_pointwise=True)
        self.cab = CAB(dim, compress_ratio=compress_ratio, 
                       squeeze_factor=squeeze_factor)
        self.mix2 = nn.Linear(dim, dim)
        
        self.gamma = nn.Parameter(ls_value*torch.ones((dim)), 
                                  requires_grad=True) if ls_value is not None else None
        
    def forward(self, x, shape):
        x = self.mix1(x)
        if self.gamma is not None:
            return self.mix2(self.dcn(x, shape) + (self.cab(x, shape) * self.gamma))
        else:
            return self.mix2(self.dcn(x, shape) + self.cab(x, shape))


class ResidualDWConv3x3(nn.Module):
    def __init__(self, dim):
        super().__init__()
        
        self.dim = dim
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        
    def forward(self, x, shape):
        x = x.transpose(-1, -2).contiguous().view(-1, self.dim, *shape)
        x = self.dwconv(x) + x
        x = x.flatten(2).transpose(-1, -2).contiguous()
        
        return x
    
    def reparam_forward(self, x, shape):
        x = x.transpose(-1, -2).contiguous().view(-1, self.dim, *shape)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(-1, -2).contiguous()
        
        return x


class RMSNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
        super().__init__()

        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)

        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.normalized_shape))
        else:
            self.register_parameter("weight", None)

    def forward(self, x):
        weight = self.weight
        if weight is not None and weight.dtype != x.dtype:
            weight = weight.to(x.dtype)

        return F.rms_norm(x, self.normalized_shape, weight, self.eps)


class Block(nn.Module):
    def __init__(self, dim, group=6,
                 compress_ratio=16,
                 squeeze_factor=16,
                 use_dwconv=False,
                 exp_ratio=4,
                 drop_path=0., 
                 ls_value=1e-6):
        super().__init__()
        
        exp_dim = int(dim * exp_ratio + 0.5)
        
        self.rdwconv = ResidualDWConv3x3(dim) if use_dwconv else None
        
        self.norm1 = RMSNorm(dim, eps=1e-5)
        self.attn = Attention(dim, group=group, 
                              compress_ratio=compress_ratio,
                              squeeze_factor=squeeze_factor,
                              ls_value=ls_value)
        self.norm2 = RMSNorm(dim, eps=1e-5)
        self.mlp = Mlp(dim, exp_dim)
        
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
    def forward(self, x, shape):
        if self.rdwconv is not None:
            x = self.rdwconv(x, shape)
        
        x = x + self.drop_path1(self.attn(self.norm1(x), shape))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        
        return x


@ARCH_REGISTRY.register()
class DCNSR(nn.Module):
    def __init__(self, 
                 in_chans=3, 
                 out_chans=None,
                 hidden_dim=96,
                 group=6,
                 depths=[3, 3, 3],
                 compress_ratio=16,
                 squeeze_factor=16,
                 exp_ratio=4,
                 up_feats=64,
                 upscale=2,
                 upscale_method='pixelshuffledirect',
                 drop_path_rate=0.,
                 ls_value=1e-2):
        super().__init__()
        
        self.upscale = upscale
        
        if out_chans is None:
            out_chans = in_chans
        
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)
        
        # stem conv layer
        self.stem = nn.Conv2d(in_chans, hidden_dim, 3, 1, 1)
        
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        
        cur = 0
        # encoder
        self.encoders = nn.ModuleList()
        for i in range(len(depths)):
            for j in range(depths[i]):
                self.encoders.append(
                    Block(hidden_dim, group=group,
                          compress_ratio=compress_ratio,
                          squeeze_factor=squeeze_factor,
                          use_dwconv=True if j == 0 else False,
                          exp_ratio=exp_ratio,
                          drop_path=dpr[cur+j],
                          ls_value=ls_value))
            cur += depths[i]
        
        self.conv_after_body = DCNv4.DCNv4(channels=hidden_dim, group=group, 
                                           dw_kernel_size=3,
                                           offset_scale=1.0, output_bias=True,
                                           without_pointwise=False)
        
        self.freq_conv = DynamicHPF(in_chans, pooling_size=5, hidden_feat=32)
        
        if upscale_method == 'pixelshuffledirect':
            self.upsampler = UpsamplerOneStep(hidden_dim,
                                              num_out_ch=out_chans,
                                              upscale=upscale)
        else:
            self.upsampler = Upsampler(hidden_dim, up_feats,
                                       upscale=upscale,
                                       num_out_ch=out_chans)
        
        self.apply(self._init_weights)
        self.apply(self._init_deform_weights)
        
    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.RMSNorm):
            nn.init.constant_(m.weight, 1.0)

    def _init_deform_weights(self, m):
        if isinstance(m, getattr(DCNv4, 'DCNv4')):
            m._reset_parameters()
            
    def forward(self, x):
        # 0. preprocessing
        self.mean = self.mean.type_as(x)
        x = x - self.mean
        
        # 1. extra upsampling with frequency
        x_pre = F.interpolate(x, scale_factor=self.upscale, 
                              mode='bicubic', align_corners=False)
        x_pre = self.freq_conv(x_pre)
        
        # 2. shallow feature extraction
        x = self.stem(x)
        x_res = x
        
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(-1, -2)
        
        # 3. deep feature extraction
        for encoder in self.encoders:
            x = encoder(x, shape=(H, W))
        
        # 4. upsampling
        x = self.conv_after_body(x, (H, W)).transpose(
            -1, -2).contiguous().view(B, C, H, W) + x_res
        x = self.upsampler(x) + x_pre
        
        # 5. postprocessing
        x = x + self.mean
        
        return x
    
    def reparameterization(self):
        print("Reparameterizing...")
        for m in self.modules():
            if isinstance(m, ResidualDWConv3x3):
                m.dwconv = reparam_residual_dwconv(m.dwconv)
                m.forward = m.reparam_forward
    

if __name__ == "__main__":
    model = DCNSR(in_chans=3, 
                  out_chans=3,
                  hidden_dim=64,
                  group=4,
                  depths=[2, 2, 2],
                  compress_ratio=8,
                  squeeze_factor=8,
                  exp_ratio=2,
                  up_feats=64,
                  upscale=2,
                  upscale_method='pixelshuffledirect',
                  drop_path_rate=0,
                  ls_value=0.01).cuda()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total number of parameters: {total_params}")
    
    x = torch.randn(1, 3, 540, 960).cuda()
    # x = torch.randn(1, 3, 360, 640).cuda()
    
    model.eval()
    model.reparameterization()
    
    import time
    
    all_elapsed_time = 0
    
    with torch.inference_mode():
        # warmup
        for _ in range(50):
            with torch.amp.autocast(enabled=True, device_type='cuda', dtype=torch.float16):
                model(x)
                torch.cuda.synchronize()
                
        for _ in range(30):
            with torch.amp.autocast(enabled=True, device_type='cuda', dtype=torch.float16):
                s = time.time()
                y = model(x)
                torch.cuda.synchronize()
                e = time.time()
                
                all_elapsed_time += (e - s)
                print("Elapsed time: %.2f ms" % ((e - s) * 1000))
        
        print("Avg inference time: %.2f ms" % (all_elapsed_time / 30 * 1000))