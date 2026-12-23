"""P1_TaoMateUpscaleChunked — 自研 TaoMate-RefVSR 潜空间放大器加载器（逐层时间分块，省显存）。

替换工作流里的 5 号 `TaoMate 潜空间放大模型`（TaoMateUpsamplerLoader）；输出仍是
LATENT_UPSCALE_MODEL，6 号原生 MiniMaxH3LatentUpscaleWithModel 及下游连线一律不动。

与 TaoMate 插件原版（_TaoMateUpsampler）的差别只有执行方式，数学运算、顺序、精度完全照旧：
  * 原版保留「未融合顺序」：fp32 GroupNorm → silu → Conv3d 3x3x3；out_norm 之后再乘 (1+scale)+shift。
    但它对整条 latent (B,512,T,H,W) 一次做卷积；2K/121 帧时单个 512→512 3x3x3 卷积的 cuDNN im2col
    要 13.29 GiB 单块显存 → 20G 卡驱动级报错（nvlddmkm 153）闪退。
  * 本节点：
      1) 每个 3x3x3 卷积按时间分块（±1 帧 halo，kernel=3 精确等价），块长按面积自动：
         tile_frames = clamp(98304 // (H*W), 4, 24)（2K 潜格 96x168 → 6 帧）；
         卷积输入走 channels_last_3d（与 comfy 原生 latent_upscaler.conv3d_cl 同一路径，
         避免 cuDNN im2col 退化）；
      2) 其余算子（GroupNorm 整条统计量、SpatialResidual、TemporalConv 的 5 帧 dwconv…）保持原版写法；
      3) 可选 chunk_frames>0：整条前向再按时间窗分块（两侧各 blend_frames 帧，余弦权重、归一化融合）。
         注意整网时间感受野远超 5 帧（约 ±74 潜帧），此路是近似，只给超长片/极小显存兜底，默认关。
      4) 执行前若显存不够，卸掉别的辅助模型（视频/音频 VAE、文本编码器等），不碰扩散主模型。
"""

import logging
import math

import torch
from torch.nn import functional as F

import comfy.model_management as mm
import comfy.model_patcher
import comfy.ops
import comfy.storage
import comfy.utils
import folder_paths
from comfy.ldm.minimax.latent_upscaler import MiniMaxH3LatentUpscaler, conv3d_cl
from comfy.ldm.minimax.vae import LATENTS_MEAN, LATENTS_STD

log = logging.getLogger("P1_TaoMate")

_TILE_AREA = 98304      # 卷积分块的目标面积（帧×H×W 像素/潜格数）
_NO_TILE_AREA = 196608  # 小到此面积以下不做分块（整块一次）
_AUX_CLASSES = {
    "MiniMaxH3TEModel_", "MiniMaxH3TEModel", "MiniMaxH3VideoVAE", "MiniMaxH3AudioVAE",
    "MiniMaxH3LatentUpscaler", "TaoMateSpatialLatentUpscaler", "AutoencoderKL",
}


def _tile_for(hw: int, tile_frames: int) -> int:
    if tile_frames and tile_frames > 0:
        return int(tile_frames)
    return max(4, min(24, _TILE_AREA // max(1, hw)))


def _check_conv(layer):
    if tuple(layer.kernel_size) != (3, 3, 3) or tuple(layer.stride) != (1, 1, 1) or tuple(layer.dilation) != (1, 1, 1):
        raise RuntimeError(f"P1 TaoMate: 需要 3x3x3 / stride 1 / dilation 1 的卷积，得到 kernel={layer.kernel_size} "
                           f"stride={layer.stride} dilation={layer.dilation}")


def _conv_tiled(layer, x, tile_frames: int = 0):
    """3x3x3 卷积按时间分块：块 [start, stop) 两侧各带 1 帧 halo；首尾沿用原层 zero padding。

    权重只在整层开始时取一次（comfy.ops.cast_bias_weight），所有分块共用同一份：
    DynamicVRAM / fast_disk 模式下每次 cast 都要从快磁盘读权重（2K 一层 28MB），
    分块循环里逐块调用 conv3d_cl 会把权重读取乘上块数（实测会卡死 16 分钟），所以这里 cast 一次。
    """
    _check_conv(layer)
    frames = int(x.shape[2])
    hw = int(x.shape[3]) * int(x.shape[4])
    tt = _tile_for(hw, tile_frames)
    explicit = bool(tile_frames) and tile_frames > 0
    if not explicit and frames <= max(tt, 24) and frames * hw <= _NO_TILE_AREA:
        return conv3d_cl(layer, x.contiguous(memory_format=torch.channels_last_3d))
    if frames <= tt:
        return conv3d_cl(layer, x.contiguous(memory_format=torch.channels_last_3d))
    weight, bias, offload_stream = comfy.ops.cast_bias_weight(layer, x, offloadable=True)
    try:
        w = weight.contiguous(memory_format=torch.channels_last_3d)
        out = None
        for start in range(0, frames, tt):
            mm.throw_exception_if_processing_interrupted()
            stop = min(start + tt, frames)
            first = max(0, start - 1)
            last = min(frames, stop + 1)
            tile = F.conv3d(x[:, :, first:last].contiguous(memory_format=torch.channels_last_3d),
                            w, bias, layer.stride, layer.padding, layer.dilation, layer.groups)
            if out is None:
                out = tile.new_empty((tile.shape[0], tile.shape[1], frames, tile.shape[3], tile.shape[4]))
            out[:, :, start:stop].copy_(tile[:, :, start - first:stop - first])
            del tile
        return out
    finally:
        comfy.ops.uncast_bias_weight(layer, weight, bias, offload_stream)


class _SpatialResidual(torch.nn.Module):
    """TaoMate 的 512-ch depthwise-separable 空间残差块（照插件原版）。"""

    def __init__(self, width, operations):
        super().__init__()
        self.depthwise = operations.Conv3d(width, width, (1, 3, 3), padding=(0, 1, 1), groups=width)
        self.pointwise = operations.Conv3d(width, width, 1)

    def forward(self, x):
        # Both convolutions have temporal extent 1. No halo is necessary.
        for part in x.split(16, dim=2):
            part.add_(self.pointwise(F.silu(self.depthwise(part.contiguous()))))
        return x


class P1TaoMateUpsampler(MiniMaxH3LatentUpscaler):
    def __init__(self, tile_frames=0, chunk_frames=0, blend_frames=5):
        ops = comfy.ops.disable_weight_init
        super().__init__(in_channels=24, channels=512, in_blocks=12, out_blocks=12,
                         temporal_kernel=5, dtype=torch.float32, operations=ops)
        self.spatial_residual = _SpatialResidual(512, ops)
        self.tile_frames = int(tile_frames or 0)
        self.chunk_frames = int(chunk_frames or 0)
        self.blend_frames = max(1, int(blend_frames or 5))

    def memory_required(self, shape, size):
        # fp32 常驻激活（x / h / out_norm 临时）+ 卷积 tile 工作区（含 im2col）
        n = int(shape[0])
        t = int(shape[2])
        hw = max(int(shape[3]) * int(shape[4]), int(size[1]) * int(size[2]))
        tt = _tile_for(hw, self.tile_frames)
        return int(n * 512 * hw * (14 * t + 64 * tt) * 1.15) + 512 * 1024 * 1024

    def run_blocks(self, blocks, x, emb):
        # 与插件原版 _TaoMateUpsampler.run_blocks 完全相同的未融合顺序，只把卷积换成 _conv_tiled
        for block in blocks:
            mm.throw_exception_if_processing_interrupted()
            if hasattr(block, "dwconv"):
                h = F.silu(block.norm(x.float()), inplace=True)
                x.add_(block.pwconv(block.dwconv(h)))
            else:
                h = F.silu(block.in_layers[0](x.float()), inplace=True)
                h = _conv_tiled(block.in_layers[2], h, self.tile_frames)
                scale, shift = block.emb_layers(emb)[:, :, None, None, None].chunk(2, 1)
                h = block.out_norm(h.float()).mul_(1 + scale).add_(shift)
                x.add_(_conv_tiled(block.out_layers[2], F.silu(h, inplace=True), self.tile_frames))
            del h
        return x

    @torch.inference_mode()
    def _forward_once(self, x, size):
        if x.ndim != 5 or x.shape[1] != 24:
            raise ValueError("TaoMate-RefVSR 上采样器需要 MiniMax H3 视频 latent [B,24,T,H,W]。")
        if tuple(x.shape[2:]) == tuple(size):
            return x
        scale = math.sqrt(math.prod(size[-2:]) / math.prod(x.shape[-2:]))
        x = x.float()
        mean = x.new_tensor(LATENTS_MEAN).view(1, -1, 1, 1, 1)
        std = x.new_tensor(LATENTS_STD).view(1, -1, 1, 1, 1)
        x = (x - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=x.is_cuda and torch.cuda.is_bf16_supported()):
            emb = self.embed(x.new_tensor([[scale - 1]])).expand(x.shape[0], -1)
            x = self.run_blocks(self.in_blocks, _conv_tiled(self.conv_in, x, self.tile_frames), emb)
            x = F.interpolate(x, size=size, mode="trilinear", align_corners=False)
            x = self.run_blocks(self.out_blocks, self.spatial_residual(x), emb)
            x = _conv_tiled(self.conv_out, F.silu(self.norm_out(x.float()), inplace=True), self.tile_frames)
        return x.float() * std + mean

    def _forward_windowed(self, x, size):
        out_t, out_h, out_w = int(size[0]), int(size[1]), int(size[2])
        core = max(1, self.chunk_frames)
        blend = self.blend_frames
        acc = torch.zeros((x.shape[0], x.shape[1], out_t, out_h, out_w), dtype=torch.float32, device=x.device)
        wsum = torch.zeros((1, 1, out_t, 1, 1), dtype=torch.float32, device=x.device)
        for c0 in range(0, out_t, core):
            c1 = min(out_t, c0 + core)
            w0 = max(0, c0 - blend)
            w1 = min(out_t, c1 + blend)
            y = self._forward_once(x[:, :, w0:w1], (w1 - w0, out_h, out_w)).float()
            w = _window_weights(w0, w1, c0, c1, blend, x.device)
            acc[:, :, w0:w1] += y * w
            wsum[:, :, w0:w1] += w
            del y
        return (acc / wsum.clamp_min(1e-6)).to(dtype=x.dtype)

    @torch.inference_mode()
    def forward(self, x, size):
        if x.ndim != 5 or x.shape[1] != 24:
            raise ValueError("TaoMate-RefVSR 上采样器需要 MiniMax H3 视频 latent [B,24,T,H,W]。")
        frames = int(x.shape[2])
        hw_in = int(x.shape[3]) * int(x.shape[4])
        hw_out = int(size[1]) * int(size[2])
        tt_in = _tile_for(hw_in, self.tile_frames)
        tt_out = _tile_for(hw_out, self.tile_frames)
        windowed = bool(self.chunk_frames) and frames > self.chunk_frames + 2 * self.blend_frames
        logging.info("[P1_TaoMate] upscale x=[1,24,%d,%d,%d] -> size=%s | tile_frames: in=%d out=%d (auto=%s; hw in=%d out=%d) "
                     "chunk_frames=%d blend=%d -> %s | est_peak=%.1fG",
                     frames, x.shape[3], x.shape[4], tuple(size), tt_in, tt_out,
                     "yes" if not self.tile_frames else "no", hw_in, hw_out,
                     self.chunk_frames, self.blend_frames, "windowed" if windowed else "single-pass",
                     self.memory_required(x.shape, size) / 2**30)
        self._free_aux_models(x, size)
        if windowed:
            return self._forward_windowed(x, size)
        return self._forward_once(x, size)

    def _free_aux_models(self, x, size=None):
        """只在显存紧的时候卸掉辅助模型（VAE / 文本编码器…），扩散主模型不碰。"""
        try:
            need = self.memory_required(x.shape, size or (x.shape[2], x.shape[3], x.shape[4]))
            free = int(mm.get_free_memory(mm.get_torch_device()))
            if free >= need:
                return
            dropped = []
            for i in range(len(mm.current_loaded_models) - 1, -1, -1):
                lm = mm.current_loaded_models[i]
                patcher = getattr(lm, "model", None)
                inner = getattr(patcher, "model", None)
                name = inner.__class__.__name__ if inner is not None else ""
                if name in _AUX_CLASSES:
                    lm.model_unload()
                    mm.current_loaded_models.pop(i)
                    dropped.append(name)
            if dropped:
                mm.soft_empty_cache()
                logging.info("[P1_TaoMate] 显存紧（free %.2fG < need %.2fG），已卸辅助模型: %s",
                             free / 2**30, need / 2**30, ", ".join(dropped))
        except Exception as e:  # 卸载是保险丝，失败不影响主流程
            logging.warning("[P1_TaoMate] free aux skipped: %s", e)


def _window_weights(w0, w1, c0, c1, blend, device):
    """[w0,w1) 上的窗权重：核心 [c0,c1) 为 1，两侧各 blend 帧余弦斜坡（0→1 / 1→0）。"""
    t = torch.arange(w0, w1, device=device, dtype=torch.float32)
    w = torch.ones_like(t)
    if c0 > w0:
        n = c0 - w0
        m = t < c0
        w[m] = 0.5 - 0.5 * torch.cos(math.pi * ((t[m] - w0 + 0.5) / n))
    if c1 < w1:
        n = w1 - c1
        m = t >= c1
        w[m] = 0.5 - 0.5 * torch.cos(math.pi * ((w1 - t[m] - 0.5) / n))
    return w.view(1, 1, -1, 1, 1)


class P1_TaoMateUpscaleChunked:
    CATEGORY = "P1_时光"
    RETURN_TYPES = ("LATENT_UPSCALE_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model_name": (folder_paths.get_filename_list("latent_upscale_models"),),
            "tile_frames": ("INT", {"default": 0, "min": 0, "max": 64, "step": 1,
                                    "tooltip": "逐层时间分块块长（潜帧）；0=自动 按面积 clamp(98304//(H*W), 4, 24)，2K 潜格 96x168 时 = 6 帧"}),
            "chunk_frames": ("INT", {"default": 0, "min": 0, "max": 512, "step": 1,
                                     "tooltip": "整条前向时间窗核心帧数；0=关闭（只做逐层分块，精确）。>0 为近似模式，给超长片兜底"}),
            "blend_frames": ("INT", {"default": 5, "min": 1, "max": 64, "step": 1,
                                     "tooltip": "chunk_frames>0 时窗口两侧重叠的潜帧数（余弦权重融合）"}),
        }}

    def load(self, model_name, tile_frames=0, chunk_frames=0, blend_frames=5):
        path = folder_paths.get_full_path_or_raise("latent_upscale_models", model_name)
        state = comfy.utils.load_torch_file(path, safe_load=True)
        if (len(state) != 326 or "spatial_residual.depthwise.weight" not in state
                or any(t.dtype != torch.float32 for t in state.values())):
            raise ValueError("请选择 TaoMate-RefVSR-upsampler.safetensors（326 个 FP32 张量、含 spatial_residual）。")
        with torch.device("meta"):
            model = P1TaoMateUpsampler(tile_frames=tile_frames, chunk_frames=chunk_frames, blend_frames=blend_frames)
        model.load_state_dict(state, strict=True, assign=True)
        model.eval().requires_grad_(False)
        mm.archive_model_dtypes(model)
        patcher = comfy.model_patcher.CoreModelPatcher(
            model, load_device=mm.get_torch_device(), offload_device=mm.unet_offload_device(),
            fast_disk=comfy.storage.state_dict_fast_disk(state),
        )
        return (patcher,)


NODE_CLASS_MAPPINGS = {"P1_TaoMateUpscaleChunked": P1_TaoMateUpscaleChunked}
NODE_DISPLAY_NAME_MAPPINGS = {"P1_TaoMateUpscaleChunked": "P1_TaoMate放大（分块省显存）"}
