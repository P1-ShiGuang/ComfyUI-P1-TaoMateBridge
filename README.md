# ComfyUI-P1-TaoMateBridge

P1_时光 自研节点：**`P1_TaoMate放大（分块省显存）`**（`P1_TaoMateUpscaleChunked`）

TaoMate-RefVSR 潜空间放大器（upsampler）的**加载 + 执行**节点，用来替换官方节点 `TaoMateUpsamplerLoader`。
输出仍然是 `LATENT_UPSCALE_MODEL`，直接接 ComfyUI 原生 `MiniMaxH3LatentUpscaleWithModel` —— **工作流连线、下游一律不动**。

节点路径：`P1_时光 / P1_TaoMate放大（分块省显存）`

---

## 为什么需要它

TaoMate-RefVSR 的 latent upsampler 在官方节点里对**整条 latent** `(B,512,T,H,W)` 一次做 3×3×3 卷积：
2K / 121 帧时单个 512→512 卷积的 cuDNN im2col 一次要 **≈13.29 GiB** 单块显存
→ 20 GB 卡（RTX 3080 等）**驱动级报错 `nvlddmkm 153` 直接闪退**。

本节点只改**执行方式**，数学运算、顺序、精度与原版完全一致：

- 每个 3×3×3 卷积按**时间分块**（两侧各 ±1 帧 halo，kernel=3 数值精确等价）
  块长按面积自动：`tile_frames = clamp(98304 // (H*W), 4, 24)`（2K 潜格 96×168 → 6 帧）
- 卷积走 `channels_last_3d`（与 ComfyUI 原生 `latent_upscaler.conv3d_cl` 同一路径，避免 cuDNN im2col 退化）
- 其余算子（GroupNorm 整条统计量、SpatialResidual、TemporalConv 5 帧 dwconv…）保持原版写法
- 可选 `chunk_frames > 0`：整条前向再按时间窗粗分块（两侧各 `blend_frames` 帧、余弦权重归一化融合）。
  整网时间感受野约 ±74 潜帧，所以此路是近似，**只给超长片 / 极小显存兜底，默认关（0）**
- 执行前显存不够时会卸掉别的辅助模型（视频/音频 VAE、文本编码器等），不碰扩散主模型

---

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/P1-ShiGuang/ComfyUI-P1-TaoMateBridge.git
```

重启 ComfyUI。**无额外 pip 依赖**（用 ComfyUI 自带 torch / numpy）。

环境要求：较新的 ComfyUI（带 MiniMax-H3 潜空间放大，`comfy.ldm.minimax.latent_upscaler`；在 0.49.x 实测）。

---

## 模型（先放好）

| 文件 | 大小 | 放到 |
|---|---|---|
| `TaoMate-RefVSR-upsampler.safetensors` | 1.38 GB | `ComfyUI/models/latent_upscale_models/` |

来源：
- https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR
- https://huggingface.co/Denoche/ComfyUI-TaoMate-RefVSR

（`model_name` 默认自动挑 `*TaoMate*upsampler*`；也可下拉指定，或填错名字会在下拉列表里重选。）

---

## 节点参数

| 输入 | 默认 | 说明 |
|---|---|---|
| `model_name` | auto | `latent_upscale_models` 下拉；自动挑 `*TaoMate*upsampler*` |
| `tile_frames` | 0 | 0 = 按面积自动（2K 潜格 96×168 → 6 帧）；手动填则按你填的 |
| `chunk_frames` | 0 | 0 = 关（推荐）；>0 = 整条按时间窗分块的近似兜底（超长片/极小显存） |
| `blend_frames` | 5 | 仅 `chunk_frames>0` 时生效：分块两侧融合帧数 |

日志示例（RTX 3080 20G，2K 5s）：

```
[P1_TaoMate] upscale x=[1,24,37,32,56] -> size=(37, 96, 168) | tile_frames: in=24 out=6 (auto=yes; hw in=1792 out=16128) chunk_frames=0 blend=5 -> single-pass | est_peak=8.5G
```

---

## 配套

- 整条 tela 引擎链（单节点替代官方整条采样链、支持时间滑窗长片）见：**ComfyUI-P1-TelaUpscale**
  https://github.com/P1-ShiGuang/ComfyUI-P1-TelaUpscale

---

## License / 致谢

- 本仓库代码（`upsampler.py` + `__init__.py`）：**MIT**，© 2026 P1_ShiGuang
- TaoMate-RefVSR：TaoLiveAIGC（TaoLiveAIGC/TaoMate-RefVSR），底模 MiniMax-H3（MiniMax H3 Community License，研究/演示用途）
- 潜空间放大器架构基于 LBH-123-AI 的 3D latent upsampler（MIT），由 TaoMate 作者适配为 RefVSR 配套版
- 模型权重版权归原作者，本仓库只含自研节点代码
