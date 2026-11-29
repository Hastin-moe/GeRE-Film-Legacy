# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""加速后端：Apple GPU（MLX／Metal）上的 spektrafilm 管线，以及按硬件自动配置。

原则：
  · 精度以 spektrafilm 原版（float64、CPU）为参考，GPU 版（float32）逐阶段复刻同样的算法，不用 LUT、降采样之类的近似。
    实测（颗粒、眩光关）：16 位输出 99% 像素 ≤ 4.5 级，8 位输出 ≥ 99.7% 像素完全相同、其余差 1 级。
    差异集中在最暗的高饱和通道（float32 舍入经 XYZ→RGB 相减和 sRGB 暗部斜率放大），每一步单独看都在 1e-6 量级。
  · spektrafilm 的代码一行不改：曲线、光谱、光源、归一化系数等常数仍由 spektrafilm 自己算，
    GPU 只做「每张图」那部分的计算。
  · 档位（块大小、流水线深度……）只影响速度和内存，不影响像素。

模块：
  hw        硬件检测、参数推导、首次校准、缓存（~/.photo-cull/film-hw.json）、用户覆盖
  mx_ops    MLX 基础运算（模糊、插值、2D LUT、CAM16 色域压缩、sRGB 编码、随机数）
  kernels   Metal 内核源码（IIR 高斯、泊松抽样）
  grain     颗粒（GPU 计数器随机数；和原版同分布，原版本身也不能逐像素复现，见 grain.py）
  gpu_sim   GPU 管线 GpuSimulator，接口和 spektrafilm 的 Simulator 一样（process(image)）
  cpu_tiled CPU 后备：spektrafilm 原版，印放、扫描按横条分给多个进程（共享内存），结果和原版逐位相同
  support   模糊核、有效半径（只用 numpy）
"""
