# GeRE-Film-Legacy（旧插件版历史归档 · `1.0-beta-GeRE`）

**简体中文** · [繁體中文](README.zh-TW.md) · [English](README.en.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

> **归档与迁移声明**：本仓库（原 `Photo-cull-GeRE-film`）是早期作为插件接入主程序时期的 **GPLv3 公开历史源码归档仓**（对应 [`GeRE-Studio`](https://github.com/Hastin-moe/GeRE-Studio) `Pre-A-GeRE-G2` 发布包中的 `PhotoCullFilm.app` `1.0-beta-GeRE`，及 `win-cuda-port` 分支）。
> 现已全面升级并独立脱离为全新的自启动工作站仓库 **[`Hastin-moe/GeRE-Film`](https://github.com/Hastin-moe/GeRE-Film)**（`<50ms` 极速冷启、Mac Metal + Win CUDA 单仓统一、Classic 13 种真实胶片画幅装卷裁切、4 条均分看片台与 3 阶段并发冲印罐）。

---

## 本归档版本（`1.0-beta-GeRE`）技术摘要

基于 Andrea Volpato 开发的 **[spektrafilm](https://github.com/andreavolpato/spektrafilm)** 物理光谱模型与早期 `photo-cull-film 1.0-beta` MLX 移植底座，`1.0-beta-GeRE` 实现了以下核心能力：

1. **四级零彩噪纯银盐光化学链路**：进入胶片模拟前的 Metal/CUDA 亮度引导保边 RAW 去彩噪 + 负片密度残差正交投影纯银盐颗粒（默认 `0%` 颗粒彩噪）+ 保色相亮度扫描锐化（50MP 索尼 `.ARW` 彩噪降低 **`-68.2%`**）。
2. **现代五语数字暗房界面**：支持 `zh-CN / zh-TW / en / ja / ko` 五语切换，提供 20 款胶片 + 8 款相纸、34 组预设、接触印相（`C`）、留样对照（`\`）、锁定当前测光、局部原尺寸放大查看器，以及 `DCIM` 存储卡 **100% 零写入保护**。
3. **双平台历史分支**：`main` 分支对应 macOS Apple Silicon (`MLX Metal`)，`win-cuda-port` 分支对应 Windows 11 + NVIDIA CUDA (`CuPy`) 移植版。

## 启动与测试（历史版本）

```bash
# macOS 双击 Launch-Film-Lab.command，或命令行运行：
python3 tools/setup_env.py
.venv/bin/python -m photo_cull_film
.venv/bin/python tests/run.py
```

## GeRE-Studio 家族仓库导航

- 新一代独立胶片暗房：**[`Hastin-moe/GeRE-Film`](https://github.com/Hastin-moe/GeRE-Film)**
- 跨平台统一公开总枢纽：[`Hastin-moe/GeRE-Studio`](https://github.com/Hastin-moe/GeRE-Studio) · Windows 公开仓：[`Hastin-moe/GeRE-Studio-Win`](https://github.com/Hastin-moe/GeRE-Studio-Win)
- 历史插件归档：**[`Hastin-moe/GeRE-Film-Legacy`](https://github.com/Hastin-moe/GeRE-Film-Legacy)** *(本仓)* · [仓库说明](仓库说明.md) · [CHANGELOG.md](CHANGELOG.md)

## 许可证与致谢

本仓库代码按 **GNU General Public License v3.0 or later（GPL-3.0-or-later）** 公开授权（见 [LICENSE](LICENSE)）。光谱胶片与印放物理模型由 **[spektrafilm](https://github.com/andreavolpato/spektrafilm)** © Andrea Volpato（GPLv3；光谱数据集 CC BY-SA 4.0，见 `licenses/`）提供；工作流理念致敬 [`Photo-cull-RE`](https://github.com/Hastin-moe/Photo-cull-RE)。
