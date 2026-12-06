# GeRE-Film-Legacy（旧プラグイン版アーカイブ · `1.0-beta-GeRE`）

[简体中文](README.md) · [繁體中文](README.zh-TW.md) · [English](README.en.md) · **日本語** · [한국어](README.ko.md)

> **アーカイブおよび移行のお知らせ**：本リポジトリ（旧 `Photo-cull-GeRE-film`）は、[`GeRE-Studio`](https://github.com/Hastin-moe/GeRE-Studio) `Pre-A-GeRE-G2` 同梱の `PhotoCullFilm.app`（`1.0-beta-GeRE`）および `win-cuda-port` ブランチに対応する **GPLv3 公開ソースアーカイブ**です。
> 現在の開発は、完全独立起動型の **[`Hastin-moe/GeRE-Film`](https://github.com/Hastin-moe/GeRE-Film)**（`<50ms` 高速起動、Mac Metal + Win CUDA 単一ブランチ統合、Classic 13 フィルム画角、4 列ライトテーブル、3 ステージ並列現像タンク）へ移行しています。

## `1.0-beta-GeRE` 概要

1. **4 段階ゼロ色ノイズ純銀塩パイプライン**：エッジ保持 RAW 色ノイズ除去＋純銀塩グレイン（色ノイズ `0%` 既定）＋輝度スキャナーシャープニング（50MP `.ARW` 色ノイズ `-68.2%`）。
2. **5 言語デジタル暗室＆カード保護**：`zh-CN / zh-TW / en / ja / ko` 対応、フィルム 20 種＋印画紙 8 種、コンタクトシート（`C`）、A/B 比較（`\`）、露出ロック、`DCIM` カード 100% ゼロ書き込み保護。
3. **ブランチ**：`main`（macOS Apple Silicon Metal）／`win-cuda-port`（Windows NVIDIA CUDA）。

- 次世代独立アプリ：[`Hastin-moe/GeRE-Film`](https://github.com/Hastin-moe/GeRE-Film) · 統合ハブ：[`Hastin-moe/GeRE-Studio`](https://github.com/Hastin-moe/GeRE-Studio) · [`Hastin-moe/GeRE-Studio-Win`](https://github.com/Hastin-moe/GeRE-Studio-Win)
- [リポジトリ案内 (`仓库说明.md`)](仓库说明.md) · [CHANGELOG.md](CHANGELOG.md) · ライセンス：**GPL-3.0-or-later**（[LICENSE](LICENSE)、Andrea Volpato 氏の [spektrafilm](https://github.com/andreavolpato/spektrafilm) を使用）。
