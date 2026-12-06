# GeRE-Film-Legacy (구 플러그인 버전 아카이브 · `1.0-beta-GeRE`)

[简体中文](README.md) · [繁體中文](README.zh-TW.md) · [English](README.en.md) · [日本語](README.ja.md) · **한국어**

> **아카이브 및 이전 안내**: 본 저장소(구 `Photo-cull-GeRE-film`)는 [`GeRE-Studio`](https://github.com/Hastin-moe/GeRE-Studio) `Pre-A-GeRE-G2` 에 동봉된 `PhotoCullFilm.app`(`1.0-beta-GeRE`) 및 `win-cuda-port` 브랜치에 대응하는 **GPLv3 공개 소스 아카이브**입니다.
> 현재 개발은 완전히 독립된 단독 실행 워크스테이션 저장소 **[`Hastin-moe/GeRE-Film`](https://github.com/Hastin-moe/GeRE-Film)**(`<50ms` 즉시 기동, Mac Metal + Win CUDA 단일 브랜치 통합, Classic 13종 리얼 필름 포맷, 4줄 라이트테이블, 3단계 병렬 현상 탱크)로 이전되었습니다.

## `1.0-beta-GeRE` 요약

1. **4단계 제로 컬러 노이즈 순수 은염 파이프라인**: 엣지 보존 RAW 컬러 노이즈 제거 + 순수 은염 그레인(컬러 노이즈 `0%` 기본) + 휘도 스캐너 샤프닝(50MP `.ARW` 컬러 노이즈 `-68.2%`).
2. **5개 국어 암실 UI 및 메모리카드 보호**: `zh-CN / zh-TW / en / ja / ko` 지원, 필름 20종 + 인화지 8종, 밀착 인화(`C`), A/B 비교(`\`), 측광 잠금 및 `DCIM` 메모리카드 100% 제로 쓰기 보호.
3. **브랜치**: `main`(macOS Apple Silicon Metal) 및 `win-cuda-port`(Windows NVIDIA CUDA).

- 차세대 독립 앱: [`Hastin-moe/GeRE-Film`](https://github.com/Hastin-moe/GeRE-Film) · 통합 허브: [`Hastin-moe/GeRE-Studio`](https://github.com/Hastin-moe/GeRE-Studio) · [`Hastin-moe/GeRE-Studio-Win`](https://github.com/Hastin-moe/GeRE-Studio-Win)
- [저장소 안내 (`仓库说明.md`)](仓库说明.md) · [CHANGELOG.md](CHANGELOG.md) · 라이선스: **GPL-3.0-or-later**([LICENSE](LICENSE), Andrea Volpato의 [spektrafilm](https://github.com/andreavolpato/spektrafilm) 기반).
