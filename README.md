# ddddocr-api (Rust)

[![CI / Release](https://github.com/sxhoio/ddddocr-native/actions/workflows/ci.yml/badge.svg)](https://github.com/sxhoio/ddddocr-native/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/sxhoio/ddddocr-native?include_prereleases)](https://github.com/sxhoio/ddddocr-native/releases)
[![Platforms](https://img.shields.io/badge/platform-linux%2Famd64%20%7C%20linux%2Farm64-blue)](https://github.com/sxhoio/ddddocr-native/pkgs/container/ddddocr-native)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

基于 **Rust + `ort`（静态链接 ONNX Runtime 1.31.0）+ `axum`** 构建的 `ddddocr` 独立单文件二进制 HTTP API 服务，面向 **Linux amd64 / arm64** 服务器与 `FROM scratch` 空容器部署。

- **零 Python / 零 OpenCV 运行时依赖**：纯 Rust 实现图像处理（PIL BT.601 灰度、Lanczos3 缩放、RGBA 白底合成、OpenCV 兼容 HSV 颜色过滤、YOLOX 416×416 预处理与 NMS、Canny + 积分图 `TM_CCOEFF_NORMED` 滑块匹配、差分对比）。
- **极致轻量 `FROM scratch` 开箱即用空容器**：静态链接 ONNX Runtime，默认镜像（`:latest` / `runtime`）直接内置 3 个官方 ONNX 模型（独立只读底层，业务更新不重复拉取模型），不含 shell / apt / 发行版文件，以非 root 用户运行。
  - 单文件二进制：**27.6 MiB**（28.97 MB）
  - 开箱即用容器镜像（`:latest`，内置 3 模型）：解压约 **119 MB**（拉取压缩约 **89 MB**，双架构共享同一份模型层）
  - 无模型精简变体（`:slim` / `--target runtime-slim`）：解压 **34.9 MB**（压缩 **13.9 MB**）
- **完整识别能力**：
  - OCR 文字识别：默认 `common_old.onnx`（13 MB）、Beta `common.onnx`（52 MB）、自定义 `dddd_trainer` ONNX + JSON 字符集
  - 字符集范围限制：支持预设 `0..=7`、字符串、字符列表；支持**单请求无状态传入**（无全局并发竞态）及 `/set_charset_range` 全局默认值
  - 概率与置信度输出（`probability=true`）、透明 PNG 白底修复（`png_fix=true`）、HSV 颜色过滤（12 种预设 + 自定义范围）
  - 目标检测（`common_det.onnx`，可配置 `score_threshold` / `nms_threshold`）
  - 滑块验证码：`slide_match`（RGBA 自动裁剪 + `simple_target`）与 `slide_comparison`
- **三协议兼容**：同一接口同时接受 `application/json`（Base64 / Data URI）、`application/x-www-form-urlencoded`（表单 Base64，自动兼容未转义 `+` 号）与 `multipart/form-data`（文件上传或表单 Base64），兼容 `ddddocr` 内置 API 与 `ddddocr-fastapi`。
- **修复上游 v1.6 精度回归**：内置 OCR 模型默认采用与训练及 v1.5 一致的 `[-1, 1]` 归一化（`(x / 255.0 - 0.5) * 2.0`），并在字符集限定时仅在允许字符子集（含 blank `""`）上执行 argmax；如需兼容 v1.6 的 `[0, 1]` 归一化可传 `--norm-zero-one true`。

## 目录结构

```text
ddddocr-api/
├── .github/
│   └── workflows/
│       └── ci.yml          # GitHub Actions CI/CD（原生 amd64 + arm64 测试、冒烟、多架构镜像与 Release 发布）
├── Cargo.toml
├── Cargo.lock
├── Dockerfile              # 多阶段多架构构建（linux/amd64 + linux/arm64，binary / models-export / runtime / runtime-slim）
├── docker-compose.yml
├── Makefile
├── .env.example
├── LICENSE
├── assets/
│   ├── charset_old.json    # 内嵌 common_old.onnx 字符集（8210 项）
│   └── charset_beta.json   # 内嵌 common.onnx 字符集（8210 项）
├── models/                 # 外置 ONNX 模型目录（.onnx 已 .gitignore）
│   └── README.md
├── scripts/
│   ├── verify_parity.py    # 端到端接口与回归校验脚本
│   └── benchmark_compare.py # 与 Python ddddocr（v1.5 / v1.6）批量精度对比脚本
└── src/
    ├── main.rs             # CLI 入口、--healthcheck 探活、优雅停机
    ├── config.rs           # CLI 参数与 DDDDOCR_* 环境变量
    ├── error.rs            # 统一错误码与 JSON 响应
    ├── engine/             # charset / color_filter / image_util / ocr / detection / slide
    └── api/                # axum router / schemas / handlers / openapi / auth
```

## 快速开始

### 1. Docker 直接运行（开箱即用，无需挂载模型）

默认 `latest` 镜像已内置官方 `sml2h3/ddddocr`（v1.6.1）全部 3 个模型（`common_old.onnx`、`common.onnx`、`common_det.onnx`，构建期校验 SHA256），支持 `linux/amd64` 与 `linux/arm64`，拉取即可直接识别：

```bash
docker run -d --name ddddocr-api --restart unless-stopped \
  -p 127.0.0.1:8080:8080 \
  ghcr.io/sxhoio/ddddocr-native:latest

curl http://127.0.0.1:8080/health
```

> 也支持从 Docker Hub（`sxhoio/ddddocr-native:latest`）或已同步的镜像仓库拉取。

或使用 Docker Compose：

```bash
cp .env.example .env
docker compose up -d
```

**只启用 52 MB `common.onnx`（Beta）作为默认 OCR（最省内存，约 96 MiB）**：

```bash
docker run -d --name ddddocr-api --restart unless-stopped \
  -p 127.0.0.1:8080:8080 \
  -e DDDDOCR_OCR=false \
  -e DDDDOCR_BETA=true \
  -e DDDDOCR_DET=false \
  -e DDDDOCR_DEFAULT_MODEL=beta \
  -e DDDDOCR_API_KEY="your-secret-token" \
  ghcr.io/sxhoio/ddddocr-native:latest
```

**使用无模型精简镜像（`:slim`，外置挂载官方或自定义模型）**：

```bash
docker run -d --name ddddocr-api --restart unless-stopped \
  -p 127.0.0.1:8080:8080 \
  -v "$(pwd)/models:/app/models:ro" \
  ghcr.io/sxhoio/ddddocr-native:slim
```

> **覆盖或加载自定义模型**：使用 `:latest` 镜像时同样可通过 `-v "$(pwd)/models:/app/models:ro"` 覆盖内置模型目录或挂载自定义 `dddd_trainer` 模型。目录中缺少某个模型会自动跳过并在 `/health` 中标记 `loaded: false`，不阻塞启动；若通过 `--ocr-model` / `--beta-model` / `--det-model` / `--custom-model` 显式指定路径且文件不存在，则会快速失败报错。

### 2. Linux 裸机直接运行（amd64 / arm64）

从 [GitHub Releases](https://github.com/sxhoio/ddddocr-native/releases) 下载对应架构的单文件二进制（`ddddocr-api-linux-amd64` 或 `ddddocr-api-linux-arm64`），并准备好 `./models/` 目录下的 `.onnx` 模型文件（可运行 `make download-models` 自动下载并校验 SHA256，详见 [models/README.md](models/README.md)）：

```bash
chmod +x ./ddddocr-api-linux-amd64   # ARM64 使用 ddddocr-api-linux-arm64
./ddddocr-api-linux-amd64 --models-dir ./models --host 127.0.0.1 --port 8080
```

仅加载自定义 `dddd_trainer` 模型：

```bash
./ddddocr-api-linux-amd64 \
  --ocr false --beta false --det false \
  --custom-model ./models/my_model.onnx \
  --custom-charset ./models/my_charsets.json \
  --default-model custom
```

## 从源码构建（Linux amd64 / arm64）

```bash
# 构建单架构开箱即用镜像（内置官方 3 模型 + 自动执行 cargo test --release --locked）
make docker-build                        # 默认 linux/amd64
make docker-build PLATFORM=linux/arm64   # 构建 linux/arm64

# 构建双架构联合镜像（linux/amd64 + linux/arm64，内置官方 3 模型）
make docker-build-multiarch

# 构建无模型精简镜像（外置挂载 ./models）
make docker-build-slim

# 导出独立 Linux ELF 二进制到 ./dist/
make export-binary                       # 导出 ./dist/ddddocr-api-linux-amd64
make export-binary PLATFORM=linux/arm64  # 导出 ./dist/ddddocr-api-linux-arm64
make export-binaries                     # 同时导出 amd64 + arm64

# 下载并校验官方 ONNX 模型到 ./models/（供裸机或 :slim 镜像挂载）
make download-models
```

## CI/CD 自动构建（GitHub Actions）

仓库内置 [.github/workflows/ci.yml](.github/workflows/ci.yml)，在公开仓库上直接使用 GitHub 免费原生双架构 Runner（`ubuntu-24.04` 对应 `linux/amd64`，`ubuntu-24.04-arm` 对应 `linux/arm64`，无需 QEMU 模拟），自动完成编译、`cargo test --release --locked` 单元测试、`FROM scratch` 容器 HTTP 冒烟校验、多架构 OCI 镜像合并发布与 GitHub Release 二进制打包：

- **默认镜像仓库（GHCR，零额外配置）**：自动使用内置 `GITHUB_TOKEN` 推送至 `ghcr.io/<owner>/<repo>`（首次推送后可在 GitHub Packages 设置中将包可见性切换为 Public）。
- **触发与标签规则**：
  - 推送 `main`：发布多架构 `latest`、`sha-<7位>` 以及精简版 `slim`、`sha-<7位>-slim`
  - 推送 `v*` 标签：发布 `<tag>`、`<tag>-slim`、`sha-<7位>`、`sha-<7位>-slim`（正式语义版本 `vX.Y.Z` 同时更新 `vX.Y`、`vX.Y-slim`、`latest`、`slim`），并自动创建 **GitHub Release** 附带 `ddddocr-api-linux-amd64`、`ddddocr-api-linux-arm64` 与 `SHA256SUMS.txt`
  - `pull_request`：执行原生双架构构建、单元测试与 API 冒烟测试，不推送
  - `workflow_dispatch`：支持手动触发，可按需开关推送与 `:slim` 变体
- **可选多仓库镜像同步（不重复编译，通过 `skopeo` 直接同步多架构 Manifest）**：

| 目标仓库 | 需配置的 Repository Secrets（未配置时自动跳过） |
| --- | --- |
| **Docker Hub** | `DOCKERHUB_USERNAME`、`DOCKERHUB_TOKEN`（可选变量 `DOCKERHUB_REPOSITORY`，默认同仓库名） |
| **阿里云 ACR** | `ALIYUN_REGISTRY_URL`、`ALIYUN_REGISTRY_USERNAME`、`ALIYUN_REGISTRY_PASSWORD`、`ALIYUN_NAMESPACE`、`ALIYUN_REPOSITORY` |

## 启动参数与环境变量

| CLI 参数 | 环境变量 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--host` | `DDDDOCR_HOST` | `0.0.0.0` | 监听地址 |
| `-p, --port` | `DDDDOCR_PORT` | `8080` | 监听端口 |
| `--models-dir` | `DDDDOCR_MODELS_DIR` | `./models` | 外置 ONNX 模型目录 |
| `--ocr` | `DDDDOCR_OCR` | `true` | 是否加载 `common_old.onnx` |
| `--beta` | `DDDDOCR_BETA` | `true` | 是否加载 `common.onnx` |
| `--det` | `DDDDOCR_DET` | `true` | 是否加载 `common_det.onnx` |
| `--ocr-model` | `DDDDOCR_OCR_MODEL` | - | 显式指定默认 OCR 模型路径 |
| `--beta-model` | `DDDDOCR_BETA_MODEL` | - | 显式指定 Beta OCR 模型路径 |
| `--det-model` | `DDDDOCR_DET_MODEL` | - | 显式指定目标检测模型路径 |
| `--custom-model` | `DDDDOCR_CUSTOM_MODEL` | - | 自定义 `dddd_trainer` ONNX 路径 |
| `--custom-charset` | `DDDDOCR_CUSTOM_CHARSET` | - | 自定义字符集 JSON 路径 |
| `--default-model` | `DDDDOCR_DEFAULT_MODEL` | `default` | 未指定时使用的模型：`default` \| `beta` \| `custom` |
| `--norm-zero-one` | `DDDDOCR_NORM_ZERO_ONE` | `false` | 改用 `[0, 1]` 归一化（默认 `[-1, 1]`） |
| `--pool-size` | `DDDDOCR_POOL_SIZE` | `1` | 每个模型池化的 ORT Session 数量 |
| `--intra-threads` | `DDDDOCR_INTRA_THREADS` | `0` | 单 Session intra-op 线程数（`0` 为 ORT 默认） |
| `--inter-threads` | `DDDDOCR_INTER_THREADS` | `1` | 单 Session inter-op 线程数 |
| `--max-image-bytes` | `DDDDOCR_MAX_IMAGE_BYTES` | `8388608` | 单图最大字节数（8 MiB） |
| `--max-image-side` | `DDDDOCR_MAX_IMAGE_SIDE` | `4096` | 单图最大宽/高像素 |
| `--max-body-bytes` | `DDDDOCR_MAX_BODY_BYTES` | `25165824` | HTTP 请求体上限（24 MiB） |
| `--api-key` | `DDDDOCR_API_KEY` | - | 可选鉴权密钥（`Authorization: Bearer <key>` 或 `X-API-Key: <key>`） |
| `--log-level` | `DDDDOCR_LOG_LEVEL` | `info` | 日志级别（若设置 `RUST_LOG` 则以其为准） |
| `--healthcheck` | - | `false` | 探测 `127.0.0.1:<port>/health`，HTTP 200 返回 0（供 `scratch` 探活） |

## API 接口说明

访问 `GET /docs` 查看 Swagger UI，`GET /openapi.json` 获取 OpenAPI 3.0.3 规范。`GET /`、`/health`、`/docs`、`/openapi.json` 不受 `--api-key` 限制。

### 统一响应格式

```json
{
  "code": 200,
  "message": "success",
  "result": "3n3d",
  "model": "default",
  "processing_time": 0.009812
}
```

### 1. OCR 识别：`POST /ocr` / `POST /ocr/file`

```bash
# Multipart 文件上传
curl -X POST http://127.0.0.1:8080/ocr \
  -F "file=@captcha.png" \
  -F "model=beta" \
  -F "colors=green" \
  -F "charset_range=6"

# JSON Base64
IMG=$(base64 -w0 captcha.png 2>/dev/null || base64 -i captcha.png | tr -d '\n')
curl -X POST http://127.0.0.1:8080/ocr \
  -H 'Content-Type: application/json' \
  -d "{\"image\":\"$IMG\",\"probability\":false,\"png_fix\":false}"

# Form URL-Encoded Base64（兼容未 URL 编码的 '+'）
curl -X POST http://127.0.0.1:8080/ocr \
  -H 'Content-Type: application/x-www-form-urlencoded' \
  --data-urlencode "image=$IMG" \
  -d "model=beta&colors=green"
```

- **字符集预设（`charset_range` / `charsets`）**：`0` 纯数字 · `1` 小写 · `2` 大写 · `3` 大小写 · `4` 小写+数字 · `5` 大写+数字 · `6` 大小写+数字 · `7` 排除英数；也可直接传字符串或字符串数组。
- **内置颜色预设（`colors`）**：`red`, `green`, `blue`, `yellow`, `orange`, `purple`, `pink`, `brown`, `cyan`, `black`, `white`, `gray`；自定义 OpenCV HSV（`H: 0..180, S: 0..255, V: 0..255`）支持 `{"my_color": [[90,30,30],[110,255,255]]}` 或 `[[[90,30,30],[110,255,255]]]`。

### 2. 目标检测：`POST /det` / `POST /detection` / `POST /det/file`

```bash
curl -X POST "http://127.0.0.1:8080/det?score_threshold=0.1&nms_threshold=0.45" \
  -F "file=@click_captcha.jpg"
```

### 3. 滑块匹配：`POST /slide_match` 与差分比较：`POST /slide_comparison`

```bash
curl -X POST http://127.0.0.1:8080/slide_match \
  -F "target_file=@slider.png" -F "background_file=@bg.png" -F "simple_target=false"

curl -X POST http://127.0.0.1:8080/slide_comparison \
  -F "target_file=@gap.png" -F "background_file=@full_bg.png" -F "threshold=80"
```

### 4. 全局默认字符集：`POST /set_charset_range`

```bash
curl -X POST http://127.0.0.1:8080/set_charset_range \
  -H 'Content-Type: application/json' -d '{"charset_range": 0}'   # 传 null 清空
```

## 与 Python `ddddocr` 实测对比

在同等 `linux/amd64` + `--cpus=2` 环境下与精简版 Python FastAPI（`python:3.12-slim` + `opencv-python-headless`）实测结果：

- **识别一致率**：
  - OCR（Default + Beta 合计 328 次）：与 Python v1.5.8 忽略大小写一致率 **99.70%（327/328）**，真值准确率 Rust **97.26%** ≥ v1.5.8 **96.95%** > v1.6.1 **94.82%**
  - 目标检测（20 场景 / 87 框）：平均 IoU **0.9862**，平均坐标差 **0.83 px**
  - `slide_comparison`（20 组）：**100%（20/20）** 逐像素一致
- **资源与速度**：
  - 硬盘：单二进制 **27.6 MiB** vs Python `/usr/local` **426.1 MB**；`FROM scratch` 精简镜像 **34.9 MB（压缩 13.9 MB）** vs 精简 Python 镜像 **726 MB**
  - 内存：单模型 52 MB `common.onnx` 仅 **96.2 MiB**；3 模型双并发峰值 **259.4 MiB** vs Python `workers=2` **502.6 MiB（-48.4%）**
  - CPU（8 并发 OCR）：单请求 CPU 时间省 **20%–27%**，吞吐高 **12%–22%**；冷启动 **0.47–0.65 s** vs Python **1.74–2.08 s**

可使用内置脚本对自有验证码目录复测：

```bash
python3 scripts/verify_parity.py http://127.0.0.1:8080 ./samples
python3 scripts/benchmark_compare.py --url http://127.0.0.1:8080 --ocr-dir /path/to/captchas --labeled
```

## 常见问题与已知限制（FAQ & Known Issues）

### 1. 裸机运行的系统与 CPU 要求是什么？
`ort 2.0.0-rc.15` 预编译的静态 ONNX Runtime 1.31.0 基于较新工具链构建：
- **glibc >= 2.38** 且 **libstdc++6 (GCC 13+)**：可直接裸机运行在 **Ubuntu 24.04+ / Debian 13 (trixie)+ / Fedora 39+ / RHEL 10+**。
- **Ubuntu 22.04 / Debian 12 / CentOS 7 等旧系统**：请直接使用本仓库的 `FROM scratch` Docker 镜像，镜像已内置匹配的 5 个基础 `.so`，不依赖宿主机 glibc。
- **CPU 指令集（AVX2）**：预编译 ONNX Runtime 要求 x86_64 CPU 支持 AVX2（Intel Haswell 2013 / AMD Excavator 2015 及之后均支持）。在 Apple Silicon Mac 上通过 OrbStack / Rosetta 2 运行 `linux/amd64` 容器时，启动日志会出现 `WARNING: This CPU does not support AVX2`，常规推理仍可正常工作，但生产环境建议部署在原生 x86_64 AVX2 或 ARM64 服务器上以获得最佳吞吐与延迟。

### 2. `FROM scratch` 镜像里为什么还有 5 个 `.so`？能进 shell 调试吗？
- 因为 `ort` 官方预编译静态库面向 `x86_64-unknown-linux-gnu` / `aarch64-unknown-linux-gnu`（非 `musl`），容器内除 `ddddocr-api` 二进制外仅包含 `libc.so.6`、`libstdc++.so.6`、`libm.so.6`、`libgcc_s.so.1` 以及对应架构动态链接器（`ld-linux-x86-64.so.2` 或 `ld-linux-aarch64.so.1`，合计 **5.0–5.7 MiB**），不含任何发行版工具。
- 容器内**没有 `/bin/sh`、`bash`、`curl`**，不支持 `docker exec -it ddddocr-api sh`；查看运行状态请使用 `docker logs ddddocr-api`，健康检查请使用内置的 `ddddocr-api --healthcheck`。

### 3. 为什么 OCR 结果偶尔和 `ddddocr` v1.6.1 不一致？
- 上游 v1.6.x 重构时误将内置 OCR 归一化从 `[-1, 1]` 改为 `[0, 1]`，并改为全局 argmax 后再过滤字符集，导致部分中文与限定字符场景准确率下降。
- 本项目默认采用与权重训练一致的 `[-1, 1]` 归一化与子集 argmax；若你的业务强依赖 v1.6.1 的精确输出行为，可传 `--norm-zero-one true`（或 `DDDDOCR_NORM_ZERO_ONE=true`）切换。

### 4. `common_old.onnx`（13 MB）和 `common.onnx`（52 MB）怎么选？
- 两者字符集同为 8,210 项，均为 `ddddocr` v1.6.1 官方最新内置权重（最后更新于 v1.5.1）。
- 常规英数与普通中文上 `common_old.onnx` 体积小、速度快、准确率通常不输 Beta；复杂/特定字体可切 `beta` 对比。若只需其中一套，建议把另一套和 `det` 设为 `false`，可将常驻内存从 ~240 MiB 降到 **~95 MiB**。

### 5. 英文字母大小写识别偶尔和原图不同？
- 这是 `ddddocr` 模型本身的特征（例如 `C/c`、`O/o`、`V/v`、`W/w`、`H/h` 在无上下文时容易输出小写），与官方 Python 版行为一致；业务侧比对常规验证码建议忽略大小写，或配合 `charset_range=1`（纯小写）/ `2`（纯大写）。

### 6. 已知限制：`slide_match` 在弱边缘/高压缩滑块上的精度与耗时
- **精度**：当前 `src/engine/slide.rs` 使用 `imageproc::edges::canny`（内置 `sigma=1.4` 高斯模糊 + L2 梯度），在清晰/凹凸拼图/阴影滑块上表现良好，但在**本身模糊且低质量 JPEG 压缩的弱边缘缺口**上会因二次模糊导致命中率低于 OpenCV `cv2.Canny(100, 200)`（实测 33% vs 100%）。
- **耗时**：`TM_CCOEFF_NORMED` 目前采用空域积分图滑动窗口，比 OpenCV FFT 加速版慢约 4–5 倍。
- 若业务重度依赖复杂弱边缘 `slide_match`，后续计划将边缘检测替换为无高斯模糊的纯 Rust 3×3 Sobel L1 Canny（与 OpenCV 参数完全对齐）。

### 7. 多核并发怎么配置 `--pool-size` 和线程数？
- 单 Session 默认会被同一模型的并发请求互斥访问；多核服务器上建议按 CPU 核数拆分，例如 4 核可配 `DDDDOCR_POOL_SIZE=2` + `DDDDOCR_INTRA_THREADS=2`（或 `POOL_SIZE=4` + `INTRA_THREADS=1`）。注意 `pool-size` 会线性增加已加载模型的内存占用，建议关闭不需要的模型。

### 8. 对公网暴露（如 Cloudflare Tunnel / Nginx 反代）的安全建议
- 宿主机端口默认只绑定 `127.0.0.1:8080`（见 `docker-compose.yml`），不要直接对公网暴露裸端口。
- 映射公网域名时务必设置 `DDDDOCR_API_KEY`，并在反代层配置限流与请求体上限（服务内置 `DDDDOCR_MAX_IMAGE_BYTES`、`DDDDOCR_MAX_IMAGE_SIDE` 防解压炸弹校验）。

## 致谢

- [sml2h3/ddddocr](https://github.com/sml2h3/ddddocr) & [sml2h3/ddddocr-fastapi](https://github.com/sml2h3/ddddocr-fastapi) — 上游开源模型与接口参考
- [pykeio/ort](https://github.com/pykeio/ort) — Rust ONNX Runtime 绑定与静态链接支持
- [tokio-rs/axum](https://github.com/tokio-rs/axum) — 异步 HTTP 服务框架

## License

[MIT](LICENSE)
