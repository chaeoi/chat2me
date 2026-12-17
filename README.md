# Chat2Me

[查看 2.0 实机测试、模型选择、部署与回退方法](benchmarks/README.md)

Chat2Me 是一套面向机器人本体部署的中文语音交互系统。当前目标平台是 NVIDIA Jetson / ARM64，默认外设包括 ReSpeaker USB 麦克风阵列、ALSA 或 PulseAudio 扬声器，以及通过 USB Serial/JTAG 连接的 ESP32-S3 状态屏。

系统由六个容器组成：`chat2me-speech` 负责唤醒、录音、播放和状态；`chat2me-asr` 负责语音识别；`chat2me-core` 负责编排、安全策略、固定问答和意图路由；`chat2me-llm` 负责本地 Ollama 与在线 OpenAI-compatible 模型的路由；`chat2me-tts` 负责语音合成；`chat2me-relay` 负责把语音状态同步到显示屏等外设。

## 部署环境

GPU 镜像以 m03 的 Jetson AGX Orin 环境为准：宿主 Ubuntu 22.04、JetPack 6 / L4T R36.5、CUDA 12.6。TTS 镜像使用 Python 3.10、NVIDIA PyTorch 2.5 和 cuDNN 9；LLM 使用 Ollama 的 `cuda_jetpack6` 后端。旧版 Ubuntu 20.04 / JetPack 5 TTS 镜像不能用于该环境。

宿主机需要安装 Docker Compose 和 NVIDIA Container Toolkit。Jetson 软件源已配置时，安装并注册 GPU 运行时：

```bash
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sudo docker info --format '{{range $name, $runtime := .Runtimes}}{{$name}} {{end}}'
```

最后一条命令的输出应包含 `nvidia`。若 Compose 报 `unknown or invalid runtime name: nvidia`，检查上述宿主配置；若 TTS 报 `GLIBC_2.34 not found`，需要更新为匹配 JetPack 6 的 TTS 镜像。

## 当前能力

- 中文唤醒词监听，默认 `小江同学`、`小江`。
- 多轮语音会话，支持唤醒回应、空闲退出、口令退出和最大轮次限制。
- Sherpa ONNX SenseVoice ASR，支持同音词替换和中文专有词修正。
- 固定问答、关键词安全过滤和本地意图分类。
- 方向类问题本地处理，可回答“我在你哪边”这类请求。
- LLM 支持本地 Ollama，也支持 OpenAI-compatible 在线接口；在线不可用时回落本地模型。
- TTS 支持在线 EdgeTTS 优先、本地 MeloTTS 回落。
- ReSpeaker DOA/VAD/AGC/AEC/降噪参数控制。
- 通过 Relay 将 `idle/listening/thinking/speaking/error` 等状态同步到 ESP32-S3 屏幕。

## 架构

```text
语音链路

ReSpeaker
  -> chat2me-speech
  -> chat2me-asr
  -> chat2me-core
  -> chat2me-llm
  -> chat2me-tts
  -> chat2me-speech
  -> 扬声器

状态链路

chat2me-speech /state
  -> chat2me-relay
  -> USB Serial/JTAG
  -> ESP32-S3 显示屏

文本链路

client
  -> chat2me-core /chat
  -> chat2me-llm
```

Compose 服务：

| 服务 | 端口 | 作用 |
| --- | --- | --- |
| `chat2me-llm` | `8082` | Ollama 网关、在线 LLM 路由、本地意图模型接口 |
| `chat2me-core` | `8080` | 对话编排、安全过滤、固定问答、意图路由 |
| `chat2me-asr` | `8092` | SenseVoice ASR |
| `chat2me-tts` | `8093` | 在线/本地 TTS |
| `chat2me-speech` | `8090` | 唤醒、录音、播放、会话状态 |
| `chat2me-relay` | `8091` | 外设状态转发 |

## 运行流程

### 语音会话

1. `chat2me-speech` 打开 ReSpeaker 音频输入和 USB tuning 接口，应用 AGC、降噪、AEC、VAD、DOA 等参数。
2. 唤醒监听只取 ReSpeaker 6 通道音频里的 channel 0，即官方定义的 processed audio for ASR。
3. 命中唤醒词后播放 `WAKE_RESPONSE`，随后进入多轮会话。
4. 每轮开始时进行短时底噪校准，结合 RMS gate、硬件 VAD 和 `SPEECHDETECTED` 判断有效语音。
5. 录音片段发送到 `chat2me-asr`，ASR 返回文本后可执行同音词替换。
6. `chat2me-speech` 先处理本地退出词；普通文本送到 `chat2me-core /chat`。
7. Core 返回答案后，Speech 调用 `chat2me-tts` 合成 WAV，并暂停输入流播放，避免扬声器声音被重新识别。
8. 回答播放结束后等待 `POST_RESPONSE_DRAIN_SECONDS`，再进入下一轮收音。

当前语音开头的底噪校准窗口为 `ASR_NOISE_CALIBRATION_SECONDS=0.2`。这个值不宜过长，否则用户刚开口时的语音可能被计入“环境噪声”，导致开头几个字被门限吃掉。

### Core 编排

`chat2me-core /chat` 的处理顺序如下：

1. 读取 `runtime.env`、`profile.yaml`、`safety.yaml`。
2. 输入命中 `blocked_keywords` 时直接返回阻断回复。
3. 对用户文本做空白、标点、唤醒词和“您/你”归一化，快速匹配 `fixed_qa[*].patterns`（默认 profile 全部使用整句匹配，避免机构名等短词截走具体问题）。
4. 快速命中时由 `execute_fixed_item` 返回应答；若包含 `action`，Core 在发送响应后通过后台任务向 Unix socket 派发动作。
5. 本地模式默认启用 `DIALOGUE_SINGLE_PASS=1`。未命中快速规则时，Core 请求 `/dialogue`，一次推理得到路线、语气和答案。关闭开关、在线模式或结构化响应无效时，走原有 `/intent` 和 `/chat`。
6. 意图分类返回 `fixed_qa` 时，只允许选择不带动作的普通固定问答；动作条目不进入分类目录，也不会通过分类结果触发。
7. Core 处理阻断、方向和告别。在线结构化对话保留本次唤醒内最近八轮有效问答，本地模型使用上一轮。
8. 普通聊天同时携带机器人身份、固定资料和回复风格；LLM 输出仍会经过一次安全关键词过滤。

意图目录来自 `profile.yaml` 的 `intent_router` 和不带动作的 `fixed_qa[*].intent`。分类默认与聊天共用 4B 模型，使用 JSON schema 约束输出，并预留独立的上下文和输出预算。目录包含固定答案，只有能完整回答当前问题时才允许命中。动作只由配置中的明确整句匹配触发，避免“不要点头”、假设句或模型误判变成实际动作。“你能帮我点个头吗”等允许的口语变体需要列入动作条目的 `patterns`。

### 机器人动作与表情扩展

固定问答可在 `config/profile.yaml` 的 `fixed_qa` 中指定动作和表情。普通聊天根据回答语气选择表情。

```yaml
fixed_qa:
  - id: look_at
    intent: "用户要求机器人看向自己、面向自己或转过来。"
    match: exact               # 整句匹配（支持尾部语气词剔除），避免"你会看我吗"误触发
    action: look_at
    needs_direction: true      # 附带声源方向，motion 用它决定头部 yaw
    patterns: ["看我", "看看我", "面向我", "转过来"]
    answer: "好的，有什么可以帮你"

  - id: nod
    intent: "用户要求机器人点头、点个头、做点头动作。"
    match: exact
    action: nod
    patterns: ["点头", "点个头", "点点头"]
    answer: "好的"
```

Core 通过 **Unix socket** 调用 motion，请求体固定为：

```json
{"id": "act-0123456789abcdef", "name": "nod", "params": {}, "preempt": true, "timeout_ms": 10000}
```

`needs_direction` 为真时 `params` 追加 `direction_deg`（0=正前、顺时针递增）和 `fallback`（`speaker` 或方向不可用时的 `front`）。Core 先返回语音应答，再由后台任务查询方向并派发动作；动作失败或超时只记日志，不会延迟播报。motion 必须返回 `202`，且 JSON 中 `ok=true`、`status=accepted`、`id` 与 `action` 均与请求一致。此结果仅确认接收轨迹，不表示电机到位。异步派发时 `/chat` 响应的 `action_ok` 为 `null`；关闭动作调用时为 `false`，后台接收结果记录在日志中。

询问“你会点头吗”会回答“会的”并触发点头演示；此句作为精确匹配条目配置，避免依赖意图模型的兜底判断。

相关配置：

```env
MOTION_ENABLED=1
MOTION_SOCKET=/opt/chat2me/motion/motion.sock
MOTION_CONNECT_TIMEOUT_SECONDS=0.3
MOTION_READ_TIMEOUT_SECONDS=1.0
MOTION_ACTION_TIMEOUT_MS=10000
```

`MOTION_ENABLED=0` 时动作调用旁路，条目仅输出文字播报。

Compose 按 motion 安装位置固定挂载 `/opt/chat2me/motion`，首次启动无需预先创建项目 `.env`。容器入口会把缺失的配置文件从镜像复制到 `/opt/chat2me/data/config`，包括含 `MOTION_SOCKET` 的 `runtime.env`，然后 Core 再读取该 env。

socket 文件路径仍由 `runtime.env` 中的 `MOTION_SOCKET` 指定，代码没有路径兜底；该项缺失或为空时 Core 启动报错。修改 socket 文件名时也需同步 motion 服务配置中的 `server.socket_path`，并将文件保留在已挂载目录内。已有配置文件会保留，不会被镜像默认值覆盖。

动作条目还可配置 `params` 对象，原样传给 motion。`move_joints` 接受 `left_arm`（7 维）、`right_arm`（7 维）、`head`（3 维）和 `duration_ms`；标定好的自定义动作可直接使用动作名称。motion 统一维护完整 17 关节目标，经 `/throw/arm_joint_command` 交给 `_head.py`，不直接写底层电机话题。部署需使用新版 motion 配置，并让 `_head.py` 处于 disturb 策略的 X-MANUAL 模式。

`expression` 从 Core 经 Speech 和 Relay 送到屏幕。方向更新保留表情。动作只由本轮整句规则触发，模型无法指定动作。

### 机器人视觉与多模态问答（VQA）

与 `motion` 相同，视觉感知由独立的宿主机 ROS 2 桥接服务 `chat2me-vision`（配套 Intel 官方 `ros-humble-realsense2-camera` 驱动）提供，通过 Unix Socket 暴露 `/health` 和 `/snapshot`：

```env
VISION_ENABLED=1
VISION_SOCKET=/opt/chat2me/vision/vision.sock
VISION_CONNECT_TIMEOUT_SECONDS=0.5
VISION_READ_TIMEOUT_SECONDS=2.0
VISION_SNAPSHOT_MAX_WIDTH=640
VISION_SNAPSHOT_QUALITY=80
LLM_VLM_MODEL=
OLLAMA_VLM_MODEL=qwen2.5vl:7b
```

Compose 为 `chat2me-core` 固定挂载 `/opt/chat2me/vision`。开启 `VISION_ENABLED=1` 后，遇到“看看我手里拿的是什么”“你前面有什么”“帮我看看这上面写着什么”等视觉问题时，Core 经 `vision.sock` 抓取最新对齐画面和中心测距，连同对话上下文送到 `chat2me-llm`；在线优先使用 `LLM_VLM_MODEL`（留空则复用 `LLM_MODEL`），失败时自动回落至本地 Ollama 的 `OLLAMA_VLM_MODEL`。关闭 `VISION_ENABLED=0` 或未启动相机时，不影响原有纯语音链路。

### LLM 路由

`chat2me-llm` 支持两种模式：

- `LLM_ENGINE=ollama` 或 `local`：直接调用本地 Ollama。
- `LLM_ENGINE=online`：优先请求在线 OpenAI-compatible 接口，失败时回落到 `OLLAMA_MODEL`。

本地单次推理使用 `OLLAMA_MODEL`，启用在线结构化对话时使用 `LLM_MODEL`。兼容模式下的独立意图分类仍用本地 `INTENT_MODEL`。

### ASR 和 TTS

`chat2me-asr` 接收 8–96 kHz、最长 120 秒的 16-bit PCM WAV，在 Sherpa 内重采样。返回文本、语言、情绪和声音事件。启动时可根据 `homophones.yaml` 生成同音替换 FST。

`chat2me-tts` 默认在后台验证 EdgeTTS 实际合成。依赖固定为 EdgeTTS 7.4.2。启动时实际合成并缓存唤醒回应，在线请求超过 8 秒或连接失败时使用本机 CUDA MeloTTS。失败后冷却 15 秒，再自动验证在线合成并恢复。每个引擎的 PCM 缓存受总字节和条数双重限制。缓冲播放在收到完整、安全过滤后的答案后按句准备音频，最多提前一句。

### 状态和显示

Relay 使用 `GET /state?after=<seq>` 等待 Speech 的状态更新，最长 650 毫秒。变化立即写串口，默认每秒重发心跳。

ESP32-S3 显示固件通过 USB Serial/JTAG 接收单行 JSON：

```json
{"state":"speaking","expression":"happy","levels":"0369410","gaze":"left"}
```

[屏幕固件](firmware/display/README.md) 在摄像头下方的面屏上实时绘制流光环。倾听时向声源侧提亮，思考时收紧并加速，说话时波峰跟随响度，颜色和形状随语气变化。追问时中央短暂弹出金色感叹号。详见[实机测试](benchmarks/ring-display.md)。

## 快速启动

准备目录和初始配置：

```bash
mkdir -p data/config data/models data/ollama data/log
docker compose run --rm --no-deps chat2me-core true
```

按现场设备修改运行配置：

```bash
vim data/config/runtime.env
vim data/config/profile.yaml
vim data/config/safety.yaml
vim data/config/homophones.yaml
```

启动文字链路：

```bash
docker compose up -d chat2me-llm chat2me-core
```

启动完整语音链路：

```bash
docker compose up -d
```

预下载或校验语音模型：

```bash
docker compose run --rm --no-deps -e VOICE_ROLE=chat2me-asr chat2me-asr true
docker compose run --rm --no-deps -e VOICE_ROLE=chat2me-tts chat2me-tts true
```

查看日志：

```bash
tail -f data/log/chat2me-*.log
docker compose logs -f
```

停止：

```bash
docker compose down
```

## 配置文件

仓库内 `config/` 是默认模板。容器首次启动时会复制到 `data/config/`；之后运行时读取 `data/config/`。已有部署请直接改 `data/config/*`，只改 `config/*` 不会覆盖现有运行配置。

| 文件 | 作用 |
| --- | --- |
| `data/config/runtime.env` | 当前机器实际生效的环境配置 |
| `data/config/profile.yaml` | 机器人身份、固定事实、固定问答、意图目录、系统提示词 |
| `data/config/safety.yaml` | 输入/输出安全关键词和阻断回复 |
| `data/config/homophones.yaml` | ASR 同音词替换词库 |

当前默认值适配 ReSpeaker，屏幕 Relay 需用 `docker compose --profile screen up -d` 启用。

常用 LLM 配置：

```env
LLM_ENGINE=ollama
OLLAMA_MODEL=qwen3:4b-instruct
INTENT_CLASSIFIER_ENABLED=1
INTENT_MODEL=qwen3:4b-instruct
INTENT_NUM_CTX=4096
INTENT_MAX_TOKENS=128
OLLAMA_NUM_CTX=4096
LLM_MAX_TOKENS=384
CORE_REQUEST_TIMEOUT_SECONDS=210
```

### 在线语音对话

使用支持 Responses 和结构化输出的模型时，在运行配置中启用以下选项。将 `LLM_MODEL` 换成实际可用的模型标识。

```env
LLM_ENGINE=online
LLM_ONLINE_PROVIDER=openai
LLM_MODEL=your-model
LLM_REASONING_EFFORT=medium
LLM_RESPONSES_DIALOGUE=1
DIALOGUE_SINGLE_PASS=1
INTENT_CLASSIFIER_ENABLED=1
LLM_ONLINE_TIMEOUT_SECONDS=15
LLM_MAX_TOKENS_FIELD=
LLM_BASE_URL=
LLM_API_KEY=
```

在主机的 `/opt/chat2me/data/config/runtime.env` 填写 `LLM_BASE_URL` 和 `LLM_API_KEY`。Responses 模式填写以 `/responses` 结尾的完整 HTTPS 地址，密钥直接填令牌值。修改后重启 `chat2me-llm`。各服务共享该配置目录，请限制文件的读取权限，并让仓库模板中的这两项保持空白。使用 Chat Completions 接口时将 `LLM_RESPONSES_DIALOGUE` 设为 0 并填写相应的接口地址。

一次在线请求返回路由、语气和回答。服务等到回答完整并经过输出检查后才开始合成，失败时尝试本地 Ollama。同次唤醒最多携带最近八轮问答，当前问题和这些上下文会发送给在线模型。请求设置 `store=false`，上游的数据保留行为取决于实际服务。结束会话后不再传递前一会话的上下文。动作仍由当前语句的本地规则决定。

语音识别配置：

```env
VOICE_ASR_ENGINE=sensevoice
VOICE_ASR_MODEL=sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17
SENSEVOICE_LANGUAGE=auto
SENSEVOICE_USE_ITN=1
ASR_HOMOPHONE_REPLACER_ENABLED=1
ASR_NOISE_GATE_ENABLED=1
ASR_NOISE_CALIBRATION_SECONDS=0.2
ASR_PREROLL_SECONDS=0.5
```

默认一到两句口语回答，尽量控制在 50 字以内。语音上限 180 字，播放超时 90 秒。

ReSpeaker 播放设备为 `plughw:ArrayUAC10,0`，麦克风相对机器人向左偏90度：`RESPEAKER_DOA_FRONT_OFFSET_DEGREES=90`。MeloTTS 与 Edge TTS 按相同的感知响度目标处理每段语音，保留原始采样率和时长。详见[实测对比](benchmarks/tts-leveling.md)。

已有部署可在主机运行配置中用 `TTS_TARGET_LUFS=-15.0` 替换旧的 `TTS_TARGET_RMS_DBFS`，并设置 `TTS_PEAK_LIMIT_DBFS=-1.5`、`TTS_NORMALIZE_MAX_GAIN=24.0`。重启 TTS 服务后生效。负值越接近零，目标响度越高。峰值参数限制 PCM 采样点。设为 `TTS_NORMALIZE_ENABLED=0` 可以关闭响度处理。

开机后麦克风尚未就绪或 USB 重新连接时，Speech 会在关闭旧录音流后刷新 PortAudio 的设备列表，并重新打开配置的输入设备。录音恢复后 `/state` 会清除 `audio input unavailable` 错误，回到 `idle`。

语音合成配置：

```env
VOICE_TTS_ENGINE=online
VOICE_TTS_MODEL=edge-tts
EDGE_TTS_VOICE=zh-CN-XiaoxiaoNeural
EDGE_TTS_RATE=+0%
EDGE_TTS_VOLUME=+0%
EDGE_TTS_PITCH=+0Hz
MELOTTS_DISABLE_BERT=1
```

常用中文 EdgeTTS 音色：

| 配置值 | 说明 |
| --- | --- |
| `zh-CN-XiaoxiaoNeural` | 普通话女声 |
| `zh-CN-XiaoyiNeural` | 普通话女声 |
| `zh-CN-YunjianNeural` | 普通话男声 |
| `zh-CN-YunxiNeural` | 普通话男声 |
| `zh-CN-YunxiaNeural` | 普通话男声 |
| `zh-CN-YunyangNeural` | 普通话男声 |
| `zh-CN-liaoning-XiaobeiNeural` | 辽宁方言女声 |
| `zh-CN-shaanxi-XiaoniNeural` | 陕西方言女声 |
| `zh-HK-HiuGaaiNeural` | 香港粤语女声 |
| `zh-HK-HiuMaanNeural` | 香港粤语女声 |
| `zh-HK-WanLungNeural` | 香港粤语男声 |
| `zh-TW-HsiaoChenNeural` | 台湾国语女声 |
| `zh-TW-HsiaoYuNeural` | 台湾国语女声 |
| `zh-TW-YunJheNeural` | 台湾国语男声 |

## API

### chat2me-core

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | Core 与 LLM 健康状态 |
| `GET` | `/direction` | 当前声源方向 |
| `GET` | `/llm/reachability` | 在线 LLM 可达性 |
| `POST` | `/chat` | 文本对话入口 |

### chat2me-llm

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | 本地/在线模型状态 |
| `GET` | `/llm/reachability` | 在线模型探活结果 |
| `POST` | `/chat` | LLM 问答 |
| `POST` | `/intent` | 本地意图分类 |
| `POST` | `/dialogue` | 本地结构化路由、语气与回答 |

### chat2me-asr

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | ASR 健康状态 |
| `GET` | `/asr/reachability` | ASR 可用性 |
| `POST` | `/asr/transcribe` | WAV 转文本 |

### chat2me-tts

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | TTS 健康状态 |
| `GET` | `/tts/reachability` | 在线 TTS 可达性 |
| `POST` | `/tts/speak` | 文本转 WAV |

### chat2me-speech

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | Speech 健康状态 |
| `GET` | `/state` | 当前语音状态和方向 |
| `POST` | `/wake` | 手动触发会话 |
| `POST` | `/diagnostics/turn` | 单轮诊断，可提交文本或 base64 WAV |

### chat2me-relay

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | Relay 与显示端状态 |

文本调用示例：

```bash
docker compose exec chat2me-core python - <<'PY'
import json, urllib.request

req = urllib.request.Request(
    "http://127.0.0.1:8080/chat",
    data=json.dumps({"message": "你是谁"}).encode(),
    headers={"Content-Type": "application/json"},
)
print(urllib.request.urlopen(req).read().decode())
PY
```

## 数据目录

| 路径 | 说明 |
| --- | --- |
| `data/config/` | 运行配置，当前机器实际读取这里 |
| `data/models/` | KWS、ASR、TTS 模型缓存，以及生成的唤醒词和同音替换文件 |
| `data/ollama/` | Ollama 模型、缓存和密钥 |
| `data/log/` | 服务日志，按 `chat2me-*.log` 写入 |

迁移机器时保留 `data/`，可以复用配置和已下载模型。`data/` 是运行时目录，不参与镜像构建。

## 仓库结构

```text
config/                 默认配置模板
firmware/display/       ESP32-S3 显示屏固件
runtime/entrypoints/    镜像入口脚本
runtime/shared/         各服务共享运行时代码
runtime/tools/          构建和运行辅助工具
services/asr/           ASR 服务
services/core/          Core 编排服务
services/llm/           LLM 网关服务
services/relay/         外设状态转发服务
services/speech/        唤醒、录音、播放和状态服务
services/tts/           TTS 服务
.github/workflows/      ARM64 镜像构建与发布
```

关键文件：

| 文件 | 说明 |
| --- | --- |
| `docker-compose.yml` | 六个运行服务、设备挂载、数据卷和健康检查 |
| `runtime/shared/common.py` | 环境变量、日志、显示串口客户端 |
| `runtime/shared/voice.py` | 语音模型、远程 ASR/TTS 适配、音频门控、播放、Core 调用 |
| `services/core/app/main.py` | 安全过滤、动作匹配、固定问答、意图路由、方向查询、LLM 转发 |
| `services/llm/app/main.py` | Ollama、在线 LLM、意图模型和回落逻辑 |
| `services/speech/app/main.py` | 唤醒监听、会话循环、状态接口、诊断接口 |
| `services/speech/app/respeaker.py` | ReSpeaker tuning、DOA/VAD 读取和方向话术 |
| `services/relay/app/main.py` | 轮询 Speech 状态并写入串口外设 |

## 显示屏固件

固件位于 `firmware/display`，面向 Waveshare ESP32-S3 LCD 状态屏。

构建和烧录：

```bash
. /opt/esp-idf-v5.5.4/export.sh
cd firmware/display
idf.py build
idf.py -p /dev/ttyACM0 flash
```

容器侧默认自动查找 ESP32 USB Serial/JTAG：

```env
DISPLAY_SERIAL_PORT=auto
DISPLAY_SERIAL_CANDIDATES=/host-dev/serial/by-id/usb-Espressif_USB_JTAG_serial_debug_unit_*-if00
DISPLAY_SERIAL_BAUD=115200
```

## 运行注意

- `docker-compose.yml` 默认使用 ARM64 镜像，LLM/TTS 服务启用 NVIDIA runtime。
- `chat2me-speech` 需要访问 `/dev/snd`、`/dev/bus/usb` 和宿主机 ALSA 配置。默认 Compose 使用 ALSA，可通过 `AUDIO_OUTPUT_DEVICE` 指定声卡。使用宿主机 PulseAudio 时需自行配置连接和认证。
- `chat2me-relay` 挂载 `/dev` 到 `/host-dev`，用于查找 ESP32 或其他串口外设；不启动 Relay 不影响语音主链路。
- 在线 LLM 的后台探活用于诊断，实际请求失败时回落到本地模型。在线 TTS 继续使用探活与冷却状态。
- `config/*` 只影响新初始化部署；已经运行过的机器请改 `data/config/*`。

## 参考

- Seeed Studio ReSpeaker USB 4-Mic Array XVF3000 v3.0：<https://wiki.seeedstudio.com/cn/respeaker_mic_array_v3.0/>
- ReSpeaker `usb_4_mic_array`：<https://github.com/respeaker/usb_4_mic_array>
- ReSpeaker MicArrayV3 firmware：<https://github.com/respeaker/usb_4_mic_array/tree/master/MicArrayV3_firmware>
- ReSpeaker `tuning.py`：<https://github.com/respeaker/usb_4_mic_array/blob/master/tuning.py>
- ReSpeaker `pixel_ring`：<https://github.com/respeaker/pixel_ring>


### 动作链路离线回归

测试不会访问机器人。先在相邻的 `chat2me-motion` 仓库构建不含 ROS 的协议测试服务，再运行 Python 测试：

```bash
cmake -S ../chat2me-motion -B /tmp/chat2me-motion-offline -DCHAT2ME_MOTION_WITH_ROS=OFF
cmake --build /tmp/chat2me-motion-offline -j2
python3 -m pip install -r tests/requirements.txt
MOTION_OFFLINE_SERVER=/tmp/chat2me-motion-offline/motion_offline_server python3 -m pytest -q tests
```

测试覆盖整句动作触发、否定与假设句、意图模型隔离、后台调度、UDS 请求和接收回执、声源方向参数、表情状态保留。未设置 `MOTION_OFFLINE_SERVER` 时仅跳过跨仓库 UDS 用例，其余用例使用 HTTP 模拟响应。

## 版本与发布

推送到 `main` 后，GitHub Actions 自动编号、创建标签并发布，版本格式为 `年.月.发布序号`。
年月取 commit 提交时间的 UTC 年月；没有同月标签时从 `.1` 开始，后续取同月最大序号加一。
一次推送多个提交只为最后一个提交分配一次编号，首次发布前的历史提交不计数。
同一 commit 重跑沿用原编号，构建失败预留的编号不回收，因此未完成的发布可能留下空号。

发布任务排队执行。后续 commit 已有版本标签时，尚未编号的旧任务会跳过；已编号的旧版本可以重跑，
但不会覆盖更新的 `latest`。中断的草稿发布可继续完成，已公开的附件和已有版本镜像不覆盖。
Release 名称采用“项目名 版本号”，正文包含提交说明、使用入口和相邻版本变更；附件提供 `SHA256SUMS`。
构建时写入程序或包版本，不自动回写源码提交。开发副本使用开发版本标识。
