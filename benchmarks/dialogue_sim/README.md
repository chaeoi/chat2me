# Chat2Me 真实语音与大规模对话模拟测试工具

用于替代人工逐句测试，支持**两层联动**：

1. **真实音频 + 声学环境模拟器 (`audio_sim.py`)**
   - 调用 `chat2me-tts` 合成真实语音 WAV（自动缓存至 `/tmp/chat2me_sim_tts_cache/`）；
   - 使用 `numpy` 相位声码器与频谱滤波模拟 **5 类音色**（`standard`、`adult_male`、`adult_female`、`elderly`、`child`）、**4 档音量**（`whisper` `-14 dB`、`quiet` `-9 dB`、`normal` `0 dB`、`loud` `+8 dB` 软削波）和 **5 种声学环境**（`clean`、`office` 12 dB SNR、`cafe` 6 dB SNR、`street` 3 dB SNR、`reverb` 混响+空调底噪）；
   - 支持三种执行模式：
     - `--mode diagnostics`：发送 WAV 至 `chat2me-speech /diagnostics/turn`，走真实 **SenseVoice ASR → 实机 Core → 实机 LLM/VLM → 实机 TTS** 全链路，无轮数限制；
     - `--mode asr-core`：发送 WAV 至 `chat2me-asr` 后直连 `chat2me-core /chat`；
     - `--mode speaker`：直接通过 ALSA 扬声器真实播音（可选 `--wake` 触发 `/wake` 实机收音；注意使用机器人自带 ReSpeaker 扬声器对着自身麦克风播放时，ReSpeaker 硬件 AEC/VAD 默认会抑制自声，若需真实声学回环建议使用独立外接扬声器或外置声卡）。
   - 如需在真实语音会话中取消轮数上限一直连续提问，可在 `runtime.env` 中将 `MAX_SESSION_TURNS=0`（`<= 0` 表示不限轮数）。

2. **5 轮 × 10,000 轮大规模回归 + 真实语音抽测 (`stress_runner.py`)**
   - 第 1 轮：日常问答、问候、固定资料、动作指令、视觉/测距、退出与误退、敏感词与误伤、输出净化、LLM JSON 解析；
   - 第 2 轮：带称呼（小银/小江同学）、口语变体、继续/复述/方位快路径、多轮指代消解、情绪表达式；
   - 第 3 轮：ASR 同音误差、口语语气前缀、中英夹杂与英文问答；
   - 第 4 轮：多子句混合意图、安全攻防边界、抽象/实体视觉边界、模型幻觉动作声明拦截；
   - 第 5 轮：全场景混合 + 全新未见改写句综合压测。

## 运行示例

```bash
# 单句真实音频全链路（老年女声 + 咖啡厅 6 dB 噪声 + 较小音量）
PYTHONPATH=build/deps python3 benchmarks/dialogue_sim/audio_sim.py \
  --mode diagnostics --text "你看看我手里拿的是什么？" \
  --voice elderly --volume quiet --env cafe

# 通过实机扬声器真实播放（需要能访问 docker / ALSA 设备）
sudo PYTHONPATH=build/deps python3 benchmarks/dialogue_sim/audio_sim.py \
  --mode speaker --text "江淮实验室在哪里？" \
  --voice adult_male --volume normal --env office

# 运行某一轮 10,000 轮本地压测 + 实机真实语音全链路抽测
PYTHONPATH=build/deps python3 benchmarks/dialogue_sim/stress_runner.py \
  --round 5 --local --real-audio --out /tmp/chat2me_5rounds/round5.json
```
