# Xiaozhi LVA Bridge

把小智音箱（RK3308）接入 Home Assistant 语音助手。

音箱侧只负责采集和放音（见仓库根目录的 `xiaozhi-mic.sh`），本加载项在 HAOS 里运行
[Linux Voice Assistant](https://github.com/OHF-Voice/linux-voice-assistant)：

- 从音箱 `:9000` 拉 8 声道 16 kHz PCM，取声道 0，经内部 PulseAudio pipe 交给 LVA
- LVA 在本机做唤醒词检测（microWakeWord / openWakeWord）、VAD、停止词
- TTS / 媒体声音通过 PulseAudio pipe 送回音箱 `:9001`
- 通过 ESPHome 协议自动被 HA 发现（默认端口 6053）

## 前置条件

1. 音箱已运行麦克风服务，且播放参数为 48 kHz / 2 声道：

   ```sh
   echo 'SND_RATE=48000
   SND_CHANNELS=2' > /userdata/xiaozhi-mic/config.env
   /userdata/xiaozhi-mic/xiaozhi-mic.sh restart
   ```

2. 同一网段内没有其他服务占用 6053 / 6055。

## 配置

| 选项 | 默认 | 说明 |
|---|---|---|
| `speaker_host` | `192.168.101.254` | 音箱 IP |
| `mic_port` | `9000` | 音箱麦克风端口 |
| `snd_port` | `9001` | 音箱回放端口 |
| `led_port` | `9010` | 音箱灯光控制端口（设为 `0` 可关闭） |
| `name` | `xiaozhi-lva` | HA 中的设备名 |
| `wake_model` | `okay_nabu` | 唤醒词（microWakeWord 内置模型） |
| `port` | `6053` | ESPHome API 端口 |
| `debug` | `false` | 详细日志 |

## 安装后

启动后 10 秒左右，Home Assistant 的「设置 → 设备与服务」会出现一个 ESPHome 设备
`xiaozhi-lva`（若没出现，手动添加：主机填 HA 的局域网 IP，端口 6053）。

设备页面里把 **Assistant** 选成你的语音管道（例如「中文」），然后对音箱说唤醒词即可。

## 已知限制

- 只支持一台音箱（多台需要复制本加载项并改端口/名称）
- 没有回声消除：音箱放音时麦克风会听到自己的声音，播放期间上行由 LVA 自行处理
- 唤醒词灵敏度、麦克风增益可在 HA 设备页面实时调整
