# Xiaozhi Wyoming Satellite Add-on

把当前已验证的 Wyoming Satellite 部署到 Home Assistant Add-on，由 Supervisor 负责启动、自动重启和开机运行。

## 架构

```text
小智音箱 :9000 (8ch/16k) -> Add-on Wyoming Satellite -> HA openWakeWord :10400
小智音箱 :9001 (22050/mono) <- Add-on Wyoming Satellite <- HA Assist pipeline
```

## 安装

1. 在 Home Assistant 的 Add-on 商店添加仓库：
   `https://github.com/JochenZhou/xiaozhi-speaker-ha-mic`
2. 安装 **Xiaozhi Wyoming Satellite**。
3. 第一次启动前确认音箱已经切到 Wyoming 模式：
   - `SND_RATE=22050`
   - `SND_CHANNELS=1`
   - `SND_DEVICE=default`
4. 在 Add-on 配置中核对音箱地址、HA 地址和唤醒词。
5. 启动后，在 HA 的「设置 → 设备与服务」中确认出现 `xiaozhi-speaker`，再把它接到 Assist 管线。

## 默认值

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `speaker_host` | `192.168.101.254` | 小智音箱地址 |
| `mic_port` / `snd_port` | `9000` / `9001` | 音箱 TCP 音频端口 |
| `ha_host` / `wake_port` | `192.168.101.75` / `10400` | HA openWakeWord Wyoming 服务 |
| `satellite_port` | `10700` | Add-on Wyoming 协议端口 |
| `wake_word` | `okay_nabu` | 唤醒模型名称 |
| `mic_channel_index` | `0` | 8 声道输入中选取的麦克风通道 |
| `awake_wav` | `/opt/wyoming/sounds/awake.wav` | 唤醒提示音 |

## 注意

- Add-on 与 CT100 上的旧 `wyoming-satellite` 不能同时运行，否则会争用音箱的 `9000/9001` 和 Wyoming 端口。
- Add-on 启用前，应先停止 CT100 旧容器；回滚时反向操作即可。
- 音箱端口没有认证，只适合可信局域网。
