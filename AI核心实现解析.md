# 视频下载转写工具 —— AI 核心实现解析

> 面向 AI 初学者，用最直白的语言解释项目中用到的 AI 技术。

---

## 技术亮点

> 一个**完全本地化、离线、隐私安全**的网络视频下载 + 语音转写工具：单文件 Python（约 3000 行）实现 Web 服务 + 视频下载 + AI 语音转写全链路，全程 CPU、数据不出本机。

**核心技术栈**：Python · sherpa-onnx（ONNX 推理）· SenseVoice / Qwen3-ASR（Transformers · Apple MPS）/ Silero VAD / pyannote · yt-dlp · ffmpeg · 原生 HTTP 服务 + 前端

要点（含量化数据）：

- **离线语音转写流水线**：用 sherpa-onnx 运行 ONNX 模型，串起 **VAD（Silero）→ ASR（默认 Qwen3-ASR，可切 SenseVoice int8）→ 可选说话人分离（pyannote 分割 + 3D‑Speaker 声纹）**，全离线；SenseVoice 走 CPU 约 40× 实时，Qwen3-ASR 走 Apple MPS、更准。

- **转写性能与准确率优化（工程亮点）**：通过编写**对比单元测试**定位到"VAD 分段被过度合并成数百秒巨块"导致 SenseVoice 又慢又错；提出**分段限长（≤28s）+ 能量最低点切分 + 语音起点 padding** 三项优化。实测同一 15 分钟视频：转写耗时 **38s → 10s（约 3.7× 加速）**、识别错误**减少约 4 倍**，并解决开头/边界丢字问题。

- **可选 LLM 语音识别 + 背景提示偏置（准确率亮点）**：接入 **Qwen3-ASR-0.6B**（LLM-based，Apple MPS 推理）作为默认高准引擎，对生僻同音词明显更强；并支持把"主题 / 专业词汇"注入模型 **system prompt 做上下文偏置**，实测把误识的"磁性赛道"修正回原词"雌劲赛道"。某段跑偏（幻觉）或崩溃时用轻量的 **`asr_text_is_garbage` 检测 + 自动回退 SenseVoice** 兜底；Qwen 无内置 ITN，另用**保守的位值规则后处理**把口语数字转阿拉伯（三十八→38、百分之八十→80%），30 个成语/约数零误伤。

- **说话人分离**：基于 sherpa-onnx 离线 diarization，设计"**先分离得到说话人时间轴，再把语音段按说话人轮次细分后逐段识别**"，保证每个识别片段单一说话人、避免文字串台；自动/手动指定人数、阈值调优、模型缺失时优雅降级。

- **B 站批量抓取与反爬**：逆向实现 **wbi 签名算法**（nav 取密钥 → mixin_key 重排 → md5 计算 w_rid）+ **WebGL 指纹参数**（dm_*）+ 复用浏览器登录 Cookie（SESSDATA），绕过 **412 / -352 风控**；支持按 **UP 主主页链接或名称**批量，分页"加载更多"可拉取上千条投稿，含大列表防误触保护。

- **多格式产物**：一次转写输出 **带时间戳 TXT / SRT 字幕 / 纯文本 / Markdown / Word / PDF**；Word 字体字号可配置并正确处理中文（eastAsia rFonts）；产物与源视频同目录同名。

- **工程化**：多任务**线程池并发** + 队列调度、任务取消、**实时进度轮询 + 断线自动重连**、批量结果合并成总文档、多引擎（Qwen3-ASR / SenseVoice / faster‑whisper / mlx‑whisper）自动降级。

---

## 一、整体架构（一句话版）

```
浏览器 ──HTTP请求──▶ Python HTTP 服务器 (app.py:8765端口)
                           │
                ┌──────────┴──────────┐
                ▼                     ▼
          视频下载模块            语音转写模块
          (yt-dlp/ffmpeg)   (VAD + Qwen3-ASR/SenseVoice + 可选说话人分离)
                │                     │
                ▼                     ▼
          downloads/          与视频同目录的文字文件
          (视频文件)          (.txt/.srt/.docx/.pdf …)
```

所有代码都在一个文件 `app.py`（约 3000 行）里：HTTP 服务器 + 下载逻辑 + AI 转写，一把梭。

> 说明：转写产物默认与视频文件保存在**同一目录**（下载的进 `downloads/`、本地上传的进 `uploads/`、批量进各自批次文件夹），文件名与视频同名。早期版本统一写在 `transcripts/`。


---

## 二、AI 模块一：语音活动检测（VAD）

### 它解决什么问题？

一段 10 分钟的视频，可能只有 3 分钟是人在说话，其余是背景音乐或静音。如果把全部音频都丢给语音识别模型，不仅浪费时间，还会产生大量乱码（模型试图"识别"噪音）。

**VAD（Voice Activity Detection）** 的作用就是：**找出音频中哪些时间段有人在说话**。

### 用了什么模型？

**Silero VAD** —— 一个只有 2.2MB 的超轻量模型（ONNX 格式），专门干一件事：判断当前这一小段音频是"语音"还是"非语音"。

### 核心代码解读

```python
# 文件: app.py 第 150-190 行

def _vad_segment_audio(audio_float32, sample_rate=16000):
    """输入: 整段音频的浮点数组
       输出: [(0.3, 9.7), (10.6, 28.1), ...] 每个元组是一段语音的起止秒数"""

    # 1. 创建 VAD 检测器
    config = sherpa_onnx.VadModelConfig(
        silero_vad=sherpa_onnx.SileroVadModelConfig(
            model="models/silero_vad.onnx",   # 模型文件路径
            min_silence_duration=0.5,          # 静音超过 0.5 秒才算"说完了"
            min_speech_duration=0.25,          # 语音至少 0.25 秒才算"在说话"
            max_speech_duration=30,            # 单段语音最长 30 秒（防止一直不断）
            threshold=0.4,                     # 置信度阈值，越低越灵敏
        ),
    )
    vad = sherpa_onnx.VoiceActivityDetector(config)

    # 2. 每 512 个采样点（约 32 毫秒）喂给模型判断一次
    window = 512
    while idx + window <= len(audio_float32):
        vad.accept_waveform(audio_float32[idx:idx + window])

        # 模型返回: 这 32ms 是语音吗？
        if vad.is_speech_detected() and speech_start is None:
            speech_start = t      # 语音开始了！记录起点
        elif not vad.is_speech_detected() and speech_start is not None:
            segments.append(...)  # 语音结束了！记录这一段
            speech_start = None

    # 3. 合并间隔太短的段落（< 0.5 秒的停顿不算断句）
    for s in segments:
        if merged and s[0] - merged[-1][1] < 0.5:
            merged[-1] = (merged[-1][0], s[1])  # 合并到上一段

    # 4. 分段限长 + 能量切点（见下方"分段优化"）
    return cap_and_split(merged)
```

### 关键概念

| 概念 | 解释 |
|------|------|
| **采样率 16kHz** | 每秒 16000 个数字来表示声音波形，语音识别的标准采样率 |
| **窗口 512 采样** | 每次取约 32ms 的音频片段给模型判断，像"滑动窗口"一样逐帧扫描 |
| **ONNX 格式** | 一种通用的模型文件格式，不依赖 PyTorch/TensorFlow，CPU 就能跑 |
| **阈值 0.4** | 模型输出 0~1 的概率，> 0.4 就认为是语音。调低会更灵敏（但可能误检噪音） |

### 分段优化（性能与准确率的关键）⭐

这是项目里最有"工程含量"的一处优化，**通过对比单元测试发现并修复**：

**问题**：VAD 的 `max_speech_duration=30` 会在 30 秒处强制切一刀，但紧接着的第 3 步"合并 <0.5s 间隔"又把这些 30 秒的段**重新拼回去**，导致连续讲话被合并成**长达数百秒的巨块**。而 SenseVoice 是为**短句（≤30s）**设计的，喂超长块会**又慢又错**（还触发 ONNX 缓冲区溢出）。

**实测对比**（同一段 15 分钟视频）：

| 分段方式 | 段数 / 最长 | 耗时 | 识别错误 |
|---|---|---|---|
| 合并成巨块（修复前） | 6 段 / **378s** | **37.9s** | 8 |
| 固定 30s 切 | 31 段 / 30s | 12.3s | 1 |
| **VAD + 限长 + 能量切点（采用）** | 38 段 / 28s | **10.3s** | 2 |

**三项优化**：

1. **分段限长**：任何段不超过 28 秒（落在 SenseVoice 的最佳区间）。
2. **能量最低点切分**：必须切长段时，不死磕 28 秒整，而是在 22–28 秒窗口里找**能量最低的点**（字词间的微停顿）下刀，避免切在词中间丢字（"最没有技术"被切丢"没有"）。
3. **语音起点 padding**：在"真实语音起点"（前面有停顿）左侧多取 0.5 秒音频，避免 VAD 起点滞后把首字截掉（"同样是千亿"被识别成"0亿"）；连续切开的子段之间**不**加 padding，避免边界文字重复。

> 收益：转写**快约 3.7 倍、错误减少约 4 倍**，并消除开头/边界丢字。这也解释了一个反直觉现象——**简单的固定切块，反而比"智能"地合并成长段更好**。


---

## 三、AI 模块二：语音识别（ASR）

### 它解决什么问题？

把人说的话变成文字。本项目支持多个引擎，**默认使用 Qwen3-ASR（更准），也可在前端切回阿里 SenseVoice（更快）**。下面先讲 SenseVoice（流水线基础），再讲 Qwen3-ASR 与"背景提示"。

### 用了什么模型？

**SenseVoice-Small**（阿里通义实验室），约 230MB（int8 量化版）。特点：
- 中文识别非常准
- **自带标点符号**（不需要额外的标点恢复模型）
- CPU 上就很快（17 倍实时 = 1 分钟音频约 3.5 秒处理完）
- 支持中/英/日/韩/粤语

### 核心代码解读

```python
# 文件: app.py 第 131-147 行 —— 加载模型

def get_sensevoice_recognizer(language="zh"):
    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model="models/sense-voice-small/model.int8.onnx",  # 量化模型
        tokens="models/sense-voice-small/tokens.txt",       # 词汇表
        language="zh",    # 指定语言
        use_itn=True,     # 启用逆文本正则化（把"一百二十三"→"123"）
        num_threads=4,    # 用几个 CPU 核心
    )
    return recognizer
```

```python
# 文件: app.py 第 1437-1475 行 —— 转写主循环

# VAD 切好的每一段语音，逐段送入识别
for seg_start, seg_end in speech_regions:
    # 取出这一段的音频数据
    chunk_audio = audio_float32[s_idx:e_idx]

    # 创建识别流，喂入音频
    stream = recognizer.create_stream()
    stream.accept_waveform(16000, chunk_audio)

    # 执行识别（加锁防止多线程冲突）
    with ASR_INFERENCE_LOCK:
        recognizer.decode_stream(stream)

    # 拿到文字结果
    text = stream.result.text.strip()
    # → "我闻着冰箱来到了街中央，看街边都是货郎，我寻一对吉祥。"
```

### 关键概念

| 概念 | 解释 |
|------|------|
| **离线识别 (Offline)** | 模型在本地运行，不联网，数据不出本机 |
| **int8 量化** | 把模型参数从 32 位浮点压缩到 8 位整数，体积和速度提升 4 倍，精度损失很小 |
| **tokens.txt** | 模型的"词汇表"，每行一个字/词/符号，模型输出的数字要通过它翻译成文字 |
| **ITN (逆文本正则化)** | 把口语化的数字/日期变成书面形式，如"二零二四年"→"2024年" |
| **线程锁 (Lock)** | 多个任务同时转写时，模型推理不能并行，用锁排队，防止内存冲突 |

### 双引擎：SenseVoice（快） vs Qwen3-ASR（准）

SenseVoice 是**非自回归**的 CTC 模型：一把出结果、快、不会重复，但遇到**生僻同音词**只能猜发音最接近的常用字（如把"雌劲/雄劲"听成"磁性"、"四两拨千斤"听成"饲养霍青金"）。

Qwen3-ASR-0.6B 是**LLM-based**（自回归解码）语音识别，语义理解更强，同样的音频能正确输出"雌劲/雄劲/四两拨千斤"。代价是慢（Apple MPS 上约 4× 实时，SenseVoice 约 40×）、且长音频偶尔会**跑偏/重复**（幻觉）。两者**共用同一套 VAD 切块**，只是逐段识别时二选一。

**背景提示（context 注入）** —— Qwen 的杀手锏：把视频主题和易错术语塞进 system prompt，模型就会朝这些词偏置。这是修生僻词的唯一有效办法（缩短切片、换 dtype 都没用，实测验证过）。

```python
# 文件: app.py —— qwen_transcribe_chunk()，context 非空时手动拼 system prompt
if ctx:
    messages = [
        {"role": "system", "content": [{"type": "text", "text": ctx}]},  # 背景/术语
        {"role": "user",   "content": [{"type": "audio", "audio": audio_chunk}]},
    ]
    inputs = proc.apply_chat_template(messages, tokenize=True,
                                      add_generation_prompt=True, return_dict=True)
else:  # 不填提示：走官方封装，仅锁定语言以抑制幻觉
    inputs = proc.apply_transcription_request(audio=audio_chunk, language=language)
# 实测：填入"术语：雌劲、雄劲" 后，"磁性赛道…磁性竞争" → "雌劲赛道…雌劲竞争"
```

**幻觉兜底** —— Qwen 某段跑偏时不能污染整篇。用一个零成本的规则检测器 `asr_text_is_garbage()`（命中：单字符重复≥4次、中文里冒出韩/日文假名、几乎全是拉丁字母、某词重复≥4次），命中或该段推理抛异常时，**这一段改用 SenseVoice 重识别**，并统计回退次数写进日志。默认引擎虽是 Qwen，但只要它没跑偏，SenseVoice 只在需要时被调用。

**数字规范化（ITN）** —— SenseVoice 有 `use_itn=True` 在模型内做 ITN，直接输出"38岁/80%"；但 Qwen3-ASR **没有** ITN 开关（processor 不带该参数），逐字转写会把数字写成汉字"三十八岁/百分之八十"。试过两条歧路都不行：① 用 system prompt 让 Qwen 自己输出数字 —— 长指令把 0.6B 模型搞崩、直接吐乱码；② 用 `cn2an` 无脑转 —— 过度转换（`四两拨千斤→42…`、`独一无二→独1无2`）。

最后用一个**保守的后处理** `chinese_number_itn()`，只在 Qwen 输出上跑，核心是**位值判断**：

```python
# 只转"含位值字(十/百/千/万/亿)的数字串"或"含零/≥4 位的纯数字串(年份)"，
# 跳过单字(十分/九折)与"七八/三四/四两"这类约数，避免误伤成语。
含位值 → cn2an 智能转   : 三十八→38  六十→60  两百→200  一百二十三→123
百分之X → X%           : 百分之八十→80%
纯数字含零/≥4位 → 逐字   : 二零二四→2024
其余（约数/单字）保持不变 : 四两拨千斤 ✓  长相七八分 ✓  三四十岁 ✓
```

实测 30 个成语/约数**零误伤**。这也说明"神经 ITN（SenseVoice）"和"规则 ITN（后处理）"的取舍：前者带上下文、不误伤但不可控，后者透明可调但要自己兜住边界情况。

---

## 四、AI 模块三：说话人分离（Speaker Diarization）

### 它解决什么问题？

VAD + SenseVoice 只能把声音转成文字，但**不知道"这句话是谁说的"**。一段双人对话转出来是一整片连续文字，分不清主持人和嘉宾。

**说话人分离（Speaker Diarization）** 回答的是 "who spoke when"：**判断每段语音是谁说的**，再给文字打上"说话人1 / 说话人2"标签。

### 用了什么模型？（两个模型配合）

| 模型 | 大小 | 作用 |
|------|------|------|
| pyannote-segmentation-3.0 | ~6MB | **分割**：判断每个时刻有没有人说话、是否多人重叠，切出一个个说话小片段 |
| 3D-Speaker campplus（中文） | ~27MB | **声纹嵌入**：把每个小片段的音色转成一串向量（声纹） |

工作流程：分割模型切片 → 嵌入模型给每片提取声纹向量 → **聚类**（声纹相近的归为同一个人）。两个模型都是 ONNX，由 sherpa-onnx 运行，**全离线、无需账号 token**。首次启用时自动从 GitHub 下载（约 33MB），之后本地缓存。

### 核心代码解读

```python
# app.py: get_diarization() —— 构建分离器（按说话人数缓存）
config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
    segmentation=...(pyannote=...(model="segmentation/model.onnx")),  # 分割模型
    embedding=...(model="embedding/campplus_zh.onnx"),                # 声纹模型
    clustering=sherpa_onnx.FastClusteringConfig(
        num_clusters=-1,   # -1 = 自动判定人数；填正数则锁定为指定人数
        threshold=0.7,     # 自动模式下声纹距离阈值（越大越不易把同一人误分成多人）
    ),
)
sd = sherpa_onnx.OfflineSpeakerDiarization(config)
```

```python
# app.py: diarize_samples() —— 对已加载的音频跑一次分离，得到说话人时间轴
result = sd.process(audio_float32)        # 一次性处理整段 16k 单声道音频
timeline = [(s.start, s.end, s.speaker) for s in result.sort_by_start_time()]
# → [(0.5, 2.1, 0), (2.3, 60.0, 1), ...]   speaker 是整型编号（0,1,2…）
```

**关键设计：让每个识别片段只含一个说话人。** 早期做法是"每个 VAD 段整体归一个说话人"，但一个 VAD 段（最长 30 秒）里若发生说话人切换，整段就会被算给一个人——前缀里就混进了两个人的话。现在改为**先得到说话人时间轴，再把每个 VAD 段按说话人轮次细分**：

```python
# app.py: split_region_by_speaker() —— 把一个 VAD 语音段按说话人切成若干单一说话人的子段
#   以固定步长采样"此刻是谁"，连续相同则合并；过短(<0.8s)的抖动并入相邻段
for seg_start, seg_end in speech_regions:
    asr_units.extend(split_region_by_speaker(seg_start, seg_end, timeline))
# 再对每个单一说话人的子段单独跑 SenseVoice → 文字与说话人一一对应
```

> 其它引擎（faster-whisper / openai-whisper）不在识别时切分，而是事后用 `assign_speakers()` 把每个文字段按"时间重叠最多的说话人"归属（无重叠取最近）。
>
> 最后 `segments_to_paragraphs()` 在段首加"说话人N："，并在说话人切换处自动分段。

### 设计要点

| 要点 | 说明 |
|------|------|
| **可选** | 仅当前端勾选"区分说话人"才运行；关闭时输出与旧版完全一致 |
| **按轮次切分** | SenseVoice 分支先分离、再按说话人把 VAD 段细分，保证每段单一说话人 |
| **引擎无关兜底** | 其它引擎走 ffmpeg 抽音频 + 事后 `assign_speakers()` 归属 |
| **优雅降级** | 模型缺失/下载失败 → 只记日志并跳过，转写照常完成，绝不报错 |
| **人数** | 留空自动判定；知道几人可手动指定（更稳） |
| **标签格式** | `说话人N：`（N = 内部编号 + 1），由单一 `speaker_label()` 产生 |

### 实测效果与局限

清晰的双人连麦/采访效果不错：

```
说话人2：……我先说一下基本盘，我是31岁……（嘉宾自述）
说话人3：啥叫唯一可以不要的是忠诚啊？（主持人反问，已被正确拆出来）
```

但要诚实说明**模型本身有能力边界**：快节奏、音色相近、还互相抢话的对话，自动模式可能把同一个人判成多个"说话人"（过度聚类），强制指定人数又可能塌缩成一个人。这是 pyannote/campplus 模型的天花板，不是参数能完全修好的。

**用好它的建议**：清晰双人场景效果最佳；知道几个人就在"说话人数"里填；嘈杂/抢话场景当辅助参考即可。


---

## 五、完整转写流程

```
用户点击"转写"
      │
      ▼
┌─────────────────────────────────────────────┐
│ 1. ffmpeg 提取音频                            │
│    视频 → 16kHz 单声道 WAV 文件                │
│    ffmpeg -i video.mp4 -ar 16000 -ac 1 out.wav │
└─────────────┬───────────────────────────────┘
              ▼
┌─────────────────────────────────────────────┐
│ 2. VAD 语音检测（如果 silero_vad.onnx 存在）    │
│    输入: 完整音频数组                           │
│    输出: [(0.3, 9.7), (10.6, 28.1), ...]      │
│    每个元组 = 一段有人说话的起止时间              │
│                                               │
│    如果 VAD 不可用 → 退化为每 30 秒切一段        │
└─────────────┬───────────────────────────────┘
              ▼
┌─────────────────────────────────────────────┐
│ 3. SenseVoice 逐段识别（勾选分离时按说话人切分）│
│    未分离：每个 VAD 段 → 一段带标点的文字        │
│    已分离：先得时间轴，VAD 段再按说话人轮次细分， │
│            每个单一说话人子段单独识别            │
│    结果: [{start, end, text[, speaker]}]       │
└─────────────┬───────────────────────────────┘
              ▼
┌─────────────────────────────────────────────┐
│ 3.5 说话人分离（可选，勾选"区分说话人"才运行）   │
│    SenseVoice：已在第3步按说话人切分并打标       │
│    其它引擎：diarize_audio()+assign_speakers()  │
│            事后按时间重叠归属                    │
│    → [{start, end, text, speaker: 1}]         │
│    （未勾选时整步跳过，结果与旧版一致）           │
└─────────────┬───────────────────────────────┘
              ▼
┌─────────────────────────────────────────────┐
│ 4. 格式化输出（与视频同目录，文件名与视频同名）  │
│    segments_to_paragraphs(): 按时间间隔/说话人  │
│      切换分段，段首可加"说话人N："              │
│    → .txt (带时间戳)                          │
│    → .srt (字幕文件)                          │
│    → _plain.txt (纯文字，分段换行)             │
│    → .md / .docx / .pdf（docx 可选字体/字号）  │
└─────────────────────────────────────────────┘
```


---

## 六、sherpa-onnx 是什么？

sherpa-onnx 是 [新一代 Kaldi](https://github.com/k2-fsa/sherpa-onnx) 项目的推理框架，专门用来**跑语音相关的 ONNX 模型**。

你可以把它理解为一个"模型运行器"：

```
模型文件 (.onnx)  ──┐
                    ├──▶ sherpa-onnx ──▶ 文字结果
音频数据           ──┘
```

它不训练模型，只负责高效地运行别人训练好的模型。支持的模型包括：
- **SenseVoice**（阿里，本项目在用）
- **Whisper**（OpenAI）
- **Silero VAD**（语音检测，本项目在用）
- Paraformer、Zipformer 等

**为什么不直接用 PyTorch？** 因为 sherpa-onnx 更轻量（不依赖 PyTorch/TensorFlow），启动更快，CPU 推理速度更好。


---

## 七、模型文件说明

```
models/
├── sense-voice-small/
│   ├── model.int8.onnx        # SenseVoice 语音识别模型 (~230MB)
│   └── tokens.txt             # 词汇表（约 6000+ 字/词/符号）
├── silero_vad.onnx            # Silero VAD 语音检测模型 (2.2MB)
└── speaker-diarization/       # 说话人分离（首次启用时自动下载）
    ├── segmentation/model.onnx    # pyannote 分割模型 (~6MB)
    └── embedding/campplus_zh.onnx # 3D-Speaker 中文声纹模型 (~27MB)
```

| 模型 | 大小 | 作用 | 来源 |
|------|------|------|------|
| SenseVoice-Small | 230MB | 语音→文字 | 阿里通义实验室 |
| Silero VAD | 2.2MB | 检测语音段落 | Silero Team (GitHub) |
| pyannote-segmentation-3.0 | ~6MB | 说话人分割 | k2-fsa/sherpa-onnx releases |
| 3D-Speaker campplus（中文） | ~27MB | 说话人声纹嵌入 | k2-fsa/sherpa-onnx releases |

> 说话人分离的两个模型仅在前端勾选"区分说话人"且本地缺失时，才会自动从 GitHub 下载（约 33MB），之后离线使用。


---

## 八、引擎优先级

前端"转写引擎"下拉框二选一，默认 **Qwen3-ASR**（`DEFAULT_ASR_ENGINE = "qwen3"`）。选中的引擎跑本地分块 ASR，失败/未就绪再降级到 Whisper 系：

```
qwen3       ──▶  Qwen3-ASR-0.6B (LLM-based，Apple MPS，默认，更准；模型缺失则退回 SenseVoice)
sensevoice  ──▶  SenseVoice (本地 ONNX，最快，Qwen 幻觉段的兜底引擎)
     ↓ 失败
faster-whisper ──▶  Faster-Whisper (CTranslate2 加速版 Whisper)
     ↓ 失败
openai-whisper ──▶  原版 OpenAI Whisper (PyTorch，最慢)
     ↓ 显式指定
mlx-whisper ──▶  MLX Whisper (Apple Silicon 加速，需联网下载模型)
```

> `use_qwen = asrEngine == "qwen3" and qwen_asr_ready()`：选了 Qwen 但没下载模型时 `use_qwen=False`，自动落到 SenseVoice，不会报错。`WHISPER_ENGINE` 环境变量仍控制上面的 Whisper 系降级链。


---

## 九、为什么 VAD 这么重要？

VAD 的**核心价值是"跳过非语音"**（静音/背景音乐），而不是分段长度本身——分段长度由上面的"分段优化"负责。

**没有 VAD：**
```
音频: [----说话----][---静音---][---音乐---][----说话----][---静音---]
切割: |<--- 30秒 --->|<--- 30秒 --->|<--- 30秒 --->|
```
- 静音和音乐部分也被送去识别 → 容易产生乱码/幻觉
- 时间戳只能精确到"第几个 30 秒"

**有了 VAD：**
```
音频: [----说话----][---静音---][---音乐---][----说话----][---静音---]
切割: |<--段落1--->|           跳过        |<--段落2--->|
```
- 自动跳过静音和音乐，只识别真正有人说话的部分
- 精确到每段语音的起止时间（0.03 秒级）

> 注意：对"纯口播、几乎没静音"的视频，有没有 VAD 差别不大（实测固定切块也很好）；VAD 的优势在**有片头音乐、留白、多段落**的视频上才明显。真正影响速度和准确率的是上面的**分段长度优化**。


---

## 十、常见问题

**Q: 模型在哪下载的？**
- SenseVoice: 从 [ModelScope](https://modelscope.cn) 或 [HuggingFace镜像](https://hf-mirror.com) 下载
- Silero VAD: 从 [GitHub](https://github.com/snakers4/silero-vad) 下载
- 说话人分离（分割 + 声纹）: 首次启用时由程序自动从 [k2-fsa/sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases) 下载（约 33MB）

**Q: 需要 GPU 吗？**
SenseVoice / VAD / 说话人分离都是 ONNX，在 CPU 上就很快（SenseVoice 约 17 倍实时）。默认引擎 Qwen3-ASR 是 PyTorch 模型，会自动用 **Apple MPS（M 系芯片的 GPU）**，没有 MPS 时退回 CPU（会慢很多）。

**Q: 识别准确率怎么样？**
SenseVoice-Small 在中文上与 OpenAI Whisper-large-v3 持平或更优、速度快 170 倍；**遇到生僻术语、背景音乐等难音频，Qwen3-ASR 明显更准**（能识别 SenseVoice 会听错的同音词），配合"背景提示"效果最好——代价是慢约 10 倍。

**Q: 能识别英语/日语吗？**
可以。通过前端选择语言参数即可（zh/en/ja/ko）。

**Q: "区分说话人"准吗？怎么用？**
基于声纹聚类，对清晰的双人/多人对话效果不错；背景嘈杂、音色相近或频繁抢话时可能出错。用法：转写模式下勾选"区分说话人"，知道几个人就在"说话人数"里填、不确定就留空自动判定。输出会在每段前加"说话人N："。

**Q: 界面上的"模型"下拉框（small/medium…）有用吗？**
默认引擎 Qwen3-ASR 和 SenseVoice 都是单一固定模型，**该下拉框对它们不生效**。只有显式切换到 Whisper 系引擎（faster-whisper / mlx-whisper）时，模型大小才起作用。

**Q: "背景提示 / 专业词汇"框怎么用？**
转写模式下、"转写引擎"下拉框正下方的多行输入框，**仅 Qwen3-ASR 生效、可留空**。填视频主题和易错术语（如 `社交心理讲解，术语：雌劲、雄劲、雌雄同体`），Qwen 会朝这些词偏置，专治生僻同音词被听错。留空时按语言锁定正常识别。上限 500 字。

**Q: 转写文件保存在哪？**
与源视频**同一目录、同名**：下载的视频在 `downloads/`、本地上传在 `uploads/`、批量在各自批次文件夹。
