#!/usr/bin/env python3
from __future__ import annotations

import argparse
import queue
import ipaddress
import importlib.util
import json
import mimetypes
import os
import re
import signal
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlencode, urljoin, urlparse
from urllib.request import Request, urlopen


# 国内无法直连 HuggingFace，默认使用镜像；已有 HF_ENDPOINT 则保持不变
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DOWNLOAD_DIR = Path(os.environ.get("BILIBILI_DOWNLOAD_DIR", BASE_DIR / "downloads")).expanduser()
TRANSCRIPT_DIR = Path(os.environ.get("BILIBILI_TRANSCRIPT_DIR", BASE_DIR / "transcripts")).expanduser()
UPLOAD_DIR = Path(os.environ.get("BILIBILI_UPLOAD_DIR", BASE_DIR / "uploads")).expanduser()
SERVER_LOG_PATH = Path(os.environ.get("BILIBILI_SERVER_LOG", BASE_DIR / "server.log")).expanduser()


def bounded_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(minimum, min(maximum, number))


MAX_BATCH_CONCURRENCY = 16
DEFAULT_BATCH_CONCURRENCY = bounded_int(os.environ.get("BILIBILI_BATCH_CONCURRENCY"), 4, 1, MAX_BATCH_CONCURRENCY)
# UP 主主页/播放列表批量预览最多列出多少个（避免拉取上千条、前端 DOM 过载）
MAX_PLAYLIST_PREVIEW = bounded_int(os.environ.get("BILIBILI_MAX_PLAYLIST_PREVIEW"), 500, 1, 5000)

JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()
JOB_CANCEL_FLAGS: dict[str, threading.Event] = {}
JOB_CANCEL_LOCK = threading.Lock()
BATCHES: dict[str, dict[str, Any]] = {}
BATCHES_LOCK = threading.Lock()
class CancelJobException(Exception):
    """任务被用户手动取消。"""


ASR_MODEL_LOCK = threading.Lock()
ASR_INFERENCE_LOCK = threading.Lock()
SENSEVOICE_RECOGNIZERS: dict[str, Any] = {}
FASTER_WHISPER_MODELS: dict[tuple[str, str, str], Any] = {}
OPENAI_WHISPER_MODELS: dict[str, Any] = {}
GENERIC_BATCH_TITLE = "视频合集"

QUALITY_FORMATS = {
    "best": "bv*+ba/best",
    "1080": "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
    "720": "bestvideo[height<=720]+bestaudio/best[height<=720]/best",
    "480": "bestvideo[height<=480]+bestaudio/best[height<=480]/best",
}

COOKIE_BROWSERS = {"none", "chrome", "edge", "safari", "firefox"}
MODEL_SIZES = {"tiny", "base", "small", "medium", "large-v3", "turbo"}
OUTPUT_FORMATS = {"timestamp", "plain", "srt", "md", "docx", "pdf"}
DEFAULT_OUTPUT_FORMATS = {"plain", "docx"}
# Word 导出可选字体（值为 docx 中写入的字体名）与字号（中文字号→pt）
DOCX_FONTS = {"Songti SC", "方正仿宋_GBK", "Heiti SC", "Kaiti SC"}
DOCX_FONT_SIZES = {"五号": 10.5, "小四": 12.0, "四号": 14.0}
DEFAULT_DOCX_FONT = "Songti SC"
DEFAULT_DOCX_SIZE = "小四"


def docx_font_of(value: Any) -> str:
    v = str(value or "").strip()
    return v if v in DOCX_FONTS else DEFAULT_DOCX_FONT


def docx_size_pt_of(value: Any) -> float:
    return DOCX_FONT_SIZES.get(str(value or "").strip(), DOCX_FONT_SIZES[DEFAULT_DOCX_SIZE])
# SenseVoice ONNX 模型目录（sherpa-onnx 使用，完全本地，无需联网）
SENSE_VOICE_MODEL_DIR = BASE_DIR / "models" / "sense-voice-small"
# mlx-whisper 模型名对应 HuggingFace repo
MLX_MODEL_MAP: dict[str, str] = {
    "tiny":     "mlx-community/whisper-tiny",
    "base":     "mlx-community/whisper-base",
    "small":    "mlx-community/whisper-small",
    "medium":   "mlx-community/whisper-medium",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "turbo":    "mlx-community/whisper-large-v3-turbo",
}
LANGUAGES = {"", "zh", "en", "ja", "ko"}
AUDIO_SUFFIXES = {".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg", ".opus", ".wma", ".aiff", ".aif"}
AUDIO_EXPORT_FORMATS = {"mp3", "m4a"}  # 下载时可提取的音频格式
VIDEO_SUFFIXES = {".mp4", ".mkv", ".webm", ".mov", ".m4v"}
LOCAL_MEDIA_SUFFIXES = AUDIO_SUFFIXES | VIDEO_SUFFIXES
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_RESOLUTIONS = {
    "720": (1280, 720),
    "1080": (1920, 1080),
    "square": (1080, 1080),
}


def ensure_dirs() -> None:
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def module_exists(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def whisper_engine() -> str:
    # 优先级：sensevoice > faster > openai > mlx（mlx 需要 HuggingFace 网络，最后）
    return os.environ.get("WHISPER_ENGINE", "sensevoice").strip().lower()


SENSE_VOICE_MODEL_FILE = "model.int8.onnx"  # int8 量化版，~230MB，速度更快
SILERO_VAD_MODEL = BASE_DIR / "models" / "silero_vad.onnx"

# ── 转写引擎：qwen3(默认,更准,慢, LLM-based) / sensevoice(快) ──
ASR_ENGINES = {"sensevoice", "qwen3"}
DEFAULT_ASR_ENGINE = "qwen3"
ASR_CONTEXT_MAX = 500  # 背景提示最大长度，避免撑爆 prompt
QWEN_ASR_MODEL_DIR = BASE_DIR / "models" / "qwen3-asr-0.6b-hf"
QWEN_ASR_LOCK = threading.Lock()
QWEN_ASR_OBJ: dict[str, Any] = {}  # 缓存 (processor, model, device, dtype)


def qwen_asr_ready() -> bool:
    """Qwen3-ASR 模型与依赖是否就绪。"""
    return (QWEN_ASR_MODEL_DIR / "model.safetensors").is_file() and module_exists("transformers") and module_exists("torch")


def asr_engine_of(value: Any) -> str:
    v = str(value or DEFAULT_ASR_ENGINE).strip().lower()
    return v if v in ASR_ENGINES else DEFAULT_ASR_ENGINE


def asr_context_of(value: Any) -> str:
    """背景提示/专业词汇（仅 Qwen 生效），去空白并限长。"""
    return str(value or "").strip()[:ASR_CONTEXT_MAX]


_HANGUL_KANA_RE = re.compile(r"[가-힣ぁ-んァ-ンｱ-ﾝ]")


def asr_text_is_garbage(text: str, language: str = "zh") -> bool:
    """判断一段 ASR 输出是否疑似幻觉（Qwen 在 MPS 上偶发跑偏：韩/日文、大量拉丁、重复符号）。"""
    t = (text or "").strip()
    if not t:
        return False  # 空=静音，正常
    if re.search(r"(.)\1{3,}", t):  # 同一字符重复≥4次（0000/aaaa）
        return True
    zh = language.startswith("zh")
    if zh and _HANGUL_KANA_RE.search(t):  # 中文场景冒出韩文/日文假名
        return True
    letters = len(re.findall(r"[A-Za-z]", t))
    if zh and letters > 5 and letters > 0.4 * len(t):  # 几乎全是拉丁字母
        return True
    toks = [x for x in re.split(r"\s+", t) if x]  # 某个词重复出现多次（comment 0 0 0 0）
    if len(toks) >= 4:
        from collections import Counter
        if Counter(toks).most_common(1)[0][1] >= 4:
            return True
    return False


# ── 中文数字逆文本正则化（ITN）：把"三十八/六十/百分之八十"→"38/60/80%"，对齐 SenseVoice(use_itn) 的数字风格 ──
# Qwen3-ASR 是逐字转写、无内置 ITN，会把数字写成汉字；这里做保守后处理。
_ITN_SIMPLE = "零〇一二三四五六七八九两"   # 无位值的个位数字
_ITN_PLACE = "十百千万亿"                    # 位值字，出现即基本是真实数字
_ITN_ALL = _ITN_SIMPLE + _ITN_PLACE
_ITN_RUN = re.compile(rf"[{_ITN_ALL}](?:[{_ITN_ALL}点]*[{_ITN_ALL}])?")
_ITN_PCT = re.compile(rf"百分之([{_ITN_ALL}点]+)")
_ITN_DIGIT = {"零": "0", "〇": "0", "一": "1", "二": "2", "三": "3", "四": "4",
              "五": "5", "六": "6", "七": "7", "八": "8", "九": "9"}


def _cn2an_or_none(s: str) -> str | None:
    try:
        import cn2an  # type: ignore
        return str(cn2an.cn2an(s, "smart"))
    except Exception:
        return None


def chinese_number_itn(text: str) -> str:
    """中文数字→阿拉伯数字。保守策略避免误伤成语/约数：
    只转"含位值(十/百/千/万/亿)的数字串"或"含零/≥4位的纯数字串(年份/序列号)"；
    跳过单字(十分/九折)与"七八/三四/四两"这类约数。cn2an 缺失时原样返回。"""
    if not text or not module_exists("cn2an"):
        return text

    def _conv(m: "re.Match[str]") -> str:
        s = m.group(0)
        if len(s) < 2:
            return s
        if any(c in _ITN_PLACE for c in s):          # 含位值：三十八/六十/两百 → cn2an
            d = _cn2an_or_none(s)
            return d if d is not None else s
        if ("零" in s or "〇" in s or len(s) >= 4) and all(c in _ITN_DIGIT for c in s):
            return "".join(_ITN_DIGIT[c] for c in s)  # 纯数字串：二零二四 → 2024
        return s                                       # 七八/三四/四两 等约数保持不变

    def _pct(m: "re.Match[str]") -> str:
        d = _cn2an_or_none(m.group(1))
        return f"{d}%" if d is not None else m.group(0)

    return _ITN_RUN.sub(_conv, _ITN_PCT.sub(_pct, text))


def get_qwen_asr() -> Any:
    """懒加载并缓存 Qwen3-ASR（首次加载较慢、占内存~1.5GB）。"""
    with QWEN_ASR_LOCK:
        if not QWEN_ASR_OBJ:
            import torch  # type: ignore
            from transformers import AutoProcessor, AutoModelForMultimodalLM  # type: ignore

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            dtype = torch.float16 if device == "mps" else torch.float32
            proc = AutoProcessor.from_pretrained(str(QWEN_ASR_MODEL_DIR))
            model = AutoModelForMultimodalLM.from_pretrained(str(QWEN_ASR_MODEL_DIR), dtype=dtype).to(device).eval()
            QWEN_ASR_OBJ.update({"proc": proc, "model": model, "device": device, "dtype": dtype})
        return QWEN_ASR_OBJ


def qwen_transcribe_chunk(audio_chunk: "np.ndarray", language: str = "zh", context: str = "") -> str:
    """用 Qwen3-ASR 识别一段音频（16k float32）。

    context 非空时，把主题/专业词汇放进 system prompt，Qwen 会朝这些词偏置，
    修正生僻同音词（如"雌劲/雄劲"被听成"磁性"）；为空时按语言锁定识别以抑制幻觉。
    """
    import torch  # type: ignore

    obj = get_qwen_asr()
    proc, model, device, dtype = obj["proc"], obj["model"], obj["device"], obj["dtype"]
    ctx = (context or "").strip()
    if ctx:
        messages = [
            {"role": "system", "content": [{"type": "text", "text": ctx}]},
            {"role": "user", "content": [{"type": "audio", "audio": audio_chunk}]},
        ]
        inputs = proc.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True
        ).to(device, dtype)
    else:
        inputs = proc.apply_transcription_request(audio=audio_chunk, language=language or None).to(device, dtype)
    with ASR_INFERENCE_LOCK:
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=400, do_sample=False)
    gen = out[:, inputs["input_ids"].shape[1]:]
    return str(proc.decode(gen, return_format="transcription_only")[0]).strip()

# ── 说话人分离（speaker diarization）：sherpa-onnx 离线方案，全离线、无需账号 ──
SPEAKER_DIARIZATION_DIR = BASE_DIR / "models" / "speaker-diarization"
SEG_MODEL_PATH = SPEAKER_DIARIZATION_DIR / "segmentation" / "model.onnx"
EMB_MODEL_PATH = SPEAKER_DIARIZATION_DIR / "embedding" / "campplus_zh.onnx"
# k2-fsa/sherpa-onnx GitHub releases（无需鉴权，约 30MB）
SEG_MODEL_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
EMB_MODEL_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
MAX_SPEAKERS = 20
DIARIZATION_LOCK = threading.Lock()
DIARIZATION_OBJ: dict[int, Any] = {}  # 按 num_clusters 缓存


def sense_voice_ready() -> bool:
    """sherpa-onnx SenseVoice 模型文件是否已就绪（本地）"""
    if not module_exists("sherpa_onnx"):
        return False
    return (SENSE_VOICE_MODEL_DIR / SENSE_VOICE_MODEL_FILE).is_file() and (SENSE_VOICE_MODEL_DIR / "tokens.txt").is_file()


def vad_available() -> bool:
    return module_exists("sherpa_onnx") and SILERO_VAD_MODEL.is_file()


def get_sensevoice_recognizer(language: str) -> Any:
    import sherpa_onnx  # type: ignore

    key = language or "zh"
    with ASR_MODEL_LOCK:
        recognizer = SENSEVOICE_RECOGNIZERS.get(key)
        if recognizer is None:
            recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(SENSE_VOICE_MODEL_DIR / SENSE_VOICE_MODEL_FILE),
                tokens=str(SENSE_VOICE_MODEL_DIR / "tokens.txt"),
                language=key,
                use_itn=True,
                debug=False,
                num_threads=os.cpu_count() or 4,
            )
            SENSEVOICE_RECOGNIZERS[key] = recognizer
        return recognizer


def diarization_models_present() -> bool:
    """说话人分离所需的两个 ONNX 模型是否已就绪。"""
    return module_exists("sherpa_onnx") and SEG_MODEL_PATH.is_file() and EMB_MODEL_PATH.is_file()


def _download_to(url: str, dest: Path, job_id: str = "") -> None:
    """流式下载到临时文件再原子改名到 dest。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = Request(url, headers={"User-Agent": "bilibili-video-tool"})
    with urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)


def ensure_diarization_models(job_id: str = "") -> bool:
    """确保说话人分离模型就绪；缺失时尝试下载。失败只记日志并返回 False，绝不抛出。"""
    if not module_exists("sherpa_onnx"):
        if job_id:
            append_log(job_id, "未安装 sherpa-onnx，跳过说话人分离")
        return False
    if diarization_models_present():
        return True
    with DIARIZATION_LOCK:
        if diarization_models_present():
            return True
        try:
            import tarfile
            import tempfile

            if not SEG_MODEL_PATH.is_file():
                if job_id:
                    append_log(job_id, "下载说话人分割模型（pyannote-segmentation）…")
                with tempfile.NamedTemporaryFile(suffix=".tar.bz2", delete=False) as tf:
                    tar_path = Path(tf.name)
                try:
                    _download_to(SEG_MODEL_URL, tar_path, job_id)
                    SEG_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                    with tarfile.open(tar_path, "r:bz2") as tar:
                        member = next((m for m in tar.getmembers() if m.name.endswith("model.onnx")), None)
                        if member is None:
                            raise RuntimeError("分割模型压缩包内未找到 model.onnx")
                        src = tar.extractfile(member)
                        if src is None:
                            raise RuntimeError("无法读取分割模型 model.onnx")
                        with SEG_MODEL_PATH.open("wb") as out:
                            shutil.copyfileobj(src, out)
                finally:
                    tar_path.unlink(missing_ok=True)

            if not EMB_MODEL_PATH.is_file():
                if job_id:
                    append_log(job_id, "下载说话人嵌入模型（campplus 中文）…")
                _download_to(EMB_MODEL_URL, EMB_MODEL_PATH, job_id)

            if diarization_models_present():
                if job_id:
                    append_log(job_id, "说话人分离模型已就绪")
                return True
            raise RuntimeError("模型文件缺失")
        except Exception as exc:
            if job_id:
                append_log(job_id, f"说话人分离模型下载失败，已跳过分离（{exc}）")
            # 清理可能的残件
            for p in (SEG_MODEL_PATH, EMB_MODEL_PATH):
                part = p.with_suffix(p.suffix + ".part")
                part.unlink(missing_ok=True)
            return False


def get_diarization(num_clusters: int) -> Any:
    """构建并缓存 OfflineSpeakerDiarization；按 num_clusters 分别缓存（-1=自动）。"""
    import sherpa_onnx  # type: ignore

    with DIARIZATION_LOCK:
        sd = DIARIZATION_OBJ.get(num_clusters)
        if sd is None:
            config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
                segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                    pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                        model=str(SEG_MODEL_PATH),
                    ),
                ),
                embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(EMB_MODEL_PATH),
                    num_threads=os.cpu_count() or 4,
                    provider="cpu",
                ),
                clustering=sherpa_onnx.FastClusteringConfig(
                    num_clusters=num_clusters,
                    threshold=0.7,  # 自动模式下越大越不易把同一人误分成多人
                ),
                min_duration_on=0.3,
                min_duration_off=0.5,
            )
            sd = sherpa_onnx.OfflineSpeakerDiarization(config)
            DIARIZATION_OBJ[num_clusters] = sd
        return sd


def _vad_segment_audio(audio_float32: "np.ndarray", sample_rate: int = 16000) -> list[tuple[float, float]]:
    """用 Silero VAD 检测语音段落，返回 [(start_sec, end_sec), ...]"""
    import sherpa_onnx  # type: ignore

    vad_config = sherpa_onnx.VadModelConfig(
        silero_vad=sherpa_onnx.SileroVadModelConfig(
            model=str(SILERO_VAD_MODEL),
            min_silence_duration=0.5,
            min_speech_duration=0.25,
            max_speech_duration=30,
            threshold=0.4,
        ),
        sample_rate=sample_rate,
        num_threads=2,
    )
    vad = sherpa_onnx.VoiceActivityDetector(vad_config, buffer_size_in_seconds=30)

    window = 512
    idx = 0
    segments: list[tuple[float, float]] = []
    speech_start: float | None = None

    while idx + window <= len(audio_float32):
        vad.accept_waveform(audio_float32[idx:idx + window])
        t = idx / sample_rate
        if vad.is_speech_detected() and speech_start is None:
            speech_start = t
        elif not vad.is_speech_detected() and speech_start is not None:
            segments.append((speech_start, t))
            speech_start = None
        idx += window

    if speech_start is not None:
        segments.append((speech_start, len(audio_float32) / sample_rate))

    # 合并过于短暂的间隔（< 0.5s）
    merged: list[tuple[float, float]] = []
    for s in segments:
        if merged and s[0] - merged[-1][1] < 0.5:
            merged[-1] = (merged[-1][0], s[1])
        else:
            merged.append(s)

    # 关键：限制单段最长时长。SenseVoice 为短句(≤30s)设计，喂超长块会又慢又错
    # （合并逻辑可能拼出几百秒的巨块）。把超长段切短，且切点选在"能量最低处"
    # （字词间的微停顿），避免硬切在词中间丢字（如"最没有技术"切丢"没有"）。
    import numpy as np  # type: ignore

    max_seg = 28.0
    win_lo = 22.0  # 在 [cur+win_lo, cur+max_seg] 窗口里找最安静的点下刀

    def _quietest_cut(seg_start: float) -> float:
        lo_i = int((seg_start + win_lo) * sample_rate)
        hi_i = int((seg_start + max_seg) * sample_rate)
        w = int(0.1 * sample_rate)
        step = int(0.02 * sample_rate)
        hi_i = min(hi_i, len(audio_float32) - w)
        if hi_i <= lo_i:
            return seg_start + max_seg
        best_i, best_e = lo_i, float("inf")
        for i in range(lo_i, hi_i, step):
            block = audio_float32[i:i + w]
            energy = float(np.dot(block, block))
            if energy < best_e:
                best_e, best_i = energy, i
        return (best_i + w // 2) / sample_rate

    capped: list[tuple[float, float]] = []
    for s, e in merged:
        cur = s
        while e - cur > max_seg:
            cut = _quietest_cut(cur)
            if cut <= cur + 1.0 or cut >= e:  # 兜底，避免死循环
                cut = cur + max_seg
            capped.append((cur, cut))
            cur = cut
        capped.append((cur, e))
    return capped


def diarize_samples(job_id: str, audio_float32: "np.ndarray", num_speakers: int = 0) -> list[tuple[float, float, int]]:
    """对已加载的 16k 单声道音频数组做说话人分离，返回 [(start, end, speaker_int), ...]。

    供 SenseVoice 分支复用已抽取的音频，避免二次 ffmpeg。失败只记日志返回 []。
    """
    if not ensure_diarization_models(job_id):
        return []
    try:
        import sherpa_onnx  # type: ignore  # noqa: F401  仅确认可导入

        num_clusters = num_speakers if num_speakers > 0 else -1
        sd = get_diarization(num_clusters)
        update_job(job_id, stage="说话人分离中", percent=89)
        append_log(job_id, f"说话人分离：开始（{'指定 %d 人' % num_speakers if num_speakers > 0 else '自动判定人数'}）")
        with ASR_INFERENCE_LOCK:
            result = sd.process(audio_float32)
        timeline = [(float(s.start), float(s.end), int(s.speaker)) for s in result.sort_by_start_time()]
        n_speakers = len({spk for _, _, spk in timeline})
        append_log(job_id, f"说话人分离：完成，检测到 {n_speakers} 位说话人、{len(timeline)} 个语音段")
        return timeline
    except Exception as exc:
        append_log(job_id, f"说话人分离失败，已跳过（{exc}）")
        return []


def diarize_audio(job_id: str, video_path: Path, num_speakers: int = 0) -> list[tuple[float, float, int]]:
    """对整段音频做说话人分离，返回 [(start, end, speaker_int), ...]（按开始时间排序）。

    与 ASR 引擎无关：自己抽取 16k 单声道 wav（供 faster-whisper/openai 等分支兜底使用）。
    失败/缺模型只记日志并返回 []，绝不让任务失败。
    """
    if not ensure_diarization_models(job_id):
        return []
    import numpy as np  # type: ignore
    import wave
    import tempfile

    tmp_wav_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
            tmp_wav_path = tmp_wav.name
        run_cancellable_subprocess(
            job_id,
            ["ffmpeg", "-nostdin", "-y", "-i", str(video_path),
             "-ar", "16000", "-ac", "1", "-f", "wav", tmp_wav_path],
            timeout=600,
            error_prefix="音频抽取",
        )
        with wave.open(tmp_wav_path, "rb") as wf:
            num_samples = wf.getnframes()
            audio_int16 = np.frombuffer(wf.readframes(num_samples), dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        return diarize_samples(job_id, audio_float32, num_speakers)
    except Exception as exc:
        append_log(job_id, f"说话人分离失败，已跳过（{exc}）")
        return []
    finally:
        if tmp_wav_path:
            Path(tmp_wav_path).unlink(missing_ok=True)


def _speaker_at(t: float, timeline: list[tuple[float, float, int]]) -> int | None:
    """返回时刻 t 处的说话人：优先落在某个区间内，否则取最近区间的说话人。"""
    best_spk = None
    best_dist = float("inf")
    for b, e, spk in timeline:
        if b <= t <= e:
            return spk
        dist = min(abs(t - b), abs(t - e))
        if dist < best_dist:
            best_dist = dist
            best_spk = spk
    return best_spk


def split_region_by_speaker(
    region_start: float,
    region_end: float,
    timeline: list[tuple[float, float, int]],
    step: float = 0.25,
    min_dur: float = 0.8,
) -> list[tuple[float, float, int | None]]:
    """把一个 VAD 语音区间按说话人轮次细分为若干单一说话人的子区间。

    timeline 为空时返回整段（speaker=None）。对过短(<min_dur)的子段做合并，抑制重叠抢话造成的频繁抖动。
    """
    if not timeline:
        return [(region_start, region_end, None)]
    # 以固定步长采样说话人标签，连续相同则合并
    subs: list[list[Any]] = []
    t = region_start
    while t < region_end - 1e-6:
        mid = (t + min(t + step, region_end)) / 2.0
        spk = _speaker_at(mid, timeline)
        if subs and subs[-1][2] == spk:
            subs[-1][1] = min(t + step, region_end)
        else:
            subs.append([t, min(t + step, region_end), spk])
        t += step
    # 合并过短子段：并入上一段（沿用上一段说话人），抑制抖动
    merged: list[list[Any]] = []
    for s, e, spk in subs:
        if merged and (e - s) < min_dur:
            merged[-1][1] = e
        elif merged and merged[-1][2] == spk:
            merged[-1][1] = e
        else:
            merged.append([s, e, spk])
    return [(s, e, spk) for s, e, spk in merged]


def get_faster_whisper_model(model_size: str, device: str, compute_type: str) -> Any:
    from faster_whisper import WhisperModel

    key = (model_size, device, compute_type)
    with ASR_MODEL_LOCK:
        model = FASTER_WHISPER_MODELS.get(key)
        if model is None:
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
            FASTER_WHISPER_MODELS[key] = model
        return model


def get_openai_whisper_model(model_size: str) -> Any:
    import whisper

    with ASR_MODEL_LOCK:
        model = OPENAI_WHISPER_MODELS.get(model_size)
        if model is None:
            model = whisper.load_model(model_size)
            OPENAI_WHISPER_MODELS[model_size] = model
        return model


def dependency_report() -> dict[str, Any]:
    faster_whisper = module_exists("faster_whisper")
    openai_whisper = module_exists("whisper")
    mlx_whisper = module_exists("mlx_whisper")
    sherpa_onnx = module_exists("sherpa_onnx")
    sv_ready = sense_voice_ready()
    engine = whisper_engine()
    mlx_enabled = engine == "mlx"
    return {
        "python": sys.executable,
        "ytDlp": module_exists("yt_dlp"),
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "ffmpegPath": shutil.which("ffmpeg"),
        "composeReady": bool(shutil.which("ffmpeg")),
        "aria2": bool(shutil.which(ARIA2C_BIN) or Path("/opt/homebrew/bin/aria2c").exists() or Path("/usr/local/bin/aria2c").exists()),
        "aria2Path": shutil.which(ARIA2C_BIN),
        "fasterWhisper": faster_whisper,
        "openaiWhisper": openai_whisper,
        "mlxWhisper": mlx_whisper,
        "mlxWhisperEnabled": mlx_enabled,
        "sherpaOnnx": sherpa_onnx,
        "senseVoiceReady": sv_ready,
        "senseVoiceModelDir": str(SENSE_VOICE_MODEL_DIR),
        "whisperEngine": engine,
        "transcribeReady": sv_ready or faster_whisper or openai_whisper or (mlx_enabled and mlx_whisper),
        "downloadDir": str(DOWNLOAD_DIR.resolve()),
        "transcriptDir": str(TRANSCRIPT_DIR.resolve()),
    }


def validate_video_url(value: str) -> str:
    url = (value or "").strip()
    if url.startswith("magnet:"):
        return url
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if parsed.scheme not in {"http", "https"} or not host:
        raise ValueError("请输入 http/https 网络视频链接或 magnet: 磁力链接")
    lowered_host = host.lower()
    if lowered_host in {"localhost", "127.0.0.1", "0.0.0.0"} or lowered_host.endswith(".localhost"):
        raise ValueError("请输入公开视频页面链接，不支持本机地址")
    try:
        ip = ipaddress.ip_address(lowered_host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError("请输入公开视频页面链接，不支持内网地址")
    except ValueError as exc:
        if "内网地址" in str(exc):
            raise
    return url


def is_bilibili_url(url: str) -> bool:
    """是否为 B 站链接（含短链 b23.tv）。"""
    host = (urlparse(url or "").hostname or "").lower()
    return host.endswith("bilibili.com") or host.endswith("b23.tv")


def effective_cookie_browser(url: str, cookie_browser: str) -> str:
    """B 站链接但未选浏览器 Cookie 时自动改用 Chrome（B 站风控常返回 412 需 Cookie）。"""
    if (cookie_browser or "none") == "none" and is_bilibili_url(url):
        return "chrome"
    return cookie_browser or "none"


def normalize_bilibili_space_url(url: str) -> str:
    """UP 主主页链接归一化为 /UID/video，便于 yt-dlp 枚举该 UP 主的全部视频。

    例：https://space.bilibili.com/1150472191?spm... → https://space.bilibili.com/1150472191/video
    （根页面/动态页直接枚举会拿到杂项；/video 才是干净的投稿视频列表）
    """
    parsed = urlparse(url or "")
    if (parsed.hostname or "").lower() != "space.bilibili.com":
        return url
    parts = [p for p in parsed.path.split("/") if p]
    if parts and parts[0].isdigit():
        return f"https://space.bilibili.com/{parts[0]}/video"
    return url


def now_label() -> str:
    return time.strftime("%H:%M:%S")


def parse_output_formats(value: Any) -> set[str]:
    if value is None or value == "":
        return set(DEFAULT_OUTPUT_FORMATS)
    raw_items: list[Any]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return set(DEFAULT_OUTPUT_FORMATS)
        try:
            parsed = json.loads(text)
            raw_items = parsed if isinstance(parsed, list) else [parsed]
        except json.JSONDecodeError:
            raw_items = [item.strip() for item in text.split(",")]
    elif isinstance(value, list):
        raw_items = value
    else:
        raw_items = [value]
    formats = {str(item).strip() for item in raw_items if str(item).strip()}
    unknown = formats - OUTPUT_FORMATS
    if unknown:
        raise ValueError(f"不支持的输出格式：{', '.join(sorted(unknown))}")
    return formats or set(DEFAULT_OUTPUT_FORMATS)


def create_job(payload: dict[str, Any]) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id,
        "kind": payload.get("kind", "download"),
        "status": "queued",
        "stage": "排队中",
        "percent": 0,
        "url": payload["url"],
        "quality": payload["quality"],
        "resolution": payload.get("resolution", ""),
        "transcribe": payload["transcribe"],
        "outputFormats": list(payload.get("outputFormats") or DEFAULT_OUTPUT_FORMATS),
        "title": str(payload.get("title") or ""),
        "batchId": str(payload.get("batchId") or ""),
        "batchTitle": str(payload.get("batchTitle") or ""),
        "batchIndex": payload.get("batchIndex") or "",
        "outputDir": str(payload.get("downloadDir") or ""),
        "videoPath": "",
        "videoUrl": "",
        "audioPath": "",
        "audioUrl": "",
        "transcriptPath": "",
        "transcriptUrl": "",
        "srtPath": "",
        "srtUrl": "",
        "plainPath": "",
        "plainUrl": "",
        "mdPath": "",
        "mdUrl": "",
        "docxPath": "",
        "docxUrl": "",
        "pdfPath": "",
        "pdfUrl": "",
        "error": "",
        "speed": "",
        "eta": "",
        "createdAt": now_label(),
        "updatedAt": now_label(),
        "logs": [],
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    with JOB_CANCEL_LOCK:
        JOB_CANCEL_FLAGS[job_id] = threading.Event()
    return job.copy()


def update_job(job_id: str, **changes: Any) -> None:
    with JOBS_LOCK:
        job = JOBS[job_id]
        job.update(changes)
        job["updatedAt"] = now_label()


def append_log(job_id: str, message: str) -> None:
    with JOBS_LOCK:
        job = JOBS[job_id]
        job["logs"].append({"time": now_label(), "message": message})
        job["logs"] = job["logs"][-80:]
        job["updatedAt"] = now_label()


def get_job(job_id: str) -> dict[str, Any] | None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        return json.loads(json.dumps(job)) if job else None


def get_job_cancel_flag(job_id: str) -> threading.Event:
    with JOB_CANCEL_LOCK:
        flag = JOB_CANCEL_FLAGS.get(job_id)
        if flag is None:
            flag = threading.Event()
            JOB_CANCEL_FLAGS[job_id] = flag
        return flag


def job_summary(job: dict[str, Any]) -> dict[str, Any]:
    summary_keys = {
        "id", "kind", "status", "stage", "percent", "url", "quality", "resolution", "transcribe",
        "outputFormats", "title", "batchId", "batchTitle", "batchIndex", "outputDir", "videoPath",
        "videoUrl", "audioPath", "audioUrl", "transcriptPath", "transcriptUrl", "srtPath", "srtUrl",
        "plainPath", "plainUrl",
        "mdPath", "mdUrl", "docxPath", "docxUrl", "pdfPath", "pdfUrl", "error", "speed", "eta",
        "createdAt", "updatedAt",
    }
    summary = {key: job.get(key) for key in summary_keys if key in job}
    summary["logs"] = list(job.get("logs") or [])[-80:]
    return summary


def list_jobs() -> list[dict[str, Any]]:
    with JOBS_LOCK:
        summaries = [job_summary(job) for job in reversed(list(JOBS.values()))]
    return json.loads(json.dumps(summaries))


def update_batch(batch_id: str, **changes: Any) -> None:
    with BATCHES_LOCK:
        batch = BATCHES.get(batch_id)
        if not batch:
            return
        batch.update(changes)
        batch["updatedAt"] = now_label()


def get_batch(batch_id: str) -> dict[str, Any] | None:
    with BATCHES_LOCK:
        batch = BATCHES.get(batch_id)
        return json.loads(json.dumps(batch)) if batch else None


def summarize_batch(batch: dict[str, Any], jobs_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    job_ids = [str(item) for item in batch.get("jobIds") or []]
    jobs = [jobs_by_id[job_id] for job_id in job_ids if job_id in jobs_by_id]
    total = len(job_ids)
    done = sum(1 for job in jobs if job.get("status") == "done")
    error = sum(1 for job in jobs if job.get("status") == "error")
    cancelled = sum(1 for job in jobs if job.get("status") == "cancelled")
    running = sum(1 for job in jobs if job.get("status") == "running")
    queued = max(0, total - done - error - cancelled - running)
    percent = round(sum(float(job.get("percent") or 0) for job in jobs) / total, 1) if total else 0
    finished = done + error + cancelled
    if total and done == total:
        status = "done"
        stage = "全部完成"
    elif total and finished == total and error:
        status = "error"
        stage = f"{error} 个失败"
    elif total and finished == total and cancelled:
        status = "cancelled"
        stage = f"{cancelled} 个已取消"
    elif running or done or error or cancelled:
        status = "running"
        stage = f"{done}/{total} 已完成，{running} 个处理中"
    else:
        status = "queued"
        stage = "等待开始"
    return {
        **batch,
        "status": status,
        "stage": stage,
        "percent": percent,
        "total": total,
        "doneCount": done,
        "errorCount": error,
        "cancelledCount": cancelled,
        "runningCount": running,
        "queuedCount": queued,
    }


def list_batches() -> list[dict[str, Any]]:
    with BATCHES_LOCK:
        batches = list(BATCHES.values())
    with JOBS_LOCK:
        jobs_by_id = {job_id: json.loads(json.dumps(job)) for job_id, job in JOBS.items()}
    summaries = [summarize_batch(batch, jobs_by_id) for batch in batches]
    return json.loads(json.dumps(list(reversed(summaries))))


def human_bytes(value: float | int | None) -> str:
    if not value:
        return ""
    number = float(value)
    for unit in ["B", "KB", "MB", "GB"]:
        if number < 1024:
            return f"{number:.1f} {unit}"
        number /= 1024
    return f"{number:.1f} TB"


def artifact_root(kind: str) -> Path:
    if kind == "downloads":
        return DOWNLOAD_DIR
    if kind == "transcripts":
        return TRANSCRIPT_DIR
    if kind == "uploads":
        return UPLOAD_DIR
    raise ValueError("不支持的文件类型")


def path_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def artifact_kind_for_path(path: Path) -> str:
    if path_inside(path, DOWNLOAD_DIR):
        return "downloads"
    if path_inside(path, UPLOAD_DIR):
        return "uploads"
    return "transcripts"


def artifact_url(kind: str, path: Path) -> str:
    root = artifact_root(kind)
    try:
        relative = path.resolve().relative_to(root.resolve())
    except ValueError:
        relative = Path(path.name)
    return f"/files/{kind}/{quote(relative.as_posix())}"


class JobLogger:
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id

    def debug(self, message: str) -> None:
        return None

    def warning(self, message: str) -> None:
        append_log(self.job_id, message)

    def error(self, message: str) -> None:
        append_log(self.job_id, message)


def require_download_dependencies() -> None:
    report = dependency_report()
    if not report["ytDlp"]:
        raise RuntimeError("缺少 yt-dlp：请先运行 python -m pip install -r requirements.txt")
    if not report["ffmpeg"]:
        raise RuntimeError("缺少 ffmpeg：macOS 可运行 brew install ffmpeg")


def require_transcribe_dependencies() -> None:
    report = dependency_report()
    if not report["transcribeReady"]:
        raise RuntimeError(
            "缺少可用转写依赖。\n"
            "推荐：pip install sherpa-onnx 并下载 SenseVoice 模型到 models/sense-voice-small/\n"
            "备选：pip install faster-whisper"
        )


def require_compose_dependencies() -> None:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("缺少 ffmpeg：macOS 可运行 brew install ffmpeg")


def progress_hook(job_id: str, transcribe: bool):
    download_cap = 78 if transcribe else 95

    def hook(data: dict[str, Any]) -> None:
        # 检查是否被用户取消
        with JOB_CANCEL_LOCK:
            flag = JOB_CANCEL_FLAGS.get(job_id)
        if flag and flag.is_set():
            raise CancelJobException("任务已被用户取消")
        status = data.get("status")
        if status == "downloading":
            downloaded = data.get("downloaded_bytes") or 0
            total = data.get("total_bytes") or data.get("total_bytes_estimate") or 0
            percent = 8
            if total:
                percent = min(download_cap, 5 + (downloaded / total) * (download_cap - 5))
            speed = human_bytes(data.get("speed"))
            eta = data.get("eta")
            update_job(
                job_id,
                status="running",
                stage="下载中",
                percent=round(percent, 1),
                speed=f"{speed}/s" if speed else "",
                eta=f"约 {eta}s" if eta else "",
            )
        elif status == "finished":
            update_job(job_id, status="running", stage="合并音视频", percent=download_cap)
            filename = Path(data.get("filename") or "").name
            if filename:
                append_log(job_id, f"下载完成：{filename}")

    return hook


def choose_recent_file(started_at: float, directory: Path = DOWNLOAD_DIR) -> Path:
    candidates = []
    ignored_suffixes = {".part", ".ytdl", ".temp", ".tmp"}
    for path in directory.iterdir():
        if not path.is_file() or path.suffix in ignored_suffixes:
            continue
        if path.stat().st_mtime >= started_at - 2:
            candidates.append(path)
    if not candidates:
        raise RuntimeError("下载结束但没有找到生成的视频文件")
    preferred = [path for path in candidates if path.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}]
    return max(preferred or candidates, key=lambda item: item.stat().st_mtime)


def strip_bilibili_id_suffix(path: Path) -> Path:
    stem = re.sub(r"\s+\[BV[0-9A-Za-z]+\]$", "", path.stem)
    if stem == path.stem:
        return path

    target = path.with_name(stem + path.suffix)
    counter = 2
    while target.exists() and target != path:
        target = path.with_name(f"{stem}-{counter}{path.suffix}")
        counter += 1
    return path.rename(target)


TITLE_TAG_RE = re.compile(r"<title>([^<]*)</title>", re.IGNORECASE)


PLAYER_JSON_RE = re.compile(r"player_aaaa\s*=\s*(\{.*?\})\s*(?:;|<)", re.DOTALL)


def _fetch_page(page_url: str) -> str:
    req = Request(page_url, headers={**DEFAULT_HTTP_HEADERS, "Referer": page_url})
    try:
        with urlopen(req, timeout=15) as response:
            return response.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def _extract_title(html: str) -> str:
    title_match = TITLE_TAG_RE.search(html)
    if not title_match:
        return ""
    raw_title = title_match.group(1).strip()
    raw_title = re.sub(r"\s*[-–—|｜]\s*(高清|在线播放|电影天堂|视频|播放).*$", "", raw_title, flags=re.IGNORECASE)
    return raw_title.strip()[:120]


def _extract_video_urls(html: str) -> list[str]:
    """从 HTML 中提取所有视频直链（player_aaaa JSON + 正则匹配）。"""
    candidates: list[str] = []
    seen: set[str] = set()

    # 优先从 player_aaaa JSON 中提取（CMS 播放页标准格式）
    m = PLAYER_JSON_RE.search(html)
    if m:
        try:
            import json as _json
            data = _json.loads(m.group(1))
            url = data.get("url", "").replace("\\/", "/")
            if url and url not in seen:
                seen.add(url)
                candidates.append(url)
        except Exception:
            pass

    for pattern in (VIDEO_SRC_RE, VIDEO_TAG_SRC_RE):
        for match in pattern.finditer(html):
            url = match.group(1)
            if url not in seen:
                seen.add(url)
                candidates.append(url)

    for match in VIDEO_SRC_ESCAPED_RE.finditer(html):
        url = match.group(1).replace("\\/", "/")
        if url not in seen:
            seen.add(url)
            candidates.append(url)

    return candidates


def _find_alt_source_urls(html: str, page_url: str) -> list[str]:
    """从播放页提取其他播放源页面的 URL（不同 sid）。"""
    alt_urls: list[str] = []
    # 匹配 /dyplay/ID-SID-NID/ 格式的链接
    current_match = re.search(r"/dyplay/(\d+)-(\d+)-(\d+)/", page_url)
    if not current_match:
        return []
    vid, cur_sid, nid = current_match.groups()
    # 在页面 playlist-tab 区域找其他源的链接
    for m in re.finditer(rf'/dyplay/{vid}-(\d+)-{nid}/', html):
        sid = m.group(1)
        if sid != cur_sid:
            base = re.match(r"(https?://[^/]+)", page_url)
            if base:
                alt_url = f"{base.group(1)}/dyplay/{vid}-{sid}-{nid}/"
                if alt_url not in alt_urls:
                    alt_urls.append(alt_url)
    return alt_urls


def _speed_test_m3u8(m3u8_url: str, timeout: int = 15) -> float:
    """下载 m3u8 的第一个分片来测速，返回字节/秒。超时或失败返回 0。"""
    try:
        req = Request(m3u8_url, headers={"User-Agent": DEFAULT_HTTP_HEADERS["User-Agent"]})
        with urlopen(req, timeout=10) as resp:
            manifest = resp.read().decode("utf-8", errors="replace")
        # 如果是主播放列表（包含子播放列表），先解析子列表
        if "#EXT-X-STREAM-INF" in manifest:
            for line in manifest.splitlines():
                if line.startswith("/"):
                    parsed = re.match(r"(https?://[^/]+)", m3u8_url)
                    if parsed:
                        sub_url = parsed.group(1) + line
                        req2 = Request(sub_url, headers={"User-Agent": DEFAULT_HTTP_HEADERS["User-Agent"]})
                        with urlopen(req2, timeout=10) as resp2:
                            manifest = resp2.read().decode("utf-8", errors="replace")
                    break
        # 取第一个 ts 分片
        first_ts = ""
        for line in manifest.splitlines():
            if line.startswith("http"):
                first_ts = line.strip()
                break
        if not first_ts:
            return 0
        req3 = Request(first_ts, headers={"User-Agent": DEFAULT_HTTP_HEADERS["User-Agent"]})
        start = time.time()
        with urlopen(req3, timeout=timeout) as resp3:
            data = resp3.read(256 * 1024)  # 最多读 256KB
        elapsed = time.time() - start
        return len(data) / max(elapsed, 0.01)
    except Exception:
        return 0


def scrape_page_video_info(page_url: str, job_id: str = "") -> tuple[str, str]:
    """从普通网页中抓取直接的视频地址（m3u8 / mp4）和页面标题。
    自动提取多个播放源并测速选最快的。
    返回 (video_url, page_title) — video_url 为空表示未找到。
    """
    html = _fetch_page(page_url)
    if not html:
        return "", ""

    page_title = _extract_title(html)
    candidates = _extract_video_urls(html)

    # 查找其他播放源页面，提取更多候选 URL
    alt_pages = _find_alt_source_urls(html, page_url)
    for alt_url in alt_pages[:3]:  # 最多检查 3 个备选源
        alt_html = _fetch_page(alt_url)
        if alt_html:
            for u in _extract_video_urls(alt_html):
                if u not in candidates:
                    candidates.append(u)

    if not candidates:
        return "", page_title

    # 分类
    m3u8_urls = [u for u in candidates if ".m3u8" in u.lower()]
    mp4_urls = [u for u in candidates if ".mp4" in u.lower()]

    # 如果有多个 m3u8 源，测速选最快的
    if len(m3u8_urls) > 1:
        if job_id:
            append_log(job_id, f"发现 {len(m3u8_urls)} 个播放源，正在测速选最快…")
        speeds: list[tuple[str, float]] = []
        for u in m3u8_urls:
            spd = _speed_test_m3u8(u, timeout=12)
            speeds.append((u, spd))
            if job_id:
                host = re.search(r"//([^/]+)", u)
                tag = host.group(1) if host else u[:40]
                append_log(job_id, f"  {tag}: {spd / 1024:.1f} KB/s")
        speeds.sort(key=lambda x: x[1], reverse=True)
        best_url, best_speed = speeds[0]
        if best_speed > 0:
            if job_id:
                append_log(job_id, f"选择最快源: {best_speed / 1024:.1f} KB/s")
            return best_url, page_title

    video_url = (m3u8_urls[0] if m3u8_urls else
                 (mp4_urls[0] if mp4_urls else
                  (candidates[0] if candidates else "")))
    return video_url, page_title


def _http_get_bytes(url: str, referer: str = "", timeout: int = 30, retries: int = 3) -> bytes:
    """带 UA/Referer 与重试的二进制下载，用于抓取 m3u8 分片与密钥。"""
    headers = dict(DEFAULT_HTTP_HEADERS)
    if referer:
        headers["Referer"] = referer
    last: Exception | None = None
    for i in range(retries):
        try:
            with urlopen(Request(url, headers=headers), timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            if i < retries - 1:
                time.sleep(1)
    raise last or RuntimeError(f"下载失败：{url}")


def _parse_m3u8(m3u8_url: str, referer: str) -> dict[str, Any] | None:
    """解析 m3u8（自动展开 master → 最高码率媒体列表）。

    返回 {segments, key_url, total_dur, out_lines}；out_lines 是把分片/密钥 URI
    改写成本地文件名后的播放列表内容。无法解析时返回 None（调用方回退直连 ffmpeg）。
    """
    try:
        text = _http_get_bytes(m3u8_url, referer, timeout=15).decode("utf-8", errors="replace")
    except Exception:
        return None
    if "#EXTM3U" not in text:
        return None

    # master 列表：挑选最高 BANDWIDTH 的变体，再取其媒体列表
    if "#EXT-X-STREAM-INF" in text:
        lines = text.splitlines()
        best_bw, best_uri = -1, ""
        for i, line in enumerate(lines):
            if line.startswith("#EXT-X-STREAM-INF"):
                bw_m = re.search(r"BANDWIDTH=(\d+)", line)
                bw = int(bw_m.group(1)) if bw_m else 0
                for nxt in lines[i + 1:]:
                    if nxt.strip() and not nxt.startswith("#"):
                        if bw > best_bw:
                            best_bw, best_uri = bw, nxt.strip()
                        break
        if not best_uri:
            return None
        m3u8_url = urljoin(m3u8_url, best_uri)
        try:
            text = _http_get_bytes(m3u8_url, referer, timeout=15).decode("utf-8", errors="replace")
        except Exception:
            return None

    segments: list[str] = []
    key_url: str | None = None
    total_dur = 0.0
    out_lines: list[str] = []
    seg_idx = 0
    for raw in text.splitlines():
        s = raw.strip()
        if s.startswith("#EXT-X-KEY"):
            method = re.search(r"METHOD=([^,]+)", s)
            uri_m = re.search(r'URI="([^"]+)"', s)
            if method and method.group(1) != "NONE" and uri_m:
                key_url = urljoin(m3u8_url, uri_m.group(1))
                s = s.replace(uri_m.group(1), "key.key")  # 改写为本地密钥文件
            out_lines.append(s)
        elif s.startswith("#EXTINF"):
            d = re.search(r"#EXTINF:([\d.]+)", s)
            if d:
                total_dur += float(d.group(1))
            out_lines.append(s)
        elif s and not s.startswith("#"):
            segments.append(urljoin(m3u8_url, s))
            out_lines.append(f"seg{seg_idx:05d}.ts")  # 改写为本地分片文件
            seg_idx += 1
        else:
            out_lines.append(s)  # 保留 MEDIA-SEQUENCE 等标签，确保 IV 推导正确

    if not segments:
        return None
    return {"segments": segments, "key_url": key_url,
            "total_dur": total_dur, "out_lines": out_lines}


def _ffmpeg_hls_download(job_id: str, m3u8_url: str, output_dir: Path,
                         title: str = "", referer: str = "") -> Path:
    """下载 AES-128 加密的 m3u8 流。

    优先解析播放列表并用线程池并发抓取分片（网络这段并行，速度可数倍于单连接），
    再让 ffmpeg 在本地完成 AES-128 解密与合流；解析失败则回退到直连 ffmpeg。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^\w\s\-_.]", "_", title).strip(" ._")[:120] if title else "video"
    safe_name = safe_name or "video"
    out_path = unique_file_path(output_dir, f"{safe_name}.mp4")

    parsed = _parse_m3u8(m3u8_url, referer)
    if not parsed:
        append_log(job_id, "无法解析分片列表，改用 ffmpeg 直连下载…")
        return _ffmpeg_hls_download_direct(job_id, m3u8_url, out_path, referer)

    segments: list[str] = parsed["segments"]
    key_url: str | None = parsed["key_url"]
    total_dur: float = parsed["total_dur"]
    out_lines: list[str] = parsed["out_lines"]
    n = len(segments)
    tmp_dir = output_dir / f".hls_{job_id[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cancel = get_job_cancel_flag(job_id)

    dur_txt = f"，总时长 {int(total_dur) // 60}:{int(total_dur) % 60:02d}" if total_dur else ""
    append_log(job_id, f"并发下载 {n} 个分片{dur_txt}…")
    update_job(job_id, stage="并发下载分片 0%", percent=10)

    try:
        if key_url:
            (tmp_dir / "key.key").write_bytes(_http_get_bytes(key_url, referer))

        def fetch(idx: int) -> None:
            if cancel.is_set():
                raise CancelJobException("任务已被用户取消")
            (tmp_dir / f"seg{idx:05d}.ts").write_bytes(_http_get_bytes(segments[idx], referer))

        done = 0
        failed: list[int] = []
        with ThreadPoolExecutor(max_workers=16) as ex:
            futs = {ex.submit(fetch, i): i for i in range(n)}
            for fut in as_completed(futs):
                if cancel.is_set():
                    for f in futs:
                        f.cancel()
                    raise CancelJobException("任务已被用户取消")
                try:
                    fut.result()
                except CancelJobException:
                    for f in futs:
                        f.cancel()
                    raise
                except Exception:  # noqa: BLE001
                    failed.append(futs[fut])
                    continue
                done += 1
                if done % 5 == 0 or done == n:
                    update_job(job_id, stage=f"并发下载分片 {int(100 * done / n)}%",
                               percent=10 + int(78 * done / n))

        if failed:
            raise RuntimeError(f"有 {len(failed)} 个分片下载失败，CDN 可能不稳定，请重试")

        playlist = tmp_dir / "local.m3u8"
        playlist.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

        update_job(job_id, stage="合并分片中", percent=90)
        append_log(job_id, "分片下载完成，正在本地解密合并…")
        # 本地播放列表 + AES 密钥：只读本地文件，需放开 file/crypto 协议白名单
        run_cancellable_subprocess(
            job_id,
            ["ffmpeg", "-nostdin", "-y",
             "-allowed_extensions", "ALL",
             "-protocol_whitelist", "file,crypto,data",
             "-i", str(playlist),
             "-c", "copy",
             "-bsf:a", "aac_adtstoasc",
             "-movflags", "+faststart",
             str(out_path)],
            timeout=1800,
            error_prefix="合并 m3u8 分片",
        )
        if not out_path.exists() or out_path.stat().st_size < 1024:
            out_path.unlink(missing_ok=True)
            raise RuntimeError("合并 m3u8 分片失败，可能是密钥或分片损坏")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    update_job(
        job_id,
        videoPath=str(out_path.resolve()),
        videoUrl=artifact_url("downloads", out_path),
        stage="视频已保存",
        percent=100,
        speed="", eta="",
    )
    append_log(job_id, f"本地文件：{out_path.resolve()}")
    return out_path


def _probe_hls_duration(m3u8_url: str, referer: str) -> float:
    """用 ffprobe 探测流总时长（秒），用于直连下载时计算真实进度。失败返回 0。"""
    cmd = ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
           "-of", "default=nw=1:nk=1"]
    if referer:
        cmd += ["-headers", f"Referer: {referer}\r\n"]
    cmd.append(m3u8_url)
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
        return float(out)
    except Exception:  # noqa: BLE001
        return 0.0


def _ffmpeg_hls_download_direct(job_id: str, m3u8_url: str, out_path: Path,
                                referer: str = "") -> Path:
    """ffmpeg 直连下载 m3u8（无法解析分片列表时的回退）。用 ffprobe 时长驱动真实进度。"""
    headers = f"User-Agent: {DEFAULT_HTTP_HEADERS['User-Agent']}\r\n"
    if referer:
        headers += f"Referer: {referer}\r\n"
    cmd = [
        "ffmpeg", "-nostdin", "-y",
        "-reconnect", "1",
        "-reconnect_streamed", "1",
        "-reconnect_delay_max", "15",
        "-headers", headers,
        "-i", m3u8_url,
        "-c", "copy",
        "-bsf:a", "aac_adtstoasc",
        "-movflags", "+faststart",
        str(out_path),
    ]

    total_dur = _probe_hls_duration(m3u8_url, referer)
    update_job(job_id, stage="ffmpeg 下载中（CDN 可能较慢）", percent=10)
    append_log(job_id, "使用 ffmpeg 直连下载加密 m3u8 流（CDN 较慢请耐心等待）")

    process = subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        start_new_session=True,
    )

    time_re = re.compile(rb"time=(\d+):(\d+):(\d+)")
    last_update = time.time()
    buf = b""
    cancel = get_job_cancel_flag(job_id)

    while True:
        if cancel.is_set():
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise CancelJobException("任务已被用户取消")
        chunk = process.stderr.read(512)  # type: ignore[union-attr]
        if not chunk:
            break
        buf += chunk
        # ffmpeg 用 \r 分隔进度行
        parts = buf.split(b"\r")
        buf = parts[-1]
        for part in parts[:-1]:
            m = time_re.search(part)
            if m and time.time() - last_update > 3:
                cur = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
                if total_dur > 0:
                    pct = min(98, 10 + int(88 * cur / total_dur))
                    update_job(job_id, stage=f"ffmpeg 下载中 {cur // 60}:{cur % 60:02d}", percent=pct)
                else:
                    update_job(job_id, stage=f"ffmpeg 下载中 {cur // 60}:{cur % 60:02d}")
                last_update = time.time()

    process.wait()
    if process.returncode != 0 or not out_path.exists() or out_path.stat().st_size < 1024:
        out_path.unlink(missing_ok=True)
        raise RuntimeError("ffmpeg 下载 m3u8 流失败，可能是 CDN 不稳定或链接已失效")

    update_job(
        job_id,
        videoPath=str(out_path.resolve()),
        videoUrl=artifact_url("downloads", out_path),
        stage="视频已保存",
        percent=100,
        speed="", eta="",
    )
    append_log(job_id, f"本地文件：{out_path.resolve()}")
    return out_path


def download_magnet(job_id: str, payload: dict[str, Any]) -> Path:
    """通过 aria2c 下载磁力链接。"""
    magnet_uri = payload["url"]
    output_dir = Path(str(payload.get("downloadDir") or DOWNLOAD_DIR)).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    aria2_bin = os.environ.get("ARIA2C_BIN") or shutil.which("aria2c")
    if not aria2_bin:
        for candidate in ("/opt/homebrew/bin/aria2c", "/usr/local/bin/aria2c"):
            if Path(candidate).exists():
                aria2_bin = candidate
                break
    if not aria2_bin or not Path(aria2_bin).exists():
        raise RuntimeError("缺少 aria2c：macOS 请运行 brew install aria2")

    update_job(job_id, status="running", stage="解析磁力链接", percent=3)
    append_log(job_id, "开始解析磁力链接")
    started_at = time.time()

    cmd = [
        aria2_bin,
        "--dir", str(output_dir.resolve()),
        "--seed-time=0",
        "--file-allocation=none",
        "--console-log-level=notice",
        "--show-console-readout=true",
        "--summary-interval=0",
        "--bt-stop-timeout=60",
        "--bt-max-peers=128",
        "--bt-enable-lpd=true",
        "--enable-dht=true",
        "--enable-peer-exchange=true",
        "--dht-entry-point=dht.transmissionbt.com:6881",
        magnet_uri,
    ]

    process = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    # aria2c 进度输出格式: [#1 1.2MiB/1.5GiB(0%) CN:1 SD:5 DL:3.2MiB ETA:7m30s]
    progress_re = re.compile(r"\((\d+)%\)")
    size_re = re.compile(r"(\d+\.?\d*[KMG]iB)/(\d+\.?\d*[KMG]iB)")
    speed_re = re.compile(r"DL:(\d+\.?\d*[KMG]iB/s)")

    try:
        assert process.stderr is not None
        for line in process.stderr:
            line = line.strip()
            if not line:
                continue

            pct_match = progress_re.search(line)
            size_match = size_re.search(line)
            speed_match = speed_re.search(line)

            if "Download complete" in line or "下载完成" in line:
                update_job(job_id, stage="下载完成", percent=95, speed="", eta="")
                append_log(job_id, "aria2c 下载完成")

            if pct_match:
                percent = min(90, float(pct_match.group(1)))
                suffix = " (种子)" if "Seeding" not in line else " (做种中)"

                updates: dict[str, Any] = {"stage": f"下载中{suffix}", "percent": percent}
                if speed_match:
                    updates["speed"] = speed_match.group(1)
                if size_match:
                    updates["eta"] = ""
                update_job(job_id, **updates)
    finally:
        returncode = process.wait()
        if returncode != 0:
            aria2_errors = {
                1: "未知错误",
                2: "超时",
                3: "资源未找到",
                4: "资源未找到 (见于特定文件)",
                5: "下载速度过慢",
                6: "网络问题",
                7: "资源未完成 — 可能缺少种子/节点，或链接已失效",
                8: "远程服务器不支持断点续传",
                9: "磁盘空间不足",
                10: "块长度不一致",
                11: "同文件已下载",
                12: "种子文件解析错误",
                13: "文件校验失败",
                14: "磁盘写入错误",
                15: "用户中断",
            }
            detail = aria2_errors.get(returncode, f"退出码 {returncode}")
            hint = ""
            magnet_lower = (magnet_uri or "").lower()
            if returncode == 7 and any(tag in magnet_lower for tag in ("dytt", "电影天堂", "dy-tt", "dytt8899")):
                hint = "。电影天堂的磁力链接通常没有活跃做种者，建议改用播放页链接（如 https://m.dy-tt.com.cn/v/...），工具会自动抓取页面内的 m3u8 直链下载"
            raise RuntimeError(f"aria2c {detail}。可尝试换一个磁力链接或种子。{hint}")

    path = choose_recent_file(started_at, output_dir)
    update_job(
        job_id,
        videoPath=str(path.resolve()),
        videoUrl=artifact_url("downloads", path),
        stage="视频已保存",
        percent=100,
        speed="",
        eta="",
    )
    append_log(job_id, f"本地文件：{path.resolve()}")
    return path


def download_video(job_id: str, payload: dict[str, Any]) -> Path:
    # 不再无条件清除代理——被墙的站点需要代理才能访问

    # 磁力链接单独处理
    url = payload["url"]
    if url.startswith("magnet:"):
        return download_magnet(job_id, payload)

    require_download_dependencies()
    from yt_dlp import YoutubeDL

    # 尝试 yt-dlp 解析；不支持时抓取页面提取直链
    try:
        return _ytdlp_download(job_id, payload)
    except Exception as exc:
        error_msg = str(exc)
        # 代理错误、404、不支持 URL 都触发页面抓取 fallback
        # 412 已在 _ytdlp_download 中处理并提示 Cookie，不再 fallback
        fallback_keywords = [
            "Unsupported URL", "unsupported",
            "HTTP Error 404",
            "Unable to connect to proxy", "ProxyError", "proxy",
        ]
        if not any(kw in error_msg for kw in fallback_keywords):
            raise
        append_log(job_id, "此页面不在 yt-dlp 支持列表，从页面中抓取视频直链…")
        direct_url, page_title = scrape_page_video_info(url, job_id=job_id)
        if not direct_url:
            raise RuntimeError(f"页面未找到可直接下载的视频地址：{error_msg}")
        if page_title:
            append_log(job_id, f"已抓取视频直链，标题：{page_title}")
            update_job(job_id, title=page_title)
        else:
            append_log(job_id, f"已抓取到视频直链")
        # m3u8 流直接用 ffmpeg 下载，规避 AES-CBC 分片解密填充问题
        if ".m3u8" in direct_url.lower():
            output_dir = Path(str(payload.get("downloadDir") or DOWNLOAD_DIR)).expanduser()
            return _ffmpeg_hls_download(job_id, direct_url, output_dir,
                                        title=page_title, referer=url)
        # 非 m3u8 直链走 yt-dlp
        scraped_payload = {**payload, "url": direct_url}
        if page_title:
            scraped_payload["title"] = page_title
        return _ytdlp_download(job_id, scraped_payload)


def extract_audio_after_download(job_id: str, source_path: Path, payload: dict[str, Any]) -> Path:
    """下载完成后提取音频；按需删除原视频。返回最终音频路径（未启用则原样返回）。

    - extractAudio 关闭：直接返回原文件。
    - keepVideo=False：删除视频，仅留音频（配合 _ytdlp_download 的 bestaudio，多数情况下本就只下了音频流）。
    - keepVideo=True：视频与音频都保留。
    """
    if not payload.get("extractAudio") or not source_path.name or not source_path.exists():
        return source_path
    fmt = str(payload.get("audioFormat") or "mp3").lower()
    if fmt not in AUDIO_EXPORT_FORMATS:
        fmt = "mp3"
    keep_video = bool(payload.get("keepVideo"))
    out_dir = source_path.parent
    src_is_video = source_path.suffix.lower() in VIDEO_SUFFIXES

    update_job(job_id, stage="提取音频中", percent=90)
    append_log(job_id, f"提取音频（{fmt}）…")

    if source_path.suffix.lower() == f".{fmt}":
        audio_path = source_path  # bestaudio 已是目标格式，无需转码
    else:
        audio_path = unique_file_path(out_dir, f"{source_path.stem}.{fmt}")
        codec = ["-c:a", "libmp3lame", "-q:a", "2"] if fmt == "mp3" else ["-c:a", "aac", "-b:a", "192k"]
        run_cancellable_subprocess(
            job_id,
            ["ffmpeg", "-nostdin", "-y", "-i", str(source_path), "-vn", *codec, str(audio_path)],
            timeout=1800,
            error_prefix="提取音频",
        )

    # 删除原文件：视频(且未勾保留) 或 转码后多余的中间音频流
    if audio_path != source_path and not (src_is_video and keep_video):
        source_path.unlink(missing_ok=True)

    kind = artifact_kind_for_path(audio_path)
    changes: dict[str, Any] = {
        "audioPath": str(audio_path.resolve()),
        "audioUrl": artifact_url(kind, audio_path),
    }
    if src_is_video and not keep_video:
        changes["videoPath"] = ""
        changes["videoUrl"] = ""
        append_log(job_id, f"已删除原视频，仅保留音频：{audio_path.name}")
    else:
        append_log(job_id, f"音频已保存：{audio_path.name}")
    update_job(job_id, **changes)
    return audio_path


def _ytdlp_download(job_id: str, payload: dict[str, Any]) -> Path:
    """核心 yt-dlp 下载逻辑。"""
    from yt_dlp import YoutubeDL

    ensure_dirs()
    output_dir = Path(str(payload.get("downloadDir") or DOWNLOAD_DIR)).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    quality = payload.get("quality") or "best"
    cookie_browser = payload.get("cookiesBrowser") or "none"
    if quality not in QUALITY_FORMATS:
        raise ValueError("不支持的清晰度选项")
    if cookie_browser not in COOKIE_BROWSERS:
        raise ValueError("不支持的浏览器 Cookie 选项")
    # B 站链接未选 Cookie 时自动改用 Chrome（避免 412）
    resolved_browser = effective_cookie_browser(str(payload.get("url") or ""), cookie_browser)
    if resolved_browser != cookie_browser:
        append_log(job_id, f"检测到 B 站链接且未选 Cookie，自动改用 {resolved_browser} 浏览器 Cookie")
        cookie_browser = resolved_browser

    update_job(job_id, status="running", stage="解析视频", percent=3)
    append_log(job_id, "开始解析网络视频")
    started_at = time.time()
    output_template = "%(title).160B.%(ext)s"
    try:
        batch_index = int(payload.get("batchIndex") or 0)
    except (TypeError, ValueError):
        batch_index = 0
    if batch_index:
        output_template = f"{batch_index:02d} - %(title).140B.%(ext)s"
    options: dict[str, Any] = {
        "format": QUALITY_FORMATS[quality],
        "outtmpl": str(output_dir / output_template),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "retries": 3,
        "fragment_retries": 10,
        "quiet": True,
        "no_warnings": False,
        "windowsfilenames": True,
        "logger": JobLogger(job_id),
        "progress_hooks": [progress_hook(job_id, bool(payload.get("transcribe")))],
        "http_headers": dict(DEFAULT_HTTP_HEADERS),
        # HLS/m3u8 并发下载分片
        "concurrent_fragment_downloads": 16,
        # 分片反复失败时直接报错，不产出残缺文件
        "abort_on_unavailable_fragments": True,
        # 连接超时与读取超时，避免弱 CDN 卡死
        "socket_timeout": 30,
    }
    # B 站直连、不走代理：避免继承环境里残留的代理变量（如已关闭的 127.0.0.1:xxxxx）
    # 导致 "Unable to connect to proxy"。非 B 站则保留默认（可走系统代理，便于 YouTube 等）。
    if is_bilibili_url(str(payload.get("url") or "")):
        options["proxy"] = ""
    # 仅提取音频且不保留视频时，只下载音频流（更快更小，无需下整段视频）
    audio_only = bool(payload.get("extractAudio")) and not payload.get("keepVideo") and not payload.get("transcribe")
    if audio_only:
        options["format"] = "bestaudio/best"
    if cookie_browser != "none":
        options["cookiesfrombrowser"] = (cookie_browser,)
        append_log(job_id, f"尝试读取 {cookie_browser} 浏览器 Cookie")

    found_path: Path | None = None
    _ok_suffix = {".mp4", ".mkv", ".webm", ".mov"} | (AUDIO_SUFFIXES if audio_only else set())

    def postprocessor_hook(data: dict[str, Any]) -> None:
        nonlocal found_path
        if data.get("status") == "finished":
            fp = data.get("info_dict", {}).get("filepath") or data.get("filepath")
            if fp:
                candidate = Path(fp)
                if candidate.exists() and candidate.suffix.lower() in _ok_suffix:
                    found_path = candidate

    options["postprocessor_hooks"] = [postprocessor_hook]

    # 下载重试：分片丢失时整体重试（最多 3 次），避免产出残缺文件
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            with YoutubeDL(options) as ydl:
                info = ydl.extract_info(payload["url"], download=True)
                title = info.get("title") or ""
                if title:
                    update_job(job_id, title=title)
                # Try to resolve output path from yt-dlp info (handles post-merge name)
                if found_path is None:
                    for rd in (info.get("requested_downloads") or []):
                        fp = rd.get("filepath")
                        if fp and Path(fp).exists():
                            found_path = Path(fp)
                            break
                if found_path is None:
                    # Fallback: prepare_filename gives pre-merge name; try .mp4 variant
                    try:
                        raw = Path(ydl.prepare_filename(info))
                        for candidate in [raw.with_suffix(".mp4"), raw]:
                            if candidate.exists():
                                found_path = candidate
                                break
                    except Exception:
                        pass
            break  # 成功，跳出重试循环
        except Exception as exc:
            last_error = exc
            err_msg = str(exc)
            # 412 是反爬/鉴权问题，重试无意义，直接报错并提示用 Cookie
            if "412" in err_msg:
                cookie_hint = "（当前未使用浏览器 Cookie）" if cookie_browser == "none" else ""
                raise RuntimeError(
                    f"服务器返回 412 Precondition Failed{cookie_hint}。"
                    "请在页面上选择浏览器 Cookie（如 Chrome / Safari），"
                    "确保该浏览器已登录对应网站后重试。"
                ) from exc
            # 不支持的 URL / 404 / 代理错误是永久性失败，重试必然再挂——立即抛出，
            # 让 download_video 尽快进入页面抓取 fallback，省掉最多 2 分钟的无谓等待。
            if any(kw in err_msg for kw in (
                "Unsupported URL", "unsupported", "HTTP Error 404",
                "Unable to connect to proxy", "ProxyError", "proxy",
            )):
                raise
            if attempt < 3:
                append_log(job_id, f"下载中断（第 {attempt}/3 次），60 秒后重试…")
                time.sleep(60)
            else:
                raise last_error  # type: ignore[misc]

    path = strip_bilibili_id_suffix(found_path or choose_recent_file(started_at, output_dir))
    # 如果是从页面抓取的 m3u8 流，文件名通常是 "index.mp4"，用页面标题重命名
    scraped_title = str(payload.get("title") or "").strip()
    if scraped_title and path.stem.lower() in {"index", "playlist", "stream", "master"}:
        safe = re.sub(r"[^\w\s\-_.]", "_", scraped_title).strip(" ._")[:120] or "视频"
        target = unique_file_path(output_dir, f"{safe}{path.suffix}")
        path = path.rename(target)
        append_log(job_id, f"已按页面标题重命名：{target.name}")
    update_job(
        job_id,
        videoPath=str(path.resolve()),
        videoUrl=artifact_url("downloads", path),
        stage="视频已保存",
        percent=82 if payload.get("transcribe") else 100,
        speed="",
        eta="",
    )
    append_log(job_id, f"本地文件：{path.resolve()}")
    return path


def format_timestamp(seconds: float, separator: str = ",") -> str:
    milliseconds = int(round((seconds - int(seconds)) * 1000))
    whole = int(seconds)
    hours = whole // 3600
    minutes = (whole % 3600) // 60
    secs = whole % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{milliseconds:03d}"


def to_simplified(text: str) -> str:
    """Convert Traditional Chinese to Simplified Chinese when zhconv is available."""
    if not module_exists("zhconv"):
        return text
    import zhconv
    return zhconv.convert(text, "zh-hans")


# macOS 内置中文字体候选列表（按优先级）
_CHINESE_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]


def speaker_label(speaker: int) -> str:
    """说话人整型索引 → 显示标签（说话人1、说话人2 …）。"""
    return f"说话人{speaker + 1}："


def assign_speakers(segments: list[dict[str, Any]], timeline: list[tuple[float, float, int]]) -> None:
    """根据分离时间轴给每个转写段就地标注 speaker（按重叠时长最大者；无重叠取最近）。

    timeline 为空时直接返回——不写入 speaker 键，下游保持旧行为。
    """
    if not timeline:
        return
    for seg in segments:
        s0 = float(seg.get("start", 0.0))
        e0 = float(seg.get("end", 0.0))
        best_spk = None
        best_overlap = 0.0
        nearest_spk = None
        nearest_dist = float("inf")
        mid = (s0 + e0) / 2.0
        for b, e, spk in timeline:
            overlap = min(e0, e) - max(s0, b)
            if overlap > best_overlap:
                best_overlap = overlap
                best_spk = spk
            dist = abs(((b + e) / 2.0) - mid)
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_spk = spk
        seg["speaker"] = best_spk if best_spk is not None else (nearest_spk if nearest_spk is not None else 0)


def segments_to_paragraphs(segments: list[dict[str, Any]], gap: float = 3.0) -> list[str]:
    """把 segments 按静音间隔分组为段落，每段内各句独占一行。

    若 segments 带有 speaker（说话人分离已启用），则在说话人切换处也断段，
    并在每段段首加上"说话人N："标签。
    """
    has_speaker = any("speaker" in s for s in segments)
    groups: list[tuple[int | None, list[str]]] = []
    current: list[str] = []
    current_speaker: int | None = None
    for i, seg in enumerate(segments):
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        spk = seg.get("speaker") if has_speaker else None
        if not current:
            current_speaker = spk
        current.append(text)
        next_gap = 0.0
        if i + 1 < len(segments):
            next_gap = float(segments[i + 1].get("start", 0)) - float(seg.get("end", 0))
        speaker_changes = (
            has_speaker and i + 1 < len(segments) and segments[i + 1].get("speaker") != spk
        )
        if next_gap > gap or speaker_changes or i + 1 == len(segments):
            if current:
                groups.append((current_speaker, current))
            current = []
            current_speaker = None
    if current:
        groups.append((current_speaker, current))

    paragraphs: list[str] = []
    for spk, lines in groups:
        body = "\n".join(lines)
        if has_speaker and spk is not None:
            body = speaker_label(spk) + body
        paragraphs.append(body)
    return paragraphs


def _write_docx(path: Path, title: str, paragraphs: list[str],
                font_name: str = "Songti SC", body_pt: float = 12.0) -> None:
    from docx import Document  # type: ignore[import-untyped]
    from docx.shared import Pt  # type: ignore[import-untyped]
    from docx.enum.text import WD_LINE_SPACING  # type: ignore[import-untyped]
    from docx.enum.text import WD_ALIGN_PARAGRAPH  # type: ignore[import-untyped]
    from docx.oxml.ns import qn  # type: ignore[import-untyped]

    FONT = font_name or "Songti SC"  # 正文/标题字体
    title_pt = body_pt + 2  # 标题比正文大一号

    def _apply_font(run: Any, font_name: str) -> None:
        """同时设置拉丁字符(w:ascii/hAnsi)和中日韩字符(w:eastAsia)字体。"""
        run.font.name = font_name
        rPr = run._r.get_or_add_rPr()
        rFonts = rPr.get_or_add_rFonts()
        rFonts.set(qn("w:eastAsia"), font_name)

    doc = Document()

    # 标题：四号(14pt)，宋体-简，加粗，居中，段前段后0，单倍行距
    h = doc.add_paragraph()
    run = h.add_run(title)
    run.bold = True
    _apply_font(run, FONT)
    run.font.size = Pt(title_pt)
    fmt = h.paragraph_format
    fmt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(0)
    fmt.line_spacing_rule = WD_LINE_SPACING.SINGLE

    # 正文：小四(12pt)，宋体-简，段前段后0，单倍行距
    for para_text in paragraphs:
        p = doc.add_paragraph()
        run = p.add_run(para_text)
        _apply_font(run, FONT)
        run.font.size = Pt(body_pt)
        fmt = p.paragraph_format
        fmt.space_before = Pt(0)
        fmt.space_after = Pt(0)
        fmt.line_spacing_rule = WD_LINE_SPACING.SINGLE

    doc.save(str(path))


def _write_pdf(path: Path, title: str, paragraphs: list[str]) -> None:
    from reportlab.lib.pagesizes import A4  # type: ignore[import-untyped]
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle  # type: ignore[import-untyped]
    from reportlab.lib.units import cm  # type: ignore[import-untyped]
    from reportlab.platypus import SimpleDocTemplate, Paragraph  # type: ignore[import-untyped]
    from reportlab.pdfbase import pdfmetrics  # type: ignore[import-untyped]
    from reportlab.pdfbase.ttfonts import TTFont  # type: ignore[import-untyped]

    # 在 TTC 字体集合中按名字找到目标 subfont index
    _TTC_WANT = {
        "body":  ("STSongti-SC-Light", "STSong"),       # 细体/常规，用于正文
        "title": ("STSongti-SC-Bold",  "STSongti-SC-Light", "STSong"),  # 粗体用于标题
    }

    def _register_ttc(reg_name: str, ttc_path: str, wants: tuple[str, ...]) -> str:
        """从 TTC 按名字优先顺序注册 subfont，返回已注册的 font_name。"""
        try:
            pdfmetrics.getFont(reg_name)
            return reg_name
        except KeyError:
            pass
        chosen_idx = 0
        for i in range(20):
            try:
                face = TTFont("__probe_%s_%d" % (reg_name, i), ttc_path, subfontIndex=i).face
                fname = face.name.decode("ascii", "ignore") if isinstance(face.name, bytes) else str(face.name)
                if fname in wants:  # 精确匹配，避免 "STSong" 命中 "STSongti-*"
                    chosen_idx = i
                    break
            except Exception:
                break
        pdfmetrics.registerFont(TTFont(reg_name, ttc_path, subfontIndex=chosen_idx))
        return reg_name

    font_path = next((p for p in _CHINESE_FONT_CANDIDATES if Path(p).is_file()), None)
    if font_path is None:
        raise RuntimeError("未找到可用中文字体，无法生成 PDF")

    if font_path.endswith(".ttc"):
        body_font  = _register_ttc("SongtiBody",  font_path, _TTC_WANT["body"])
        title_font = _register_ttc("SongtiTitle", font_path, _TTC_WANT["title"])
    else:
        name = Path(font_path).stem.replace(" ", "")
        try:
            pdfmetrics.getFont(name)
        except KeyError:
            pdfmetrics.registerFont(TTFont(name, font_path))
        body_font = title_font = name

    doc_tpl = SimpleDocTemplate(
        str(path), pagesize=A4,
        leftMargin=2.5 * cm, rightMargin=2.5 * cm,
        topMargin=2.5 * cm, bottomMargin=2.5 * cm,
    )
    styles = getSampleStyleSheet()
    # 标题：四号14pt，宋体-简粗体，居中，段前段后0
    title_style = ParagraphStyle(
        "ChTitle2", parent=styles["Normal"],
        fontName=title_font, fontSize=14, leading=17,
        spaceBefore=0, spaceAfter=0,
        alignment=1,  # 1 = TA_CENTER
    )
    # 正文：小四12pt，宋体-简细体，1.5倍行距
    body_style = ParagraphStyle(
        "ChBody2", parent=styles["Normal"],
        fontName=body_font, fontSize=12, leading=18,
        spaceBefore=0, spaceAfter=0,
    )
    story: list[Any] = [Paragraph(title, title_style)]
    for para in paragraphs:
        story.append(Paragraph(para, body_style))
    doc_tpl.build(story)


def write_transcripts(
    video_path: Path,
    segments: list[dict[str, Any]],
    title: str = "",
    output_dir: Path | None = None,
    output_formats: set[str] | None = None,
    force_plain: bool = False,
    docx_font: str = "Songti SC",
    docx_size: float = 12.0,
) -> tuple[Path, Path, Path, Path, Path, Path]:
    base_name = video_path.stem
    title = title or base_name
    target_dir = output_dir or TRANSCRIPT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    formats = output_formats or set(DEFAULT_OUTPUT_FORMATS)

    txt_path   = target_dir / f"{base_name}.txt"
    srt_path   = target_dir / f"{base_name}.srt"
    plain_path = target_dir / f"{base_name}_plain.txt"
    md_path    = target_dir / f"{base_name}.md"
    docx_path  = target_dir / f"{base_name}.docx"
    pdf_path   = target_dir / f"{base_name}.pdf"
    counter = 2

    def _wanted_paths() -> list[Path]:
        paths: list[Path] = []
        if "timestamp" in formats:
            paths.append(txt_path)
        if "srt" in formats:
            paths.append(srt_path)
        if "plain" in formats or force_plain:
            paths.append(plain_path)
        if "md" in formats:
            paths.append(md_path)
        if "docx" in formats:
            paths.append(docx_path)
        if "pdf" in formats:
            paths.append(pdf_path)
        return paths

    def _any_exists() -> bool:
        return any(p.exists() for p in _wanted_paths())

    while _any_exists():
        txt_path   = target_dir / f"{base_name}-{counter}.txt"
        srt_path   = target_dir / f"{base_name}-{counter}.srt"
        plain_path = target_dir / f"{base_name}-{counter}_plain.txt"
        md_path    = target_dir / f"{base_name}-{counter}.md"
        docx_path  = target_dir / f"{base_name}-{counter}.docx"
        pdf_path   = target_dir / f"{base_name}-{counter}.pdf"
        counter += 1

    if "timestamp" in formats:
        with txt_path.open("w", encoding="utf-8") as txt_file:
            for item in segments:
                text = str(item["text"]).strip()
                if text:
                    start = format_timestamp(float(item["start"]), separator=".")
                    prefix = speaker_label(int(item["speaker"])) if "speaker" in item else ""
                    txt_file.write(f"[{start}] {prefix}{text}\n")
    else:
        txt_path = Path("")

    if "srt" in formats:
        with srt_path.open("w", encoding="utf-8") as srt_file:
            for index, item in enumerate(segments, start=1):
                text = str(item["text"]).strip()
                if not text:
                    continue
                start = format_timestamp(float(item["start"]))
                end = format_timestamp(float(item["end"]))
                prefix = speaker_label(int(item["speaker"])) if "speaker" in item else ""
                srt_file.write(f"{index}\n{start} --> {end}\n{prefix}{text}\n\n")
    else:
        srt_path = Path("")

    paragraphs = segments_to_paragraphs(segments)
    joined = "\n\n".join(paragraphs)

    if "plain" in formats or force_plain:
        with plain_path.open("w", encoding="utf-8") as f:
            f.write(joined)
    else:
        plain_path = Path("")

    if "md" in formats:
        with md_path.open("w", encoding="utf-8") as f:
            f.write(f"# {title}\n\n{joined}\n")
    else:
        md_path = Path("")

    if "docx" in formats:
        try:
            _write_docx(docx_path, title, paragraphs, font_name=docx_font, body_pt=docx_size)
        except Exception:
            docx_path = Path("")
    else:
        docx_path = Path("")

    if "pdf" in formats:
        try:
            _write_pdf(pdf_path, title, paragraphs)
        except Exception:
            pdf_path = Path("")
    else:
        pdf_path = Path("")

    return txt_path, srt_path, plain_path, md_path, docx_path, pdf_path


def transcribe_video(job_id: str, video_path: Path, payload: dict[str, Any]) -> tuple[Path, Path]:
    require_transcribe_dependencies()
    ensure_dirs()
    model_size = payload.get("modelSize") or "small"
    language = payload.get("language") or ""
    output_formats = parse_output_formats(payload.get("outputFormats"))
    if model_size not in MODEL_SIZES:
        raise ValueError("不支持的转写模型")
    if language not in LANGUAGES:
        raise ValueError("不支持的语言选项")

    update_job(job_id, status="running", stage="加载转写模型", percent=84)
    append_log(job_id, f"加载 Whisper 模型：{model_size}")

    segments: list[dict[str, Any]] = []
    completed = False
    engine = whisper_engine()

    # ── 本地分块 ASR：SenseVoice(默认,快) 或 Qwen3-ASR(更准,慢)。两者共用 VAD 切块 ──
    asr_engine = str(payload.get("asrEngine") or DEFAULT_ASR_ENGINE)
    asr_context = asr_context_of(payload.get("asrContext"))
    use_qwen = asr_engine == "qwen3" and qwen_asr_ready()
    if not completed and (use_qwen or (engine in {"sensevoice", "auto"} and sense_voice_ready())):
        try:
            import numpy as np  # type: ignore
            import wave

            sv_language = language or "zh"  # 显式指定语言（Qwen 锁定语言可抑制幻觉）
            recognizer = None
            if use_qwen:
                append_log(job_id, f"引擎：Qwen3-ASR（更准，较慢）  模型：{QWEN_ASR_MODEL_DIR.name}")
                update_job(job_id, stage="加载 Qwen3-ASR 模型", percent=86)
                get_qwen_asr()  # 预加载（首次较慢）
                if sense_voice_ready():  # 备用：Qwen 某段幻觉时兜底
                    recognizer = get_sensevoice_recognizer(sv_language)
            else:
                append_log(job_id, f"引擎：sherpa-onnx SenseVoice  模型：{SENSE_VOICE_MODEL_DIR}")
                recognizer = get_sensevoice_recognizer(sv_language)
            update_job(job_id, stage="转写中", percent=87)

            # sherpa-onnx 接受 16kHz 单声道 PCM，用 ffmpeg 先转换
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
                tmp_wav_path = tmp_wav.name
            try:
                run_cancellable_subprocess(
                    job_id,
                    ["ffmpeg", "-nostdin", "-y", "-i", str(video_path),
                     "-ar", "16000", "-ac", "1", "-f", "wav", tmp_wav_path],
                    timeout=600,
                    error_prefix="音频抽取",
                )
                with wave.open(tmp_wav_path, "rb") as wf:
                    num_samples = wf.getnframes()
                    audio_int16 = np.frombuffer(wf.readframes(num_samples), dtype=np.int16)
                audio_float32 = audio_int16.astype(np.float32) / 32768.0

                sample_rate = 16000
                total_samples = len(audio_float32)

                # VAD 分段：检测语音区间，精确切割；不可用时回退 30 秒均切
                if vad_available():
                    append_log(job_id, "使用 Silero VAD 检测语音段落")
                    update_job(job_id, stage="VAD 语音检测中", percent=88)
                    speech_regions = _vad_segment_audio(audio_float32, sample_rate)
                    append_log(job_id, f"VAD 检测到 {len(speech_regions)} 个语音段落")
                else:
                    append_log(job_id, "VAD 模型不可用，使用 30 秒均匀分段")
                    chunk_len = sample_rate * 30
                    speech_regions = []
                    off = 0
                    while off < total_samples:
                        end = min(off + chunk_len, total_samples)
                        speech_regions.append((off / sample_rate, end / sample_rate))
                        off = end

                # 说话人分离（可选）：先得到时间轴，再把每个 VAD 段按说话人轮次细分，
                # 使每个识别片段只含一个说话人，标签更准（关闭时按整段识别，行为同旧版）
                asr_units: list[tuple[float, float, int | None]] = []
                if payload.get("diarize"):
                    num_speakers = bounded_int(payload.get("numSpeakers"), 0, 0, MAX_SPEAKERS)
                    timeline = diarize_samples(job_id, audio_float32, num_speakers)
                    if timeline:
                        for seg_start, seg_end in speech_regions:
                            asr_units.extend(split_region_by_speaker(seg_start, seg_end, timeline))
                        append_log(job_id, f"按说话人切分后共 {len(asr_units)} 个识别片段")
                if not asr_units:
                    asr_units = [(s, e, None) for s, e in speech_regions]

                update_job(job_id, stage="转写中", percent=90)
                index = 0
                qwen_fallbacks = 0  # Qwen 幻觉段用 SenseVoice 兜底的次数
                prev_end = -1.0  # 上一段的结束时间，用于判断是否为真实语音起点
                for seg_start, seg_end, spk in asr_units:
                    with JOB_CANCEL_LOCK:
                        flag = JOB_CANCEL_FLAGS.get(job_id)
                    if flag and flag.is_set():
                        raise CancelJobException("任务已被用户取消")
                    # 仅在"真实语音起点"（前面有静音间隔，含视频开头）给左侧留余量，
                    # 避免 VAD 起点滞后把首字截掉（如"同样是千亿"→"0亿"）。
                    # 被限长切开的连续子段之间不留，否则会重复识别边界文字。
                    is_onset = seg_start - prev_end > 0.3
                    prev_end = seg_end
                    pad_l = int(0.5 * sample_rate) if is_onset else 0
                    s_idx = max(0, int(seg_start * sample_rate) - pad_l)
                    e_idx = min(int(seg_end * sample_rate), total_samples)
                    chunk_audio = audio_float32[s_idx:e_idx]
                    if len(chunk_audio) < sample_rate * 0.1:
                        continue
                    if use_qwen:
                        qwen_failed = False
                        try:
                            text = qwen_transcribe_chunk(chunk_audio, sv_language, asr_context)
                            text = chinese_number_itn(text)  # Qwen 无内置 ITN，数字口语→阿拉伯，对齐 SenseVoice
                        except Exception:
                            text, qwen_failed = "", True
                        # 兜底：Qwen 崩溃或该段疑似幻觉时，改用 SenseVoice 识别这一段
                        if recognizer is not None and (qwen_failed or asr_text_is_garbage(text, sv_language)):
                            stream = recognizer.create_stream()
                            stream.accept_waveform(sample_rate, chunk_audio)
                            with ASR_INFERENCE_LOCK:
                                recognizer.decode_stream(stream)
                            text = stream.result.text.strip()
                            qwen_fallbacks += 1
                    else:
                        stream = recognizer.create_stream()
                        stream.accept_waveform(sample_rate, chunk_audio)
                        with ASR_INFERENCE_LOCK:
                            recognizer.decode_stream(stream)
                        text = stream.result.text.strip()
                    if text:
                        seg: dict[str, Any] = {"start": seg_start, "end": seg_end, "text": to_simplified(text)}
                        if spk is not None:
                            seg["speaker"] = spk
                        segments.append(seg)
                        index += 1
                        if index % 4 == 0:
                            update_job(job_id, stage=f"转写中：已识别 {index} 段", percent=min(97, 90 + index * 0.2))
                if use_qwen and qwen_fallbacks:
                    append_log(job_id, f"Qwen 有 {qwen_fallbacks} 段疑似幻觉，已用 SenseVoice 兜底")
                completed = True
            finally:
                Path(tmp_wav_path).unlink(missing_ok=True)
        except Exception as e:
            append_log(job_id, f"SenseVoice 失败（{e}），降级到 faster-whisper")
            segments = []

    if not completed and engine == "mlx" and module_exists("mlx_whisper"):
        # mlx-whisper 依赖远端模型仓库，默认不开启；显式设置 WHISPER_ENGINE=mlx 才会尝试
        try:
            import mlx_whisper  # type: ignore

            mlx_repo = MLX_MODEL_MAP.get(model_size, f"mlx-community/whisper-{model_size}")
            append_log(job_id, f"引擎：mlx-whisper  repo：{mlx_repo}")
            update_job(job_id, stage="转写中", percent=87)
            result = mlx_whisper.transcribe(
                str(video_path),
                path_or_hf_repo=mlx_repo,
                language=language or None,
                # 关闭前文条件，防止 "Thank you." 幻觉循环
                condition_on_previous_text=False,
                # 静音/噪音段不予转写
                no_speech_threshold=0.6,
            )
            for index, item in enumerate(result.get("segments", []), start=1):
                segments.append({"start": item["start"], "end": item["end"], "text": to_simplified(item["text"])})
                if index % 4 == 0:
                    update_job(job_id, stage=f"转写中：已识别 {index} 段", percent=min(97, 87 + index * 0.3))
            completed = True
        except Exception as e:
            append_log(job_id, f"mlx-whisper 失败（{e}），自动降级到 faster-whisper")
            segments = []
    elif not completed and engine == "mlx":
        append_log(job_id, "已请求 mlx-whisper，但当前环境未安装，自动降级到 faster-whisper")
    # 注：SenseVoice 成功后不再提示 mlx，避免误以为有多余步骤

    if not completed and module_exists("faster_whisper"):
        try:
            device = os.environ.get("WHISPER_DEVICE", "cpu")
            compute_type = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")
            append_log(job_id, f"引擎：faster-whisper  device={device}  compute={compute_type}")
            model = get_faster_whisper_model(model_size, device, compute_type)
            update_job(job_id, stage="转写中", percent=87)
            with ASR_INFERENCE_LOCK:
                stream, _info = model.transcribe(
                    str(video_path),
                    language=language or None,
                    vad_filter=True,
                    condition_on_previous_text=False,
                    no_speech_threshold=0.6,
                )
                for index, segment in enumerate(stream, start=1):
                    if index % 4 == 0:
                        with JOB_CANCEL_LOCK:
                            flag = JOB_CANCEL_FLAGS.get(job_id)
                        if flag and flag.is_set():
                            raise CancelJobException("任务已被用户取消")
                        update_job(job_id, stage=f"转写中：已识别 {index} 段", percent=min(97, 87 + index * 0.3))
                    segments.append({"start": segment.start, "end": segment.end, "text": to_simplified(segment.text)})
            completed = True
        except Exception as e:
            append_log(job_id, f"faster-whisper 失败（{e}），尝试 openai-whisper")
            segments = []

    if not completed and module_exists("whisper"):
        append_log(job_id, "引擎：openai-whisper")
        model = get_openai_whisper_model(model_size)
        update_job(job_id, stage="转写中", percent=87)
        with ASR_INFERENCE_LOCK:
            result = model.transcribe(
                str(video_path),
                language=language or None,
                verbose=False,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
            )
        for item in result.get("segments", []):
            segments.append({"start": item["start"], "end": item["end"], "text": to_simplified(item["text"])})
        completed = True

    if not completed:
        raise RuntimeError("没有可用的转写引擎：请安装 faster-whisper，或设置 WHISPER_ENGINE=mlx 后使用 mlx-whisper")

    # 过滤连续重复段（幻觉兜底）
    deduped: list[dict[str, Any]] = []
    for seg in segments:
        t = seg["text"].strip()
        if not t:
            continue
        if deduped and deduped[-1]["text"].strip() == t:
            continue
        deduped.append(seg)
    segments = deduped

    # 说话人分离（可选）：SenseVoice 分支已在识别时按说话人切分并打标；
    # 其它引擎（faster-whisper/openai）在此做后处理：整段分离 + 按重叠归属
    if payload.get("diarize") and segments and not any("speaker" in s for s in segments):
        num_speakers = bounded_int(payload.get("numSpeakers"), 0, 0, MAX_SPEAKERS)
        timeline = diarize_audio(job_id, video_path, num_speakers)
        assign_speakers(segments, timeline)  # timeline 为空则无操作

    with JOBS_LOCK:
        job_title = JOBS[job_id].get("title") or video_path.stem
    # 转写产物与视频文件放在同一目录（"和视频地址保持一致"）；显式指定 transcriptDir 时仍尊重之
    explicit_dir = str(payload.get("transcriptDir") or "").strip()
    default_transcript_dir = str(TRANSCRIPT_DIR.resolve())
    if explicit_dir and explicit_dir != default_transcript_dir:
        transcript_dir = Path(explicit_dir).expanduser()
    else:
        transcript_dir = video_path.parent
    force_plain = bool(payload.get("mergeTranscripts"))
    txt_path, srt_path, plain_path, md_path, docx_path, pdf_path = write_transcripts(
        video_path,
        segments,
        title=job_title,
        output_dir=transcript_dir,
        output_formats=output_formats,
        force_plain=force_plain,
        docx_font=docx_font_of(payload.get("docxFont")),
        docx_size=docx_size_pt_of(payload.get("docxFontSize")),
    )
    transcript_kind = artifact_kind_for_path(next((p for p in (txt_path, srt_path, plain_path, md_path, docx_path, pdf_path) if p.name), transcript_dir))
    update_job(
        job_id,
        transcriptPath=str(txt_path.resolve()) if txt_path.name else "",
        transcriptUrl=artifact_url(transcript_kind, txt_path) if txt_path.name else "",
        srtPath=str(srt_path.resolve()) if srt_path.name else "",
        srtUrl=artifact_url(transcript_kind, srt_path) if srt_path.name else "",
        plainPath=str(plain_path.resolve()) if plain_path.name else "",
        plainUrl=artifact_url(transcript_kind, plain_path) if plain_path.name and "plain" in output_formats else "",
        mdPath=str(md_path.resolve()) if md_path.name else "",
        mdUrl=artifact_url(transcript_kind, md_path) if md_path.name else "",
        docxPath=str(docx_path.resolve()) if docx_path.name else "",
        docxUrl=artifact_url(transcript_kind, docx_path) if docx_path.name else "",
        pdfPath=str(pdf_path.resolve()) if pdf_path.name else "",
        pdfUrl=artifact_url(transcript_kind, pdf_path) if pdf_path.name else "",
        stage="转写完成",
        percent=100,
    )
    if txt_path.name:
        append_log(job_id, f"转写文本：{txt_path.resolve()}")
    if srt_path.name:
        append_log(job_id, f"字幕文件：{srt_path.resolve()}")
    if plain_path.name and "plain" in output_formats:
        append_log(job_id, f"纯文本：{plain_path.resolve()}")
    if md_path.name:
        append_log(job_id, f"Markdown：{md_path.resolve()}")
    if docx_path.name:
        append_log(job_id, f"Word：{docx_path.resolve()}")
    if pdf_path.name:
        append_log(job_id, f"PDF：{pdf_path.resolve()}")

    # 可选：转写完成后删除视频（默认不删）
    if payload.get("deleteVideoAfterTranscribe") and video_path.exists() and video_path.suffix.lower() in VIDEO_SUFFIXES:
        try:
            video_path.unlink(missing_ok=True)
            update_job(job_id, videoPath="", videoUrl="")
            append_log(job_id, f"已按设置删除视频：{video_path.name}")
        except Exception as exc:
            append_log(job_id, f"删除视频失败（{exc}）")

    return txt_path, srt_path, plain_path


def run_job(job_id: str, payload: dict[str, Any]) -> None:
    flag = get_job_cancel_flag(job_id)
    try:
        if flag.is_set():
            raise CancelJobException("任务已被用户取消")
        video_path = download_video(job_id, payload)
        if payload.get("transcribe"):
            if flag.is_set():
                raise CancelJobException("任务已被用户取消")
            transcribe_video(job_id, video_path, payload)
        else:
            extract_audio_after_download(job_id, video_path, payload)
        update_job(job_id, status="done", stage="完成", percent=100)
    except CancelJobException:
        update_job(job_id, status="cancelled", stage="已取消", error="任务已被用户取消", percent=0, speed="", eta="")
        append_log(job_id, "任务已被用户取消")
    except Exception as exc:
        update_job(job_id, status="error", stage="失败", error=str(exc), percent=0, speed="", eta="")
        append_log(job_id, str(exc))
        append_log(job_id, traceback.format_exc().splitlines()[-1])
    finally:
        with JOB_CANCEL_LOCK:
            JOB_CANCEL_FLAGS.pop(job_id, None)


def mark_job_cancelled(job_id: str) -> None:
    update_job(job_id, status="cancelled", stage="已取消", error="任务已被用户取消", percent=0, speed="", eta="")
    append_log(job_id, "任务已被用户取消")


def mark_job_failed(job_id: str, exc: Exception) -> None:
    update_job(job_id, status="error", stage="失败", error=str(exc), percent=0, speed="", eta="")
    append_log(job_id, str(exc))
    trace = traceback.format_exc().strip()
    if trace and trace != "NoneType: None":
        append_log(job_id, trace.splitlines()[-1])


def clear_job_cancel_flag(job_id: str) -> None:
    with JOB_CANCEL_LOCK:
        JOB_CANCEL_FLAGS.pop(job_id, None)


def run_cancellable_subprocess(job_id: str, command: list[str], timeout: float, error_prefix: str) -> None:
    started_at = time.time()
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    def stop_process() -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    try:
        while process.poll() is None:
            flag = get_job_cancel_flag(job_id)
            if flag.is_set():
                stop_process()
                raise CancelJobException("任务已被用户取消")
            if time.time() - started_at > timeout:
                stop_process()
                raise RuntimeError(f"{error_prefix}超时")
            time.sleep(0.5)
        if process.returncode != 0:
            raise RuntimeError(f"{error_prefix}失败，退出码 {process.returncode}")
    finally:
        if process.poll() is None:
            stop_process()


def run_batch_download_phase(job_id: str, payload: dict[str, Any]) -> None:
    flag = get_job_cancel_flag(job_id)
    try:
        if flag.is_set():
            raise CancelJobException("任务已被用户取消")
        video_path = download_video(job_id, payload)
        if payload.get("transcribe"):
            update_job(job_id, status="running", stage="等待转写", percent=82, videoPath=str(video_path.resolve()))
        else:
            extract_audio_after_download(job_id, video_path, payload)
            update_job(job_id, status="done", stage="完成", percent=100)
            clear_job_cancel_flag(job_id)
    except CancelJobException:
        mark_job_cancelled(job_id)
        clear_job_cancel_flag(job_id)
    except Exception as exc:
        mark_job_failed(job_id, exc)
        clear_job_cancel_flag(job_id)


def run_batch_transcribe_phase(job_id: str, payload: dict[str, Any]) -> None:
    job = get_job(job_id)
    if not job or job.get("status") in {"error", "cancelled", "done"}:
        return
    video_path = Path(str(job.get("videoPath") or ""))
    if not video_path.exists():
        mark_job_failed(job_id, RuntimeError("转写前未找到已下载的视频文件"))
        clear_job_cancel_flag(job_id)
        return
    flag = get_job_cancel_flag(job_id)
    try:
        if flag.is_set():
            raise CancelJobException("任务已被用户取消")
        transcribe_video(job_id, video_path, payload)
        update_job(job_id, status="done", stage="完成", percent=100)
    except CancelJobException:
        mark_job_cancelled(job_id)
    except Exception as exc:
        mark_job_failed(job_id, exc)
    finally:
        clear_job_cancel_flag(job_id)


def normalized_payload(raw: dict[str, Any]) -> dict[str, Any]:
    if not raw.get("confirmRights"):
        raise ValueError("请先确认你拥有下载或转写该视频的授权")
    return {
        "url": validate_video_url(str(raw.get("url") or "")),
        "quality": str(raw.get("quality") or "best"),
        "transcribe": bool(raw.get("transcribe")),
        "cookiesBrowser": str(raw.get("cookiesBrowser") or "none"),
        "modelSize": str(raw.get("modelSize") or "small"),
        "asrEngine": asr_engine_of(raw.get("asrEngine")),
        "asrContext": asr_context_of(raw.get("asrContext")),
        "language": str(raw.get("language") or ""),
        "outputFormats": list(parse_output_formats(raw.get("outputFormats"))),
        "docxFont": docx_font_of(raw.get("docxFont")),
        "docxFontSize": str(raw.get("docxFontSize") or DEFAULT_DOCX_SIZE),
        "diarize": bool(raw.get("diarize")),
        "numSpeakers": bounded_int(raw.get("numSpeakers"), 0, 0, MAX_SPEAKERS),
        "deleteVideoAfterTranscribe": bool(raw.get("deleteVideoAfterTranscribe")),
        "extractAudio": bool(raw.get("extractAudio")),
        "audioFormat": str(raw.get("audioFormat") or "mp3") if str(raw.get("audioFormat") or "mp3") in AUDIO_EXPORT_FORMATS else "mp3",
        "keepVideo": bool(raw.get("keepVideo")),
    }


def start_job(raw: dict[str, Any]) -> dict[str, Any]:
    payload = normalized_payload(raw)
    job = create_job(payload)
    thread = threading.Thread(target=run_job, args=(job["id"], payload), daemon=True)
    thread.start()
    return job


def safe_filename_stem(value: str, fallback: str = "upload") -> str:
    stem = re.sub(r"[^\w\s\-_.]", "_", value or "").strip(" ._")[:120]
    return stem or fallback


def unique_file_path(directory: Path, filename: str) -> Path:
    stem = safe_filename_stem(Path(filename).stem, "upload")
    suffix = Path(filename).suffix.lower()
    candidate = directory / f"{stem}{suffix}"
    counter = 2
    while candidate.exists():
        candidate = directory / f"{stem}-{counter}{suffix}"
        counter += 1
    return candidate


def unique_directory_path(root: Path, name: str) -> Path:
    stem = safe_filename_stem(name, "批量任务")
    candidate = root / stem
    counter = 2
    while candidate.exists():
        candidate = root / f"{stem}-{counter}"
        counter += 1
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def open_path_in_system(path: Path) -> None:
    if not path.exists() or not path.is_dir():
        raise ValueError("批次文件夹不存在")
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif os.name == "nt":
        os.startfile(str(path))  # type: ignore[attr-defined]
    else:
        opener = shutil.which("xdg-open")
        if not opener:
            raise RuntimeError("当前系统不支持自动打开文件夹")
        subprocess.Popen([opener, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def open_batch_folder(batch_id: str) -> None:
    batch = get_batch(batch_id)
    if not batch:
        raise ValueError("批次不存在")
    output_dir = Path(str(batch.get("outputDir") or "")).expanduser().resolve()
    if not path_inside(output_dir, DOWNLOAD_DIR):
        raise ValueError("批次文件夹不在下载目录内")
    open_path_in_system(output_dir)


BILIBILI_BVID_RE = re.compile(r"\b(BV[0-9A-Za-z]{10,})\b")
VIDEO_SRC_RE = re.compile(
    r"""(?:url|src|videoUrl|videoSrc|source)["']\s*:\s*["'](https?://[^"']+\.(?:m3u8|mp4|flv|mkv|webm|ts)[^"']*)""",
    re.IGNORECASE,
)
VIDEO_SRC_ESCAPED_RE = re.compile(
    r"""(?:url|src|videoUrl|videoSrc|source)["']\s*:\s*["'](https?:\\/\\/[^"']+\.(?:m3u8|mp4|flv|mkv|webm|ts)[^"']*)""",
    re.IGNORECASE,
)
VIDEO_TAG_SRC_RE = re.compile(
    r"""<(?:video|source)\s[^>]*?src=["'](https?://[^"']+\.(?:m3u8|mp4|flv|mkv|webm|ts)[^"']*)""",
    re.IGNORECASE,
)
DEFAULT_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,zh-TW;q=0.8,en;q=0.7",
    "Referer": "https://www.bilibili.com/",
}
ARIA2C_BIN = os.environ.get("ARIA2C_BIN") or shutil.which("aria2c") or "aria2c"


def extract_bilibili_bvid(url: str) -> str:
    match = BILIBILI_BVID_RE.search(url)
    return match.group(1) if match else ""


def hostname_matches(hostname: str, root: str) -> bool:
    hostname = hostname.lower()
    return hostname == root or hostname.endswith(f".{root}")


def root_relative_url(source_url: str, raw_url: str) -> str:
    raw_url = str(raw_url or "").strip()
    if not raw_url:
        return ""
    if raw_url.startswith("//"):
        return f"https:{raw_url}"
    parsed = urlparse(raw_url)
    if parsed.scheme in {"http", "https"} and parsed.hostname:
        return raw_url
    if parsed.scheme or raw_url.startswith(("#", "javascript:", "mailto:")):
        return ""
    source = urlparse(source_url)
    if not source.hostname:
        return ""
    if raw_url.startswith("/") or "/" in raw_url or "?" in raw_url:
        scheme = source.scheme or "https"
        return urljoin(f"{scheme}://{source.netloc}/", raw_url)
    return ""


def is_youtube_radio_url(url: str) -> bool:
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if not (hostname_matches(host, "youtube.com") or hostname_matches(host, "youtu.be")):
        return False
    query = parse_qs(parsed.query)
    list_values = [str(value) for value in query.get("list", [])]
    return "start_radio" in query or any(value.upper().startswith("RD") for value in list_values)


def request_bilibili_json(api_path: str, query: dict[str, Any], referer: str) -> dict[str, Any]:
    # 带上浏览器登录 Cookie：充电专属合集等内容匿名拿不到章节列表（需登录态）
    api_url = f"https://api.bilibili.com{api_path}?{urlencode(query)}"
    return _bili_get_raw(api_url, referer=referer, cookie=_bili_cookie_header())


# ── B 站 wbi 签名（空间投稿列表 / 用户搜索等接口现在强制要求）──
_BILI_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
_WBI_MIXIN_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35, 27, 43, 5, 49,
    33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13, 37, 48, 7, 16, 24, 55, 40, 61,
    26, 17, 0, 1, 60, 51, 30, 4, 22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36,
    20, 34, 44, 52,
]
_WBI_CACHE: dict[str, Any] = {"mixin": "", "ts": 0.0, "buvid": ""}
_WBI_LOCK = threading.Lock()


def _bili_get_raw(url: str, referer: str = "https://www.bilibili.com", cookie: str = "") -> dict[str, Any]:
    headers = {"User-Agent": _BILI_UA, "Referer": referer, "Accept": "application/json,text/plain,*/*"}
    if cookie:
        headers["Cookie"] = cookie
    with urlopen(Request(url, headers=headers), timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _bili_cookie_header() -> str:
    """从 Chrome 提取 B 站登录 Cookie（含 SESSDATA），用于绕过空间/搜索接口风控。

    复用 yt-dlp 的浏览器 Cookie 提取；失败返回空字符串（退回匿名 buvid）。结果缓存到会话。
    """
    if "cookie" in _WBI_CACHE:
        return _WBI_CACHE["cookie"]
    cookie = ""
    try:
        from yt_dlp import YoutubeDL

        with YoutubeDL({"cookiesfrombrowser": ("chrome",), "quiet": True, "no_warnings": True}) as ydl:
            jar = ydl.cookiejar
        parts = [f"{c.name}={c.value}" for c in jar if "bilibili.com" in (c.domain or "")]
        cookie = "; ".join(parts)
    except Exception:
        cookie = ""
    _WBI_CACHE["cookie"] = cookie
    return cookie


def _get_wbi() -> tuple[str, str]:
    """获取并缓存 wbi mixin_key 与 buvid3 cookie（约 1 小时刷新）。"""
    with _WBI_LOCK:
        now = time.time()
        if _WBI_CACHE["mixin"] and now - _WBI_CACHE["ts"] < 3600:
            return _WBI_CACHE["mixin"], _WBI_CACHE["buvid"]
        nav = _bili_get_raw("https://api.bilibili.com/x/web-interface/nav")
        wbi_img = (nav.get("data") or {}).get("wbi_img") or {}
        img_key = str(wbi_img.get("img_url", "")).rsplit("/", 1)[-1].split(".")[0]
        sub_key = str(wbi_img.get("sub_url", "")).rsplit("/", 1)[-1].split(".")[0]
        raw = img_key + sub_key
        mixin = "".join(raw[i] for i in _WBI_MIXIN_TAB if i < len(raw))[:32]
        buvid = _WBI_CACHE["buvid"]
        if not buvid:
            try:
                spi = _bili_get_raw("https://api.bilibili.com/x/frontend/finger/spi")
                b3 = str((spi.get("data") or {}).get("b_3") or "")
                if b3:
                    buvid = f"buvid3={b3}"
            except Exception:
                buvid = ""
        _WBI_CACHE.update({"mixin": mixin, "ts": now, "buvid": buvid})
        return mixin, buvid


# B 站空间/搜索接口的 WebGL 指纹参数（缺失会触发 -352 风控）；用常量即可绕过
_DM_PARAMS = {
    "dm_img_list": "[]",
    "dm_img_str": "V2ViR0wgMS4wIChPcGVuR0wgRVMgMi4wIENocm9taXVtKQ",
    "dm_cover_img_str": (
        "QU5HTEUgKEludGVsLCBNZXNhIEludGVsKFIpIFVIRCBHcmFwaGljcyAoQ01MIEdUMiks"
        "IE9wZW5HTCA0LjYpR29vZ2xlIEluYy4gKEludGVsKQ"
    ),
    "dm_img_inter": '{"ds":[],"wh":[0,0,0],"of":[0,0,0]}',
}


def bilibili_wbi_get(api_path: str, params: dict[str, Any], referer: str = "https://www.bilibili.com") -> dict[str, Any]:
    """对参数做 wbi 签名后请求 B 站接口（含反风控的 dm 指纹参数）。"""
    import hashlib

    mixin, buvid = _get_wbi()
    signed = dict(_DM_PARAMS)
    signed.update(params)
    signed["wts"] = int(time.time())
    items = sorted((str(k), str(v)) for k, v in signed.items())
    cleaned = [(k, "".join(c for c in v if c not in "!'()*")) for k, v in items]
    query = urlencode(cleaned, quote_via=quote)
    w_rid = hashlib.md5((query + mixin).encode("utf-8")).hexdigest()
    url = f"https://api.bilibili.com{api_path}?{query}&w_rid={w_rid}"
    cookie = _bili_cookie_header() or buvid  # 优先用 Chrome 登录态 Cookie
    return _bili_get_raw(url, referer=referer, cookie=cookie)


def _parse_bili_length(value: Any) -> float | None:
    """把 "12:34" / "1:02:03" 形式的时长转成秒。"""
    text = str(value or "").strip()
    if not text or ":" not in text:
        return None
    try:
        parts = [int(p) for p in text.split(":")]
    except ValueError:
        return None
    secs = 0
    for p in parts:
        secs = secs * 60 + p
    return float(secs) if secs > 0 else None


def bilibili_space_videos(
    mid: int, max_count: int = MAX_PLAYLIST_PREVIEW, offset: int = 0,
) -> tuple[str, list[dict[str, Any]], int]:
    """用 B 站空间投稿接口列出某 UP 主的视频（含真实标题），按发布时间倒序。

    从第 offset 个开始，最多取 max_count 个。返回 (UP主名, items, 投稿总数)。
    失败抛异常，由调用方决定是否回退到 yt-dlp。
    """
    referer = f"https://space.bilibili.com/{mid}/video"
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    up_name = ""
    total = 0
    page_size = 50
    skipped = 0  # 已跳过的有效条目，用于实现 offset
    page_num = offset // page_size + 1
    inner_skip = offset % page_size
    while len(items) < max_count and page_num <= 200:
        resp = bilibili_wbi_get(
            "/x/space/wbi/arc/search",
            {"mid": mid, "pn": page_num, "ps": page_size, "order": "pubdate", "platform": "web"},
            referer,
        )
        if resp.get("code") != 0:
            if page_num == offset // page_size + 1:
                raise RuntimeError(f"空间投稿接口返回 code={resp.get('code')} {resp.get('message')}")
            break
        data = resp.get("data") or {}
        vlist = ((data.get("list") or {}).get("vlist")) or []
        total = int((data.get("page") or {}).get("count") or total)
        if not vlist:
            break
        for v in vlist:
            bvid = str(v.get("bvid") or "").strip()
            if not bvid or bvid in seen:
                continue
            seen.add(bvid)
            if not up_name:
                up_name = str(v.get("author") or "").strip()
            if inner_skip > 0:  # 跳过本页里 offset 之前的条目
                inner_skip -= 1
                skipped += 1
                continue
            items.append({
                "id": bvid,
                "url": f"https://www.bilibili.com/video/{bvid}",
                "title": str(v.get("title") or bvid).strip(),
                "duration": _parse_bili_length(v.get("length")),
                "thumbnail": str(v.get("pic") or ""),
                "index": offset + len(items) + 1,
            })
            if len(items) >= max_count:
                break
        if page_num * page_size >= total:
            break
        page_num += 1
    return up_name, items, total


def bilibili_search_users(keyword: str, limit: int = 8) -> list[dict[str, Any]]:
    """按名称搜索 UP 主，返回候选 [{mid, uname, fans, videos}, ...]（按相关度）。"""
    resp = bilibili_wbi_get(
        "/x/web-interface/wbi/search/type",
        {"search_type": "bili_user", "keyword": keyword, "page": 1},
        "https://search.bilibili.com",
    )
    if resp.get("code") != 0:
        return []
    result = (resp.get("data") or {}).get("result") or []
    users: list[dict[str, Any]] = []
    for u in result:
        mid = u.get("mid")
        if not mid:
            continue
        users.append({
            "mid": int(mid),
            "uname": str(u.get("uname") or "").strip(),
            "fans": u.get("fans"),
            "videos": u.get("videos"),
        })
        if len(users) >= limit:
            break
    return users


def extract_bilibili_space_mid(url: str) -> str:
    parsed = urlparse(url or "")
    if (parsed.hostname or "").lower() != "space.bilibili.com":
        return ""
    parts = [p for p in parsed.path.split("/") if p]
    return parts[0] if parts and parts[0].isdigit() else ""


def as_positive_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def bilibili_ugc_season_preview(url: str) -> tuple[str, list[dict[str, Any]]]:
    bvid = extract_bilibili_bvid(url)
    if not bvid:
        return "", []
    response = request_bilibili_json("/x/web-interface/view", {"bvid": bvid}, url)
    if response.get("code") != 0:
        return "", []
    data = response.get("data") or {}
    season = data.get("ugc_season") or {}
    sections = season.get("sections") or []
    if not isinstance(sections, list):
        return "", []

    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for section in sections:
        for episode in (section or {}).get("episodes") or []:
            if not isinstance(episode, dict):
                continue
            arc = episode.get("arc") or {}
            item_bvid = str(episode.get("bvid") or arc.get("bvid") or "").strip()
            if not item_bvid or item_bvid in seen:
                continue
            seen.add(item_bvid)
            title = str(episode.get("title") or arc.get("title") or item_bvid).strip()
            items.append({
                "id": item_bvid,
                "url": f"https://www.bilibili.com/video/{item_bvid}",
                "title": title,
                "duration": as_positive_number(episode.get("duration") or arc.get("duration")),
                "thumbnail": str(episode.get("cover") or arc.get("pic") or ""),
                "index": len(items) + 1,
            })

    batch_title = str(season.get("title") or data.get("title") or "Bilibili 合集").strip()
    return batch_title, items


def normalize_flat_entry_url(entry: dict[str, Any], source_url: str) -> str:
    for key in ("webpage_url", "original_url", "url"):
        item_url = root_relative_url(source_url, str(entry.get(key) or ""))
        if item_url:
            return item_url

    source_host = (urlparse(source_url).hostname or "").lower()
    extractor_hint = " ".join(
        str(entry.get(key) or "")
        for key in ("extractor_key", "ie_key", "extractor")
    ).lower()
    raw_id = str(entry.get("id") or entry.get("url") or "").strip()
    if not raw_id:
        return ""

    for candidate in (raw_id, str(entry.get("display_id") or "")):
        bvid = extract_bilibili_bvid(candidate)
        if bvid:
            return f"https://www.bilibili.com/video/{bvid}"

    if "youtube" in extractor_hint or hostname_matches(source_host, "youtube.com") or hostname_matches(source_host, "youtu.be"):
        if re.fullmatch(r"[0-9A-Za-z_-]{8,}", raw_id):
            return f"https://www.youtube.com/watch?v={raw_id}"

    if "pornhub" in extractor_hint or hostname_matches(source_host, "pornhub.com"):
        if re.fullmatch(r"[0-9A-Za-z_-]+", raw_id):
            return f"https://www.pornhub.com/view_video.php?viewkey={raw_id}"
    return ""


def ytdlp_playlist_preview(url: str, cookie_browser: str) -> tuple[str, list[dict[str, Any]]]:
    require_download_dependencies()
    from yt_dlp import YoutubeDL

    cookie_browser = effective_cookie_browser(url, cookie_browser)  # B 站自动用 Chrome Cookie
    url = normalize_bilibili_space_url(url)  # UP 主主页 → /UID/video 全部投稿
    options: dict[str, Any] = {
        "playlistend": MAX_PLAYLIST_PREVIEW,  # 最多列出 N 个，避免上千条
        "extract_flat": "in_playlist",
        "skip_download": True,
        "noplaylist": False,
        "quiet": True,
        "no_warnings": True,
        "http_headers": dict(DEFAULT_HTTP_HEADERS),
        "proxy": "",
    }
    if cookie_browser != "none":
        options["cookiesfrombrowser"] = (cookie_browser,)

    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=False)

    entries = info.get("entries") or [] if isinstance(info, dict) else []
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        item_url = normalize_flat_entry_url(entry, url)
        if not item_url or item_url in seen:
            continue
        seen.add(item_url)
        title = str(entry.get("title") or entry.get("id") or item_url).strip()
        items.append({
            "id": str(entry.get("id") or extract_bilibili_bvid(item_url) or item_url),
            "url": item_url,
            "title": title,
            "duration": as_positive_number(entry.get("duration")),
            "thumbnail": str(entry.get("thumbnail") or ""),
            "index": len(items) + 1,
        })

    batch_title = str((info or {}).get("title") or (info or {}).get("playlist_title") or GENERIC_BATCH_TITLE).strip()
    return batch_title, items


def _looks_like_url(text: str) -> bool:
    return text.strip().lower().startswith(("http://", "https://", "magnet:"))


def _space_videos_result(mid: int, fallback_name: str = "", offset: int = 0) -> dict[str, Any]:
    """按 UP 主 UID 拉取投稿列表（从 offset 起一批），组装成预览结果（含真实标题）。"""
    up_name, items, total = bilibili_space_videos(mid, offset=offset)
    loaded = offset + len(items)
    return {
        "sourceUrl": f"https://space.bilibili.com/{mid}/video",
        "batchTitle": up_name or fallback_name or f"UP主 {mid}",
        "source": "bilibili-space",
        "items": items,
        "canBatch": len(items) > 1,
        "total": total,
        "offset": offset,
        "hasMore": loaded < total,
        "mid": mid,
        "matchedUp": {"mid": mid, "uname": up_name or fallback_name},
    }


def preview_batch(raw: dict[str, Any]) -> dict[str, Any]:
    if not raw.get("confirmRights"):
        raise ValueError("请先确认你拥有下载或转写该视频的授权")
    raw_input = str(raw.get("url") or "").strip()
    cookie_browser = str(raw.get("cookiesBrowser") or "none")
    if cookie_browser not in COOKIE_BROWSERS:
        raise ValueError("不支持的浏览器 Cookie 选项")
    if not raw_input:
        raise ValueError("请先输入视频链接或 UP 主名称")
    offset = bounded_int(raw.get("offset"), 0, 0, 100000)

    # 输入不是链接 → 按 UP 主名称搜索，取最相关的一个，列出其投稿
    if not _looks_like_url(raw_input):
        users = bilibili_search_users(raw_input)
        if not users:
            return {
                "sourceUrl": raw_input,
                "batchTitle": raw_input,
                "source": "search-empty",
                "items": [],
                "canBatch": False,
                "candidates": [],
            }
        top = users[0]
        try:
            result = _space_videos_result(top["mid"], top["uname"], offset=offset)
        except Exception:
            result = {
                "sourceUrl": f"https://space.bilibili.com/{top['mid']}/video",
                "batchTitle": top["uname"] or raw_input,
                "source": "bilibili-space",
                "items": [],
                "canBatch": False,
                "matchedUp": {"mid": top["mid"], "uname": top["uname"]},
            }
        result["candidates"] = users  # 供前端展示"匹配到的其它同名 UP 主"
        return result

    url = validate_video_url(raw_input)
    if is_youtube_radio_url(url):
        return {
            "sourceUrl": url,
            "batchTitle": "YouTube 自动电台",
            "source": "youtube-radio",
            "items": [],
            "canBatch": False,
        }

    # UP 主主页链接 → 优先用 B 站原生空间接口（带真实标题），失败再回退 yt-dlp
    mid = extract_bilibili_space_mid(normalize_bilibili_space_url(url))
    if mid:
        try:
            result = _space_videos_result(int(mid), offset=offset)
            if result["items"]:
                return result
        except Exception:
            pass

    batch_title, items = bilibili_ugc_season_preview(url)
    source = "bilibili-ugc-season" if len(items) > 1 else "single"
    if len(items) <= 1:
        try:
            ytdlp_title, ytdlp_items = ytdlp_playlist_preview(url, cookie_browser)
            if len(ytdlp_items) > len(items):
                batch_title, items = ytdlp_title, ytdlp_items
                source = "yt-dlp-playlist" if len(items) > 1 else "single"
        except Exception:
            pass

    return {
        "sourceUrl": url,
        "batchTitle": batch_title or GENERIC_BATCH_TITLE,
        "source": source,
        "items": items,
        "canBatch": len(items) > 1,
        "truncated": source == "yt-dlp-playlist" and len(items) >= MAX_PLAYLIST_PREVIEW,
    }


def normalized_batch_options(raw: dict[str, Any]) -> dict[str, Any]:
    if not raw.get("confirmRights"):
        raise ValueError("请先确认你拥有下载或转写这些视频的授权")
    quality = str(raw.get("quality") or "best")
    cookie_browser = str(raw.get("cookiesBrowser") or "none")
    model_size = str(raw.get("modelSize") or "small")
    language = str(raw.get("language") or "")
    output_formats = parse_output_formats(raw.get("outputFormats"))
    batch_concurrency = bounded_int(raw.get("batchConcurrency"), DEFAULT_BATCH_CONCURRENCY, 1, MAX_BATCH_CONCURRENCY)
    if quality not in QUALITY_FORMATS:
        raise ValueError("不支持的清晰度选项")
    if cookie_browser not in COOKIE_BROWSERS:
        raise ValueError("不支持的浏览器 Cookie 选项")
    if model_size not in MODEL_SIZES:
        raise ValueError("不支持的转写模型")
    if language not in LANGUAGES:
        raise ValueError("不支持的语言选项")
    return {
        "quality": quality,
        "transcribe": bool(raw.get("transcribe")),
        "cookiesBrowser": cookie_browser,
        "modelSize": model_size,
        "asrEngine": asr_engine_of(raw.get("asrEngine")),
        "asrContext": asr_context_of(raw.get("asrContext")),
        "language": language,
        "docxFont": docx_font_of(raw.get("docxFont")),
        "docxFontSize": str(raw.get("docxFontSize") or DEFAULT_DOCX_SIZE),
        "diarize": bool(raw.get("diarize")),
        "numSpeakers": bounded_int(raw.get("numSpeakers"), 0, 0, MAX_SPEAKERS),
        "deleteVideoAfterTranscribe": bool(raw.get("deleteVideoAfterTranscribe")),
        "extractAudio": bool(raw.get("extractAudio")),
        "audioFormat": str(raw.get("audioFormat") or "mp3") if str(raw.get("audioFormat") or "mp3") in AUDIO_EXPORT_FORMATS else "mp3",
        "keepVideo": bool(raw.get("keepVideo")),
        "outputFormats": list(output_formats),
        "batchConcurrency": batch_concurrency,
    }


def start_batch_jobs(raw: dict[str, Any]) -> dict[str, Any]:
    options = normalized_batch_options(raw)
    selected = raw.get("items")
    if not isinstance(selected, list) or not selected:
        raise ValueError("请至少选择一个视频")

    ensure_dirs()
    batch_id = uuid.uuid4().hex[:8]
    batch_title = str(raw.get("batchTitle") or GENERIC_BATCH_TITLE).strip() or GENERIC_BATCH_TITLE
    output_dir = unique_directory_path(DOWNLOAD_DIR, batch_title)
    open_when_done = bool(raw.get("openWhenDone"))
    merge_transcripts = bool(raw.get("mergeTranscripts")) and bool(options["transcribe"])
    batch_concurrency = int(options.get("batchConcurrency") or DEFAULT_BATCH_CONCURRENCY)
    job_specs: list[tuple[str, dict[str, Any]]] = []
    total = len(selected)

    for index, item in enumerate(selected, start=1):
        if not isinstance(item, dict):
            raise ValueError("批量选择数据格式不正确")
        item_url = validate_video_url(str(item.get("url") or ""))
        item_title = str(item.get("title") or item_url).strip()
        payload = {
            **options,
            "url": item_url,
            "title": item_title,
            "kind": "batch-transcribe" if options["transcribe"] else "batch-download",
            "batchId": batch_id,
            "batchTitle": batch_title,
            "batchIndex": index,
            "downloadDir": str(output_dir.resolve()),
            "transcriptDir": str(output_dir.resolve()),
            "mergeTranscripts": merge_transcripts,
        }
        job = create_job(payload)
        update_job(
            job["id"],
            title=item_title,
            stage=f"批量排队中 {index}/{total}",
            outputDir=str(output_dir.resolve()),
        )
        append_log(job["id"], f"批次文件夹：{output_dir.resolve()}")
        job_specs.append((job["id"], payload))

    with BATCHES_LOCK:
        BATCHES[batch_id] = {
            "id": batch_id,
            "title": batch_title,
            "outputDir": str(output_dir.resolve()),
            "jobIds": [job_id for job_id, _payload in job_specs],
            "transcribe": bool(options["transcribe"]),
            "openWhenDone": open_when_done,
            "mergeTranscripts": merge_transcripts,
            "concurrency": batch_concurrency,
            "outputFormats": list(options["outputFormats"]),
            "docxFont": options.get("docxFont", DEFAULT_DOCX_FONT),
            "docxFontSize": options.get("docxFontSize", DEFAULT_DOCX_SIZE),
            "combinedTxtPath": "",
            "combinedMdPath": "",
            "combinedDocxPath": "",
            "combinedPdfPath": "",
            "createdAt": now_label(),
            "updatedAt": now_label(),
        }

    def _run_batch() -> None:
        update_batch(batch_id, stage=f"下载中（并发 {batch_concurrency}）")
        job_queue: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        for job_id, payload in job_specs:
            job_queue.put((job_id, payload))

        def worker() -> None:
            while True:
                try:
                    job_id, payload = job_queue.get_nowait()
                except queue.Empty:
                    return
                try:
                    run_batch_download_phase(job_id, payload)
                finally:
                    job_queue.task_done()

        worker_count = min(batch_concurrency, len(job_specs))
        workers = [threading.Thread(target=worker, daemon=True) for _ in range(worker_count)]
        for worker_thread in workers:
            worker_thread.start()
        for worker_thread in workers:
            worker_thread.join()
        if options["transcribe"]:
            update_batch(batch_id, stage="转写中（单任务）")
            for job_id, payload in job_specs:
                run_batch_transcribe_phase(job_id, payload)
        if merge_transcripts:
            try:
                batch = get_batch(batch_id)
                if batch:
                    update_batch(batch_id, stage="合并总文档")
                    combined_paths = write_combined_batch_transcripts(batch)
                    update_batch(batch_id, **combined_paths)
            except Exception as exc:
                update_batch(batch_id, mergeError=str(exc))
        update_batch(batch_id, stage="全部完成")
        if open_when_done:
            try:
                open_path_in_system(output_dir)
            except Exception:
                pass

    threading.Thread(target=_run_batch, daemon=True).start()
    jobs = [get_job(job_id) for job_id, _payload in job_specs]
    return {
        "batchId": batch_id,
        "batchTitle": batch_title,
        "outputDir": str(output_dir.resolve()),
        "batch": get_batch(batch_id),
        "jobs": [job for job in jobs if job],
    }


def split_plain_paragraphs(path: Path) -> list[str]:
    if not path.exists() or not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]


def write_combined_batch_transcripts(batch: dict[str, Any]) -> dict[str, str]:
    output_dir = Path(str(batch.get("outputDir") or "")).expanduser()
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)
    title = str(batch.get("title") or "合集转写")
    base = safe_filename_stem(f"{title}_合集转写", "合集转写")
    txt_path = unique_file_path(output_dir, f"{base}.txt")
    md_path = txt_path.with_suffix(".md")
    docx_path = txt_path.with_suffix(".docx")
    pdf_path = txt_path.with_suffix(".pdf")
    formats = parse_output_formats(batch.get("outputFormats"))
    document_formats = formats & {"timestamp", "plain", "md", "docx", "pdf"}
    if not document_formats:
        document_formats = {"plain"}

    with JOBS_LOCK:
        jobs = [json.loads(json.dumps(JOBS[job_id])) for job_id in batch.get("jobIds") or [] if job_id in JOBS]
    jobs.sort(key=lambda item: int(item.get("batchIndex") or 0))

    sections: list[dict[str, Any]] = []
    for job in jobs:
        if job.get("status") != "done" or not job.get("plainPath"):
            continue
        paragraphs = split_plain_paragraphs(Path(str(job.get("plainPath"))))
        if not paragraphs:
            continue
        sections.append({
            "index": int(job.get("batchIndex") or len(sections) + 1),
            "title": str(job.get("title") or job.get("url") or "未命名视频"),
            "paragraphs": paragraphs,
        })

    if not sections:
        raise RuntimeError("没有可合并的转写结果")

    if document_formats & {"timestamp", "plain"}:
        with txt_path.open("w", encoding="utf-8") as file_obj:
            file_obj.write(f"{title}\n\n")
            for section in sections:
                file_obj.write(f"{section['index']:02d}. {section['title']}\n\n")
                file_obj.write("\n\n".join(section["paragraphs"]))
                file_obj.write("\n\n")
    else:
        txt_path = Path("")

    if "md" in document_formats:
        with md_path.open("w", encoding="utf-8") as file_obj:
            file_obj.write(f"# {title}\n\n")
            for section in sections:
                file_obj.write(f"## {section['index']:02d}. {section['title']}\n\n")
                file_obj.write("\n\n".join(section["paragraphs"]))
                file_obj.write("\n\n")
    else:
        md_path = Path("")

    combined_paragraphs: list[str] = []
    for section in sections:
        combined_paragraphs.append(f"{section['index']:02d}. {section['title']}")
        combined_paragraphs.extend(section["paragraphs"])
        combined_paragraphs.append("")
    if "docx" in document_formats:
        try:
            _write_docx(
                docx_path,
                title,
                combined_paragraphs,
                font_name=docx_font_of(batch.get("docxFont")),
                body_pt=docx_size_pt_of(batch.get("docxFontSize")),
            )
        except Exception:
            docx_path = Path("")
    else:
        docx_path = Path("")
    if "pdf" in document_formats:
        try:
            _write_pdf(pdf_path, title, combined_paragraphs)
        except Exception:
            pdf_path = Path("")
    else:
        pdf_path = Path("")

    return {
        "combinedTxtPath": str(txt_path.resolve()) if txt_path.name else "",
        "combinedMdPath": str(md_path.resolve()) if md_path.name else "",
        "combinedDocxPath": str(docx_path.resolve()) if docx_path.name else "",
        "combinedPdfPath": str(pdf_path.resolve()) if pdf_path.name else "",
    }


def save_uploaded_file(
    filename: str,
    file_bytes: bytes,
    allowed_suffixes: set[str],
    default_suffix: str,
    label: str,
) -> Path:
    if not file_bytes:
        raise ValueError(f"未收到{label}内容")
    suffix = Path(filename or "").suffix.lower() or default_suffix
    if suffix not in allowed_suffixes:
        allowed = "、".join(sorted(allowed_suffixes))
        raise ValueError(f"{label}格式不支持，请使用这些格式：{allowed}")
    stem = safe_filename_stem(Path(filename or label).stem, label)
    path = unique_file_path(UPLOAD_DIR, f"{stem}{suffix}")
    path.write_bytes(file_bytes)
    return path


def save_uploaded_file_to_dir(
    directory: Path,
    filename: str,
    file_bytes: bytes,
    allowed_suffixes: set[str],
    default_suffix: str,
    label: str,
) -> Path:
    if not file_bytes:
        raise ValueError(f"未收到{label}内容")
    suffix = Path(filename or "").suffix.lower() or default_suffix
    if suffix not in allowed_suffixes:
        allowed = "、".join(sorted(allowed_suffixes))
        raise ValueError(f"{label}格式不支持，请使用这些格式：{allowed}")
    directory.mkdir(parents=True, exist_ok=True)
    stem = safe_filename_stem(Path(filename or label).stem, label)
    path = unique_file_path(directory, f"{stem}{suffix}")
    path.write_bytes(file_bytes)
    return path


def probe_media_duration(path: Path) -> float | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        result = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
            check=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            return None
        duration = float(result.stdout.strip())
        return duration if duration > 0 else None
    except Exception:
        return None


def compose_cover_audio_video(job_id: str, audio_path: Path, cover_path: Path, payload: dict[str, Any]) -> Path:
    require_compose_dependencies()
    ensure_dirs()
    resolution = str(payload.get("resolution") or "1080")
    if resolution not in VIDEO_RESOLUTIONS:
        raise ValueError("不支持的视频尺寸")
    width, height = VIDEO_RESOLUTIONS[resolution]
    output_stem = safe_filename_stem(str(payload.get("title") or audio_path.stem), audio_path.stem)
    output_path = unique_file_path(DOWNLOAD_DIR, f"{output_stem}.mp4")

    update_job(job_id, status="running", stage="准备合成", percent=8)
    append_log(job_id, f"音频文件：{audio_path.resolve()}")
    append_log(job_id, f"封面图片：{cover_path.resolve()}")
    append_log(job_id, f"输出尺寸：{width}x{height}")

    duration = probe_media_duration(audio_path)
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
        "setsar=1,fps=30,format=yuv420p"
    )
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-y",
        "-loop",
        "1",
        "-framerate",
        "2",
        "-i",
        str(cover_path),
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-tune",
        "stillimage",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        "-progress",
        "pipe:1",
        "-nostats",
        str(output_path),
    ]
    update_job(job_id, stage="合成中", percent=12)
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    last_lines: list[str] = []
    if process.stdout:
        for raw_line in process.stdout:
            line = raw_line.strip()
            if line:
                last_lines.append(line)
                last_lines = last_lines[-16:]
            if duration and line.startswith("out_time_ms="):
                try:
                    seconds = max(0.0, float(line.split("=", 1)[1]) / 1_000_000)
                    percent = min(96.0, 12 + (seconds / duration) * 84)
                    update_job(job_id, status="running", stage="合成中", percent=round(percent, 1))
                except ValueError:
                    pass
    return_code = process.wait()
    if return_code != 0:
        output_path.unlink(missing_ok=True)
        detail = "\n".join(last_lines[-6:]) or f"ffmpeg 退出码 {return_code}"
        raise RuntimeError(f"ffmpeg 合成失败：{detail}")
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError("ffmpeg 未生成有效视频文件")

    update_job(
        job_id,
        videoPath=str(output_path.resolve()),
        videoUrl=artifact_url("downloads", output_path),
        stage="视频已保存",
        percent=100,
        speed="",
        eta="",
    )
    append_log(job_id, f"合成视频：{output_path.resolve()}")
    return output_path


def start_upload_transcribe_job(fields: dict[str, str], filename: str, file_bytes: bytes) -> dict[str, Any]:
    if fields.get("confirmRights") not in {"true", "1"}:
        raise ValueError("请先确认你拥有转写该视频的授权")
    model_size = fields.get("modelSize") or "small"
    language = fields.get("language") or ""
    output_formats = parse_output_formats(fields.get("outputFormats"))
    if model_size not in MODEL_SIZES:
        raise ValueError("不支持的转写模型")
    if language not in LANGUAGES:
        raise ValueError("不支持的语言选项")
    ensure_dirs()
    upload_path = save_uploaded_file(filename, file_bytes, LOCAL_MEDIA_SUFFIXES, ".mp4", "转写文件")
    payload = {
        "url": f"local://{upload_path.name}",
        "quality": "local",
        "transcribe": True,
        "kind": "local-transcribe",
        "modelSize": model_size,
        "asrEngine": asr_engine_of(fields.get("asrEngine")),
        "asrContext": asr_context_of(fields.get("asrContext")),
        "language": language,
        "docxFont": docx_font_of(fields.get("docxFont")),
        "docxFontSize": str(fields.get("docxFontSize") or DEFAULT_DOCX_SIZE),
        "diarize": fields.get("diarize") in {"true", "1"},
        "deleteVideoAfterTranscribe": fields.get("deleteVideoAfterTranscribe") in {"true", "1"},
        "numSpeakers": bounded_int(fields.get("numSpeakers"), 0, 0, MAX_SPEAKERS),
        "outputFormats": list(output_formats),
    }
    job = create_job(payload)
    update_job(job["id"], title=upload_path.stem, stage="等待转写")

    def _run() -> None:
        try:
            require_transcribe_dependencies()
            transcribe_video(job["id"], upload_path, payload)
            update_job(job["id"], status="done", stage="完成", percent=100)
        except Exception as exc:
            update_job(job["id"], status="error", stage="失败", error=str(exc), percent=0, speed="", eta="")
            append_log(job["id"], str(exc))
            append_log(job["id"], traceback.format_exc().splitlines()[-1])

    threading.Thread(target=_run, daemon=True).start()
    return get_job(job["id"]) or {}


def start_local_batch_transcribe_jobs(fields: dict[str, str], files: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if fields.get("confirmRights") not in {"true", "1"}:
        raise ValueError("请先确认你拥有转写这些文件的授权")
    model_size = fields.get("modelSize") or "small"
    language = fields.get("language") or ""
    if model_size not in MODEL_SIZES:
        raise ValueError("不支持的转写模型")
    if language not in LANGUAGES:
        raise ValueError("不支持的语言选项")
    output_formats = parse_output_formats(fields.get("outputFormats"))
    merge_transcripts = fields.get("mergeTranscripts") in {"true", "1"}
    open_when_done = fields.get("openWhenDone") in {"true", "1"}

    file_items: list[tuple[int, dict[str, Any]]] = []
    for key, file_obj in files.items():
        match = re.fullmatch(r"file(\d+)", key)
        if match:
            file_items.append((int(match.group(1)), file_obj))
    if not file_items:
        raise ValueError("请先选择要转写的文件")
    file_items.sort(key=lambda item: item[0])

    ensure_dirs()
    batch_id = uuid.uuid4().hex[:8]
    batch_title = safe_filename_stem(fields.get("batchTitle") or "本地批量转写", "本地批量转写")
    output_dir = unique_directory_path(DOWNLOAD_DIR, batch_title)
    job_specs: list[tuple[str, dict[str, Any], Path]] = []
    total = len(file_items)

    for index, (_file_index, file_obj) in enumerate(file_items, start=1):
        filename = str(file_obj.get("filename") or f"local-{index}.mp4")
        upload_path = save_uploaded_file_to_dir(
            output_dir,
            filename,
            bytes(file_obj.get("content") or b""),
            LOCAL_MEDIA_SUFFIXES,
            ".mp4",
            "转写文件",
        )
        title = upload_path.stem
        payload = {
            "url": f"local://{upload_path.name}",
            "quality": "local",
            "transcribe": True,
            "kind": "local-batch-transcribe",
            "modelSize": model_size,
            "asrEngine": asr_engine_of(fields.get("asrEngine")),
            "asrContext": asr_context_of(fields.get("asrContext")),
            "language": language,
            "docxFont": docx_font_of(fields.get("docxFont")),
            "docxFontSize": str(fields.get("docxFontSize") or DEFAULT_DOCX_SIZE),
            "diarize": fields.get("diarize") in {"true", "1"},
        "deleteVideoAfterTranscribe": fields.get("deleteVideoAfterTranscribe") in {"true", "1"},
            "numSpeakers": bounded_int(fields.get("numSpeakers"), 0, 0, MAX_SPEAKERS),
            "outputFormats": list(output_formats),
            "title": title,
            "batchId": batch_id,
            "batchTitle": batch_title,
            "batchIndex": index,
            "downloadDir": str(output_dir.resolve()),
            "transcriptDir": str(output_dir.resolve()),
            "mergeTranscripts": merge_transcripts,
        }
        job = create_job(payload)
        update_job(
            job["id"],
            title=title,
            stage=f"批量排队中 {index}/{total}",
            videoPath=str(upload_path.resolve()),
            outputDir=str(output_dir.resolve()),
        )
        append_log(job["id"], f"本地文件：{upload_path.resolve()}")
        append_log(job["id"], f"批次文件夹：{output_dir.resolve()}")
        job_specs.append((job["id"], payload, upload_path))

    with BATCHES_LOCK:
        BATCHES[batch_id] = {
            "id": batch_id,
            "title": batch_title,
            "outputDir": str(output_dir.resolve()),
            "jobIds": [job_id for job_id, _payload, _path in job_specs],
            "transcribe": True,
            "openWhenDone": open_when_done,
            "mergeTranscripts": merge_transcripts,
            "outputFormats": list(output_formats),
            "docxFont": docx_font_of(fields.get("docxFont")),
            "docxFontSize": str(fields.get("docxFontSize") or DEFAULT_DOCX_SIZE),
            "combinedTxtPath": "",
            "combinedMdPath": "",
            "combinedDocxPath": "",
            "combinedPdfPath": "",
            "createdAt": now_label(),
            "updatedAt": now_label(),
        }

    def _run_batch() -> None:
        update_batch(batch_id, stage="处理中")
        for job_id, payload, upload_path in job_specs:
            try:
                require_transcribe_dependencies()
                transcribe_video(job_id, upload_path, payload)
                update_job(job_id, status="done", stage="完成", percent=100)
            except Exception as exc:
                update_job(job_id, status="error", stage="失败", error=str(exc), percent=0, speed="", eta="")
                append_log(job_id, str(exc))
                append_log(job_id, traceback.format_exc().splitlines()[-1])
        if merge_transcripts:
            try:
                batch = get_batch(batch_id)
                if batch:
                    update_batch(batch_id, stage="合并总文档")
                    combined_paths = write_combined_batch_transcripts(batch)
                    update_batch(batch_id, **combined_paths)
            except Exception as exc:
                update_batch(batch_id, mergeError=str(exc))
        update_batch(batch_id, stage="全部完成")
        if open_when_done:
            try:
                open_path_in_system(output_dir)
            except Exception:
                pass

    threading.Thread(target=_run_batch, daemon=True).start()
    jobs = [get_job(job_id) for job_id, _payload, _path in job_specs]
    return {
        "batchId": batch_id,
        "batchTitle": batch_title,
        "outputDir": str(output_dir.resolve()),
        "batch": get_batch(batch_id),
        "jobs": [job for job in jobs if job],
    }


def start_cover_video_job(fields: dict[str, str], files: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if fields.get("confirmRights") not in {"true", "1"}:
        raise ValueError("请先确认你拥有使用该音频和封面图片的授权")
    audio_file = files.get("audio")
    cover_file = files.get("cover")
    if not audio_file:
        raise ValueError("请先选择音频文件")
    if not cover_file:
        raise ValueError("请先选择封面图片")
    resolution = fields.get("resolution") or "1080"
    if resolution not in VIDEO_RESOLUTIONS:
        raise ValueError("不支持的视频尺寸")

    ensure_dirs()
    audio_path = save_uploaded_file(
        str(audio_file.get("filename") or "audio"),
        bytes(audio_file.get("content") or b""),
        AUDIO_SUFFIXES,
        ".mp3",
        "音频",
    )
    cover_path = save_uploaded_file(
        str(cover_file.get("filename") or "cover"),
        bytes(cover_file.get("content") or b""),
        IMAGE_SUFFIXES,
        ".jpg",
        "封面图片",
    )
    title = safe_filename_stem(fields.get("title") or Path(str(audio_file.get("filename") or audio_path.name)).stem, audio_path.stem)
    payload = {
        "url": f"compose://{title}",
        "quality": "compose",
        "transcribe": False,
        "kind": "cover-video",
        "resolution": resolution,
        "title": title,
    }
    job = create_job(payload)
    update_job(job["id"], title=title, stage="等待合成")

    def _run() -> None:
        try:
            compose_cover_audio_video(job["id"], audio_path, cover_path, payload)
            update_job(job["id"], status="done", stage="完成", percent=100)
        except Exception as exc:
            update_job(job["id"], status="error", stage="失败", error=str(exc), percent=0, speed="", eta="")
            append_log(job["id"], str(exc))
            append_log(job["id"], traceback.format_exc().splitlines()[-1])

    threading.Thread(target=_run, daemon=True).start()
    return get_job(job["id"]) or {}


def safe_path(root: Path, raw_name: str) -> Path:
    root_resolved = root.resolve()
    target = (root_resolved / unquote(raw_name)).resolve()
    if target != root_resolved and root_resolved not in target.parents:
        raise ValueError("非法文件路径")
    return target


class Handler(SimpleHTTPRequestHandler):
    server_version = "NetworkVideoLocalTool/0.1"

    def log_message(self, format: str, *args: Any) -> None:
        if os.environ.get("BILIBILI_HTTP_LOG") in {"1", "true", "yes"}:
            SERVER_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with SERVER_LOG_PATH.open("a", encoding="utf-8") as log_file:
                log_file.write(f"[{now_label()}] {format % args}\n")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path in {"/", "/index.html"}:
                self.serve_file(STATIC_DIR / "index.html")
            elif path.startswith("/static/"):
                self.serve_file(safe_path(STATIC_DIR, path.removeprefix("/static/")))
            elif path == "/api/check":
                self.send_json(dependency_report())
            elif path == "/api/jobs":
                self.send_json({"jobs": list_jobs()})
            elif path == "/api/batches":
                self.send_json({"batches": list_batches()})
            elif path.startswith("/api/jobs/"):
                job_id = path.rsplit("/", 1)[-1]
                job = get_job(job_id)
                if not job:
                    self.send_error_json(HTTPStatus.NOT_FOUND, "任务不存在")
                else:
                    self.send_json(job)
            elif path.startswith("/files/downloads/"):
                self.serve_file(safe_path(DOWNLOAD_DIR, path.removeprefix("/files/downloads/")), attachment=True)
            elif path.startswith("/files/transcripts/"):
                self.serve_file(safe_path(TRANSCRIPT_DIR, path.removeprefix("/files/transcripts/")), attachment=True)
            elif path.startswith("/files/uploads/"):
                self.serve_file(safe_path(UPLOAD_DIR, path.removeprefix("/files/uploads/")), attachment=True)
            else:
                self.send_error_json(HTTPStatus.NOT_FOUND, "页面不存在")
        except Exception as exc:
            self.send_error_json(HTTPStatus.BAD_REQUEST, str(exc))

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path.startswith("/api/jobs/"):
                job_id = path.rsplit("/", 1)[-1]
                with JOB_CANCEL_LOCK:
                    flag = JOB_CANCEL_FLAGS.get(job_id)
                if not flag:
                    self.send_error_json(HTTPStatus.NOT_FOUND, "任务不存在或已完成")
                    return
                flag.set()
                update_job(job_id, status="cancelled", stage="已取消", error="任务已被用户取消", percent=0, speed="", eta="")
                append_log(job_id, "用户请求停止任务")
                self.send_json({"ok": True, "jobId": job_id})
            else:
                self.send_error_json(HTTPStatus.NOT_FOUND, "接口不存在")
        except Exception as exc:
            self.send_error_json(HTTPStatus.BAD_REQUEST, str(exc))

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/jobs":
                job = start_job(self.read_json())
                self.send_json(job, status=HTTPStatus.ACCEPTED)
            elif parsed.path == "/api/batch/preview":
                preview = preview_batch(self.read_json())
                self.send_json(preview)
            elif parsed.path == "/api/batch/jobs":
                result = start_batch_jobs(self.read_json())
                self.send_json(result, status=HTTPStatus.ACCEPTED)
            elif parsed.path.startswith("/api/batches/") and parsed.path.endswith("/open"):
                batch_id = parsed.path.removeprefix("/api/batches/").removesuffix("/open").strip("/")
                open_batch_folder(batch_id)
                self.send_json({"ok": True})
            elif parsed.path == "/api/upload-transcribe":
                fields, files = self.parse_multipart_form()
                upload = files.get("file")
                if not upload:
                    raise ValueError("请先选择要转写的文件")
                job = start_upload_transcribe_job(
                    fields,
                    str(upload.get("filename") or "upload"),
                    bytes(upload.get("content") or b""),
                )
                self.send_json(job, status=HTTPStatus.ACCEPTED)
            elif parsed.path == "/api/batch/upload-transcribe":
                fields, files = self.parse_multipart_form()
                result = start_local_batch_transcribe_jobs(fields, files)
                self.send_json(result, status=HTTPStatus.ACCEPTED)
            elif parsed.path == "/api/cover-video":
                fields, files = self.parse_multipart_form()
                job = start_cover_video_job(fields, files)
                self.send_json(job, status=HTTPStatus.ACCEPTED)
            else:
                self.send_error_json(HTTPStatus.NOT_FOUND, "接口不存在")
        except Exception as exc:
            self.send_error_json(HTTPStatus.BAD_REQUEST, str(exc))

    def read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 512 * 1024:
            raise ValueError("请求体过大")
        body = self.rfile.read(length).decode("utf-8") if length else "{}"
        data = json.loads(body)
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return data

    def parse_multipart_form(self) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
        """Parse multipart/form-data using raw byte splitting to preserve UTF-8 filenames."""
        content_type = self.headers.get("Content-Type", "")
        if not content_type.startswith("multipart/form-data"):
            raise ValueError("需要 multipart/form-data 格式")
        length = int(self.headers.get("Content-Length", "0"))
        if length > 2 * 1024 * 1024 * 1024:
            raise ValueError("文件过大，最大 2 GB")
        body = self.rfile.read(length)

        # Extract boundary
        boundary: str | None = None
        for segment in content_type.split(";"):
            segment = segment.strip()
            if segment.lower().startswith("boundary="):
                boundary = segment[9:].strip().strip('"')
                break
        if not boundary:
            raise ValueError("Content-Type 中缺少 boundary 参数")

        delimiter = b"--" + boundary.encode("ascii")
        text_fields: dict[str, str] = {}
        files: dict[str, dict[str, Any]] = {}

        for raw_part in body.split(delimiter)[1:]:
            if raw_part[:2] == b"--":  # final boundary
                break
            if raw_part[:2] == b"\r\n":
                raw_part = raw_part[2:]
            if raw_part[-2:] == b"\r\n":
                raw_part = raw_part[:-2]
            if b"\r\n\r\n" not in raw_part:
                continue
            header_block, part_body = raw_part.split(b"\r\n\r\n", 1)

            # Parse headers as UTF-8 bytes directly (browsers send UTF-8 filenames)
            headers: dict[str, str] = {}
            for line in header_block.split(b"\r\n"):
                if b":" not in line:
                    continue
                hname_b, hval_b = line.split(b":", 1)
                hname = hname_b.strip().lower().decode("ascii", errors="replace")
                try:
                    hval = hval_b.strip().decode("utf-8")
                except UnicodeDecodeError:
                    hval = hval_b.strip().decode("latin-1")
                headers[hname] = hval

            disp = headers.get("content-disposition", "")
            if not disp:
                continue
            params: dict[str, str] = {}
            for chunk in disp.split(";"):
                chunk = chunk.strip()
                if "=" in chunk:
                    key, val = chunk.split("=", 1)
                    params[key.strip().lower()] = val.strip().strip('"')

            name = params.get("name", "")
            if "filename*" in params or "filename" in params:
                filename = ""
                if "filename*" in params:
                    raw = params["filename*"]
                    parts_5987 = raw.split("'", 2)
                    if len(parts_5987) == 3:
                        charset_5987, _lang, encoded = parts_5987
                        try:
                            filename = unquote(encoded, encoding=charset_5987 or "utf-8")
                        except Exception:
                            filename = unquote(encoded)
                    else:
                        filename = unquote(raw)
                else:
                    filename = params["filename"]
                files[name or "file"] = {
                    "filename": filename,
                    "content": part_body,
                    "contentType": headers.get("content-type", ""),
                }
            elif name:
                text_fields[name] = part_body.decode("utf-8", errors="replace")
        return text_fields, files

    def send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_error_json(self, status: HTTPStatus, message: str) -> None:
        self.send_json({"error": message}, status=status)

    def serve_file(self, path: Path, attachment: bool = False) -> None:
        if not path.exists() or not path.is_file():
            self.send_error_json(HTTPStatus.NOT_FOUND, "文件不存在")
            return
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Cache-Control", "no-store")
        if attachment:
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(path.name)}")
        self.end_headers()
        with path.open("rb") as file_obj:
            shutil.copyfileobj(file_obj, self.wfile)


def run_server(host: str, port: int) -> None:
    ensure_dirs()
    server = ThreadingHTTPServer((host, port), Handler)
    url_host = "127.0.0.1" if host in {"", "0.0.0.0"} else host
    print(f"网络视频本地处理台已启动：http://{url_host}:{port}")
    print(f"下载目录：{DOWNLOAD_DIR.resolve()}")
    print(f"转写目录：{TRANSCRIPT_DIR.resolve()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        server.server_close()


def run_cli(args: argparse.Namespace) -> int:
    payload = {
        "url": args.url,
        "quality": args.quality,
        "transcribe": args.transcribe,
        "cookiesBrowser": args.cookies_browser,
        "modelSize": args.model_size,
        "language": args.language,
        "confirmRights": True,
    }
    job = create_job(normalized_payload(payload))
    run_job(job["id"], normalized_payload(payload))
    result = get_job(job["id"]) or {}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") == "done" else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="网络视频本地下载与转文字工具")
    parser.add_argument("--host", default="127.0.0.1", help="Web 服务监听地址")
    parser.add_argument("--port", type=int, default=8765, help="Web 服务端口")
    parser.add_argument("--url", help="直接下载的网络视频链接；不传则启动 Web 页面")
    parser.add_argument("--quality", default="best", choices=sorted(QUALITY_FORMATS), help="下载清晰度")
    parser.add_argument("--transcribe", action="store_true", help="下载后转文字")
    parser.add_argument("--cookies-browser", default="none", choices=sorted(COOKIE_BROWSERS), help="读取浏览器 Cookie")
    parser.add_argument("--model-size", default="small", choices=sorted(MODEL_SIZES), help="Whisper 模型")
    parser.add_argument("--language", default="", choices=sorted(LANGUAGES), help="转写语言，留空自动识别")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dirs()
    if args.url:
        return run_cli(args)
    run_server(args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())