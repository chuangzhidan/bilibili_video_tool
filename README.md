# 网络视频本地处理台

这是一个本地运行的小工具：在网页里粘贴 yt-dlp 支持的视频页面链接，可以下载到本机，也可以在下载后用 Whisper 转成文字和 SRT 字幕。页面也支持上传一段音频和一张封面图，合成为一个可发布的视频文件。

站点支持跟随 `yt-dlp` 的 extractor 能力，包括 YouTube、Bilibili、Vimeo、Pornhub 等常见视频站。单个视频会直接创建任务；播放列表、合集、频道等链接会先尝试批量预览，可勾选其中一部分再下载或转写。不要复制 GitHub 上零散站点项目里的解析代码，优先升级 `yt-dlp` 获取维护过的站点适配。

请只处理你拥有授权、自己发布、或明确允许下载与转写的视频内容。工具不绕过 DRM、付费墙或平台访问限制；需要登录才能看的公开视频，可以选择读取本机浏览器 Cookie。

## 安装

```bash
cd /Users/chuangzhidian/Documents/bilibili_video_tool
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
brew install ffmpeg aria2
```

`aria2` 用于磁力链接下载（可选）。若未安装，磁力链接功能不可用。
```

如果某个网站突然解析失败，通常先更新下载器：

```bash
python -m pip install -U yt-dlp
```

`faster-whisper` 首次转写会下载模型文件。`base` 模型速度较快，`small` 更稳一些，长视频建议先用 `base` 测试。

## 启动网页

```bash
cd /Users/chuangzhidian/Documents/bilibili_video_tool
source .venv/bin/activate
python app.py
```

打开：<http://127.0.0.1:8765>

生成文件默认放在：

- `downloads/`：视频文件
- `transcripts/`：转写文本和 SRT 字幕

## 音频封面合成视频

在页面选择“音频封面成视频”，上传音频文件和封面图片，选择横屏 1080p、横屏 720p 或方形 1080 × 1080，然后开始处理。生成的 MP4 会出现在任务列表里，也会保存到 `downloads/`。

常见音频格式支持 `mp3`、`m4a`、`aac`、`wav`、`flac`、`ogg`、`opus`、`wma`、`aiff`；封面图片支持 `jpg`、`png`、`webp`、`bmp`。该功能依赖 `ffmpeg`。

## 浏览器插件 MVP

Chrome/Edge 可以加载 `browser_extension/` 作为未打包扩展。插件会读取当前标签页链接，并打开本地处理台自动填入链接。

加载方式：打开 `chrome://extensions` 或 `edge://extensions`，开启开发者模式，选择“加载已解压的扩展程序”，选择本项目的 `browser_extension/` 目录。

## 命令行用法

只下载：

```bash
python app.py --url "https://www.example.com/video/..." --quality 720
```

下载后转文字：

```bash
python app.py --url "https://www.example.com/video/..." --quality 720 --transcribe --model-size base --language zh
```

如果视频需要登录状态：

```bash
python app.py --url "https://www.example.com/video/..." --cookies-browser chrome
```

## 常见问题

- 页面提示缺少 `yt-dlp`：运行 `python -m pip install -r requirements.txt`。
- 页面提示缺少 `ffmpeg`：macOS 运行 `brew install ffmpeg`。
- 高画质下载失败：选择浏览器 Cookie，或把清晰度改成 720p/480p。
- 转写很慢：换成 `tiny` 或 `base` 模型；长视频转写本来会占用较多 CPU。