const form = document.querySelector("#jobForm");
const jobsNode = document.querySelector("#jobs");
const batchesSection = document.querySelector("#batchesSection");
const batchesNode = document.querySelector("#batches");
const messageNode = document.querySelector("#message");
const envList = document.querySelector("#envList");
const envSummary = document.querySelector("#envSummary");
const installHint = document.querySelector("#installHint");
const jobCount = document.querySelector("#jobCount");
const batchCount = document.querySelector("#batchCount");
const refreshButton = document.querySelector("#refreshButton");
const localFileInput = document.querySelector("#localFile");
const localFolderInput = document.querySelector("#localFolder");
const batchDialog = document.querySelector("#batchDialog");
const batchTitle = document.querySelector("#batchTitle");
const batchSummary = document.querySelector("#batchSummary");
const batchList = document.querySelector("#batchList");
const batchSelectedCount = document.querySelector("#batchSelectedCount");
const batchStartButton = document.querySelector("#batchStart");
const batchConcurrencyInput = document.querySelector("#batchConcurrency");
const batchOpenWhenDone = document.querySelector("#batchOpenWhenDone");
const batchMergeTranscripts = document.querySelector("#batchMergeTranscripts");
const batchMergeWrap = document.querySelector("#batchMergeWrap");
const batchCloseButton = document.querySelector("#batchClose");
const batchCancelButton = document.querySelector("#batchCancel");
const batchSelectAllButton = document.querySelector("#batchSelectAll");
const batchSelectNoneButton = document.querySelector("#batchSelectNone");
const batchRangeInput = document.querySelector("#batchRange");
const batchApplyRangeButton = document.querySelector("#batchApplyRange");
const batchSearchInput = document.querySelector("#batchSearch");
const batchNumFilterInput = document.querySelector("#batchNumFilter");
const batchSearchInfo = document.querySelector("#batchSearchInfo");
const batchLoadMoreWrap = document.querySelector("#batchLoadMoreWrap");
const batchLoadMoreButton = document.querySelector("#batchLoadMore");
const batchModeInputs = Array.from(document.querySelectorAll('input[name="batchMode"]'));
const localMediaSuffixes = new Set([".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg", ".opus", ".wma", ".aiff", ".aif", ".mp4", ".mkv", ".webm", ".mov", ".m4v"]);
const submitLabels = {
  download: "开始下载",
  transcribe: "下载并转文字",
  local: "选择后转文字",
  "cover-video": "合成视频",
};

const pollers = new Map();
let pendingBatch = null;

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "请求失败");
  }
  return data;
}

function showMessage(text, tone = "error") {
  messageNode.textContent = text;
  messageNode.hidden = !text;
  messageNode.dataset.tone = tone;
}

function ensureConfirmedRights() {
  if (!document.querySelector("#confirmRights").checked) {
    throw new Error("请先确认你拥有下载、转写或合成这些内容的授权");
  }
}

function setControlGroup(selector, visible) {
  document.querySelectorAll(selector).forEach((node) => {
    node.hidden = !visible;
    // 不修改 disabled 状态，避免影响 FormData 与 fieldset 冒泡行为
  });
}

function updateSubmitButtonLabel() {
  const submitButton = form.querySelector("button[type='submit']");
  if (!submitButton || submitButton.dataset.busy === "true") return;
  submitButton.textContent = submitLabels[currentMode()] || "开始处理";
}

function postMultipartJson(path, formData, onUploadProgress) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", path);
    request.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable && onUploadProgress) {
        onUploadProgress(event.loaded, event.total);
      }
    });
    request.addEventListener("load", () => {
      let data = {};
      if (request.responseText) {
        try {
          data = JSON.parse(request.responseText);
        } catch (_) {
          reject(new Error("服务器返回内容无法解析"));
          return;
        }
      }
      if (request.status >= 200 && request.status < 300) {
        resolve(data);
      } else {
        reject(new Error(data.error || `请求失败（${request.status}）`));
      }
    });
    request.addEventListener("error", () => reject(new Error("网络请求失败")));
    request.addEventListener("abort", () => reject(new Error("请求已取消")));
    request.send(formData);
  });
}

function uploadPercentText(loaded, total) {
  if (!total) return "正在上传";
  return `正在上传 ${Math.max(0, Math.min(100, Math.round((loaded / total) * 100)))}%`;
}

function formatDuration(seconds) {
  const total = Number(seconds || 0);
  if (!total) return "";
  const minutes = Math.floor(total / 60);
  const rest = Math.round(total % 60).toString().padStart(2, "0");
  return `${minutes}:${rest}`;
}

function canPreviewRemoteBatch(value) {
  try {
    const url = new URL(value);
    return ["http:", "https:"].includes(url.protocol) && Boolean(url.hostname);
  } catch (_) {
    return false;
  }
}

function selectedOutputFormats() {
  const formats = Array.from(document.querySelectorAll('input[name="outputFormat"]:checked'))
    .map((node) => node.value);
  if (!formats.length) throw new Error("请至少选择一种输出格式");
  return formats;
}

function selectedDocxStyle() {
  return {
    docxFont: document.querySelector("#docxFont")?.value || "Songti SC",
    docxFontSize: document.querySelector("#docxFontSize")?.value || "小四",
  };
}

function selectedDiarizeOptions() {
  return {
    diarize: Boolean(document.querySelector("#diarize")?.checked),
    numSpeakers: document.querySelector("#numSpeakers")?.value || "",
    deleteVideoAfterTranscribe: Boolean(document.querySelector("#deleteVideoAfterTranscribe")?.checked),
  };
}

function selectedAudioOptions() {
  return {
    extractAudio: Boolean(document.querySelector("#extractAudio")?.checked),
    audioFormat: document.querySelector("#audioFormat")?.value || "mp3",
    keepVideo: Boolean(document.querySelector("#keepVideo")?.checked),
  };
}

function fileSuffix(name) {
  const index = String(name || "").lastIndexOf(".");
  return index >= 0 ? String(name).slice(index).toLowerCase() : "";
}

function collectLocalFiles() {
  const allFiles = [
    ...Array.from(localFileInput?.files || []),
    ...Array.from(localFolderInput?.files || []),
  ];
  const seen = new Set();
  return allFiles
    .filter((file) => localMediaSuffixes.has(fileSuffix(file.name)))
    .sort((left, right) => (left.webkitRelativePath || left.name).localeCompare(right.webkitRelativePath || right.name, "zh-Hans-CN"))
    .filter((file) => {
      const key = `${file.webkitRelativePath || file.name}:${file.size}:${file.lastModified}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
}

function parseRangeSelection(text, max) {
  const selected = new Set();
  String(text || "").split(/[,，\s]+/).forEach((part) => {
    if (!part) return;
    const range = part.match(/^(\d+)(?:\s*[-~－—]\s*(\d+))?$/);
    if (!range) return;
    const rawStart = Number(range[1]);
    const rawEnd = Number(range[2] || range[1]);
    const low = Math.min(rawStart, rawEnd);
    const high = Math.max(rawStart, rawEnd);
    if (high < 1 || low > max) return;
    const start = Math.max(1, low);
    const end = Math.min(max, high);
    for (let index = start; index <= end; index += 1) {
      selected.add(index - 1);
    }
  });
  return selected;
}

function applyBatchRangeSelection() {
  const boxes = Array.from(batchList.querySelectorAll("input[type='checkbox']"));
  const selected = parseRangeSelection(batchRangeInput.value, boxes.length);
  if (!selected.size) {
    showMessage("请输入有效范围，例如 1-20 或 30-70", "error");
    return;
  }
  boxes.forEach((node, index) => { node.checked = selected.has(index); });
  updateBatchSelectedCount();
}

function selectedBatchItems() {
  if (!pendingBatch) return [];
  return Array.from(batchList.querySelectorAll("input[type='checkbox']:checked"))
    .map((node) => pendingBatch.items[Number(node.dataset.index)])
    .filter(Boolean);
}

// 当前搜索过滤下“可见”的复选框——全选/清空只作用于这些，便于“搜索后仅选匹配项”。
function visibleBatchCheckboxes() {
  return Array.from(
    batchList.querySelectorAll(".batch-item:not(.batch-item-hidden) input[type='checkbox']"),
  );
}

// 解析序号筛选表达式，如 "153, 5-20" → [[153,153],[5,20]]；空/无效返回 []。
function parseNumberRanges(value) {
  const ranges = [];
  (value || "").split(/[,，]/).forEach((part) => {
    const s = part.trim();
    const m = s.match(/^(\d+)\s*[-–~]\s*(\d+)$/);
    if (m) {
      const a = Number(m[1]);
      const b = Number(m[2]);
      ranges.push([Math.min(a, b), Math.max(a, b)]);
    } else if (/^\d+$/.test(s)) {
      const n = Number(s);
      ranges.push([n, n]);
    }
  });
  return ranges;
}

// 按标题子串 + 列表序号过滤（两者同时生效）；隐藏不匹配行但保留其勾选状态。
function filterBatchList() {
  const query = (batchSearchInput.value || "").trim().toLowerCase();
  const numRanges = parseNumberRanges(batchNumFilterInput.value);
  const rows = batchList.querySelectorAll(".batch-item");
  let shown = 0;
  rows.forEach((row) => {
    const title = (row.querySelector("strong")?.textContent || "").toLowerCase();
    const order = Number(row.querySelector(".batch-order")?.textContent) || 0;
    const titleMatch = !query || title.includes(query);
    const numMatch = !numRanges.length || numRanges.some(([lo, hi]) => order >= lo && order <= hi);
    const match = titleMatch && numMatch;
    row.classList.toggle("batch-item-hidden", !match);
    if (match) shown += 1;
  });
  const active = query || numRanges.length;
  batchSearchInfo.textContent = active ? `匹配 ${shown} / ${rows.length} 个` : "";
}

function currentBatchMode() {
  return batchModeInputs.find((node) => node.checked)?.value || "download";
}

function setBatchMode(transcribe) {
  const value = transcribe ? "transcribe" : "download";
  batchModeInputs.forEach((node) => { node.checked = node.value === value; });
  syncBatchMode();
}

function syncBatchMode() {
  const isLocal = pendingBatch?.kind === "local";
  batchModeInputs.forEach((node) => {
    node.disabled = isLocal && node.value === "download";
    if (isLocal && node.value === "transcribe") node.checked = true;
  });
  const transcribe = currentBatchMode() === "transcribe";
  batchMergeTranscripts.disabled = !transcribe;
  batchMergeWrap.classList.toggle("disabled", !transcribe);
  if (!transcribe) batchMergeTranscripts.checked = false;
  updateBatchSelectedCount();
}

function updateBatchSelectedCount() {
  const count = selectedBatchItems().length;
  batchSelectedCount.textContent = `${count} 个已选`;
  batchStartButton.disabled = count === 0;
  if (pendingBatch) {
    const verb = currentBatchMode() === "transcribe" ? "转写选中的" : "下载选中的";
    const label = pendingBatch.kind === "local" ? "文件" : "视频";
    batchStartButton.textContent = count ? `${verb} ${count} 个${label}` : "开始批量处理";
  }
}

function closeBatchDialog() {
  pendingBatch = null;
  batchRangeInput.value = "";
  batchSearchInput.value = "";
  batchNumFilterInput.value = "";
  batchSearchInfo.textContent = "";
  batchDialog.hidden = true;
  document.body.classList.remove("modal-open");
}

function batchItemRowHtml(item, index, checked) {
  const order = String(item.index || index + 1).padStart(2, "0");
  const duration = formatDuration(item.duration);
  const size = item.size ? `${(item.size / 1024 / 1024).toFixed(1)} MB` : "";
  const meta = [duration, size, item.id].filter(Boolean).join(" · ");
  return `
      <label class="batch-item">
        <input type="checkbox" data-index="${index}" ${checked ? "checked" : ""} />
        <span class="batch-order">${escapeHtml(order)}</span>
        <span class="batch-copy">
          <strong title="${escapeHtml(item.title)}">${escapeHtml(item.title)}</strong>
          <span class="batch-meta">${escapeHtml(meta || item.url)}</span>
        </span>
      </label>
    `;
}

function updateBatchDialogSummary() {
  if (!pendingBatch) return;
  const items = pendingBatch.items;
  const itemLabel = pendingBatch.kind === "local" ? "文件" : "视频";
  let summary = "";
  if (pendingBatch.matchedUp?.uname) {
    summary += `已匹配 UP主：${pendingBatch.matchedUp.uname}`;
    if (pendingBatch.multiCandidate) summary += "（如非此人，请改用其主页链接）";
    summary += "。";
  }
  if (pendingBatch.total) {
    summary += `共 ${pendingBatch.total} 个${itemLabel}，已加载 ${items.length} 个`;
    if (pendingBatch.hasMore) summary += "（点下方「加载更多」继续）";
    summary += "。";
  } else {
    summary += `解析到 ${items.length} 个${itemLabel}。`;
  }
  summary += pendingBatch.bulk
    ? "数量较多，已默认不勾选——可按标题搜索、用「范围」框（如 1-20）选择，或手动勾选。"
    : "可只勾选需要处理的条目。";
  batchSummary.textContent = summary;
  batchLoadMoreWrap.hidden = !pendingBatch.hasMore;
}

function showBatchDialog(preview, payload, options = {}) {
  const items = preview.items || [];
  const bulk = items.length > 50;
  pendingBatch = {
    payload,
    items,
    batchTitle: preview.batchTitle || "视频合集",
    kind: options.kind || "remote",
    files: options.files || [],
    sourceUrl: preview.sourceUrl || payload.url,
    total: preview.total || 0,
    hasMore: Boolean(preview.hasMore),
    matchedUp: preview.matchedUp || null,
    multiCandidate: (preview.candidates?.length || 0) > 1,
    bulk,
  };
  batchTitle.textContent = pendingBatch.batchTitle;
  batchConcurrencyInput.value = "4";
  batchOpenWhenDone.checked = true;
  batchMergeTranscripts.checked = Boolean(payload.transcribe);
  batchRangeInput.value = "";
  batchSearchInput.value = "";
  batchNumFilterInput.value = "";
  batchSearchInfo.textContent = "";
  batchList.innerHTML = items.map((item, index) => batchItemRowHtml(item, index, !bulk)).join("");
  updateBatchDialogSummary();
  batchDialog.hidden = false;
  document.body.classList.add("modal-open");
  setBatchMode(Boolean(payload.transcribe));
}

async function loadMoreBatch() {
  if (!pendingBatch || !pendingBatch.hasMore) return;
  batchLoadMoreButton.disabled = true;
  batchLoadMoreButton.textContent = "加载中…";
  try {
    const preview = await api("/api/batch/preview", {
      method: "POST",
      body: JSON.stringify({
        ...pendingBatch.payload,
        url: pendingBatch.sourceUrl,
        offset: pendingBatch.items.length,
      }),
    });
    const more = preview.items || [];
    const base = pendingBatch.items.length;
    pendingBatch.items = pendingBatch.items.concat(more);
    pendingBatch.total = preview.total || pendingBatch.total;
    pendingBatch.hasMore = Boolean(preview.hasMore);
    // 追加新行（沿用大列表的默认勾选策略）
    const html = more.map((item, i) => batchItemRowHtml(item, base + i, !pendingBatch.bulk)).join("");
    batchList.insertAdjacentHTML("beforeend", html);
    filterBatchList();  // 新加载的行也遵循当前搜索过滤
    updateBatchDialogSummary();
    updateBatchSelectedCount();
  } catch (error) {
    showMessage(error.message);
  } finally {
    batchLoadMoreButton.disabled = false;
    batchLoadMoreButton.textContent = "加载更多";
  }
}

async function startSelectedBatch() {
  if (!pendingBatch) return;
  showMessage("");
  const items = selectedBatchItems();
  if (!items.length) {
    updateBatchSelectedCount();
    showMessage("请先勾选条目，或在上方「范围」框输入如 1-20 后点应用再开始。", "error");
    return;
  }
  batchStartButton.disabled = true;
  const transcribe = currentBatchMode() === "transcribe";
  try {
    ensureConfirmedRights();
    let result;
    if (pendingBatch.kind === "local") {
      const formData = new FormData();
      formData.append("modelSize", pendingBatch.payload.modelSize);
      formData.append("asrEngine", pendingBatch.payload.asrEngine || "sensevoice");
      formData.append("asrContext", pendingBatch.payload.asrContext || "");
      formData.append("language", pendingBatch.payload.language);
      formData.append("outputFormats", JSON.stringify(pendingBatch.payload.outputFormats));
      formData.append("docxFont", pendingBatch.payload.docxFont || "Songti SC");
      formData.append("docxFontSize", pendingBatch.payload.docxFontSize || "小四");
      formData.append("diarize", pendingBatch.payload.diarize ? "true" : "false");
      formData.append("numSpeakers", pendingBatch.payload.numSpeakers || "");
      formData.append("deleteVideoAfterTranscribe", pendingBatch.payload.deleteVideoAfterTranscribe ? "true" : "false");
      formData.append("batchTitle", pendingBatch.batchTitle);
      formData.append("openWhenDone", batchOpenWhenDone.checked ? "true" : "false");
      formData.append("mergeTranscripts", transcribe && batchMergeTranscripts.checked ? "true" : "false");
      formData.append("confirmRights", pendingBatch.payload.confirmRights ? "true" : "false");
      items.forEach((item, index) => {
        const file = pendingBatch.files[item.fileIndex];
        formData.append(`file${index}`, file, file.webkitRelativePath || file.name);
      });
      showMessage(`正在上传 ${items.length} 个文件，上传完成后会自动创建转写任务。`, "info");
      batchStartButton.textContent = "正在上传 0%";
      result = await postMultipartJson("/api/batch/upload-transcribe", formData, (loaded, total) => {
        const text = uploadPercentText(loaded, total);
        batchStartButton.textContent = text;
        showMessage(`${text}，请保持页面打开。`, "info");
      });
    } else {
      showMessage("正在创建批量任务。", "info");
      batchStartButton.textContent = "正在创建任务";
      const batchConcurrency = Math.max(1, Math.min(16, Number(batchConcurrencyInput.value || 4)));
      result = await api("/api/batch/jobs", {
        method: "POST",
        body: JSON.stringify({
          ...pendingBatch.payload,
          transcribe,
          batchTitle: pendingBatch.batchTitle,
          batchConcurrency,
          openWhenDone: Boolean(batchOpenWhenDone.checked),
          mergeTranscripts: transcribe && Boolean(batchMergeTranscripts.checked),
          items,
        }),
      });
    }
    closeBatchDialog();
    await Promise.all([loadBatches(), loadJobs()]);
    (result.jobs || []).forEach((job) => pollJob(job.id));
    const mergeText = transcribe && batchMergeTranscripts.checked ? "转写完成后会生成总文档。" : "";
    const suffix = batchOpenWhenDone.checked ? "完成后会自动打开该文件夹。" : "可以在批次卡片中打开文件夹。";
    showMessage(`已创建 ${result.jobs?.length || 0} 个批量任务，输出目录：${result.outputDir}。${mergeText}${suffix}`, "info");
  } catch (error) {
    showMessage(error.message);
    batchStartButton.disabled = false;
    updateBatchSelectedCount();
  }
}

function dependencyItem(label, ok, optional = false) {
  const cls = ok ? "ok" : (optional ? "optional" : "missing");
  const text = ok ? "已就绪" : (optional ? "可选" : "缺少");
  return `
    <div class="env-item">
      <span>${escapeHtml(label)}</span>
      <span class="badge ${cls}">${text}</span>
    </div>
  `;
}

async function loadEnv() {
  const report = await api("/api/check");
  const downloadReady = Boolean(report.ytDlp && report.ffmpeg);
  const composeReady = Boolean(report.composeReady ?? report.ffmpeg);
  const transcribeReady = Boolean(report.transcribeReady);
  envSummary.textContent = downloadReady ? "下载就绪" : (composeReady ? "合成可用" : "需安装依赖");
  envSummary.className = `env-pill ${downloadReady || composeReady ? "ok" : "warn"}`;
  const svLabel = report.senseVoiceReady
    ? "SenseVoice Small ★（本地就绪）"
    : (report.sherpaOnnx ? "SenseVoice Small ★（模型未下载）" : "SenseVoice Small ★（未安装）");
  envList.innerHTML = [
    dependencyItem("yt-dlp", report.ytDlp),
    dependencyItem("ffmpeg", report.ffmpeg),
    dependencyItem("aria2 (磁力下载)", report.aria2, !report.aria2),
    dependencyItem(svLabel, report.senseVoiceReady, !report.senseVoiceReady),
    dependencyItem("faster-whisper", report.fasterWhisper, !report.fasterWhisper),
    dependencyItem(report.mlxWhisperEnabled ? "mlx-whisper（已启用）" : "mlx-whisper（默认关闭）", report.mlxWhisper, true),
    dependencyItem("openai-whisper", report.openaiWhisper, true),
  ].join("");

  if (!downloadReady || !transcribeReady) {
    installHint.hidden = false;
    installHint.innerHTML = `
      <strong>安装命令</strong><br />
      python -m pip install -r requirements.txt<br />
      brew install ffmpeg<br />
      <span>推荐：SenseVoice（sherpa-onnx + 本地模型文件）；备选：faster-whisper。</span>
    `;
  } else {
    installHint.hidden = true;
  }
}

function statusText(job) {
  const map = {
    queued: "排队中",
    running: "处理中",
    done: "完成",
    error: "失败",
    cancelled: "已取消",
  };
  return map[job.status] || job.status;
}

function batchStatusText(batch) {
  const map = {
    queued: "等待中",
    running: "处理中",
    done: "全部完成",
    error: "有失败",
    cancelled: "已取消",
  };
  return map[batch.status] || batch.status;
}

function renderBatch(batch) {
  const percent = Math.max(0, Math.min(100, Number(batch.percent || 0)));
  const modeText = batch.transcribe ? "下载后转文字" : "仅下载";
  const failed = Number(batch.errorCount || 0);
  const cancelled = Number(batch.cancelledCount || 0);
  const mergeText = batch.mergeTranscripts
    ? (batch.combinedMdPath ? "总文档已生成" : "合并总文档")
    : "";
  const meta = [
    modeText,
    batch.concurrency ? `并发 ${batch.concurrency}` : "",
    mergeText,
    `${batch.doneCount || 0}/${batch.total || 0} 完成`,
    failed ? `${failed} 失败` : "",
    cancelled ? `${cancelled} 已取消` : "",
    `${Math.round(percent)}%`,
  ].filter(Boolean).join(" · ");
  return `
    <article class="batch-run">
      <div class="batch-run-head">
        <div class="batch-run-title" title="${escapeHtml(batch.title)}">${escapeHtml(batch.title)}</div>
        <span class="badge ${batch.status === "error" ? "missing" : "ok"}">${escapeHtml(batchStatusText(batch))}</span>
      </div>
      <div class="batch-run-meta"><span>${escapeHtml(meta)}</span><span>${escapeHtml(batch.stage || "")}</span></div>
      <div class="progress-track" aria-label="批次总进度">
        <div class="progress-bar" style="width: ${percent}%"></div>
      </div>
      <div class="batch-run-actions">
        <button class="secondary batch-open" type="button" data-batch-id="${escapeHtml(batch.id)}">打开文件夹</button>
      </div>
      <div class="batch-run-path">${escapeHtml(batch.outputDir || "")}</div>
    </article>
  `;
}

function renderJob(job) {
  const percent = Math.max(0, Math.min(100, Number(job.percent || 0)));
  const title = job.title || job.url;
  const batchLabel = job.batchId ? `批次 ${job.batchIndex || ""}`.trim() : "";
  const meta = [batchLabel, statusText(job), job.stage, job.speed, job.eta].filter(Boolean).join(" · ");
  const links = job.batchId ? "" : [
    job.videoUrl ? `<a href="${escapeHtml(job.videoUrl)}">下载视频</a>` : "",
    job.audioUrl ? `<a href="${escapeHtml(job.audioUrl)}">下载音频</a>` : "",
    job.transcriptUrl ? `<a href="${escapeHtml(job.transcriptUrl)}">带时间戳</a>` : "",
    job.plainUrl ? `<a href="${escapeHtml(job.plainUrl)}">纯文本</a>` : "",
    job.srtUrl ? `<a href="${escapeHtml(job.srtUrl)}">SRT字幕</a>` : "",
    job.mdUrl ? `<a href="${escapeHtml(job.mdUrl)}">Markdown</a>` : "",
    job.docxUrl ? `<a href="${escapeHtml(job.docxUrl)}">Word</a>` : "",
    job.pdfUrl ? `<a href="${escapeHtml(job.pdfUrl)}">PDF</a>` : "",
  ].filter(Boolean).join("");
  const paths = job.batchId ? "" : [job.videoPath, job.transcriptPath, job.srtPath].filter(Boolean)
    .map((path) => `<div class="job-path">${escapeHtml(path)}</div>`).join("");
  const logs = (job.logs || []).slice(-80).map((item) => (
    `<div class="log-line">[${escapeHtml(item.time)}] ${escapeHtml(item.message)}</div>`
  )).join("");
  const stopBtn = (job.status === "queued" || job.status === "running")
    ? `<button class="danger job-stop" type="button" data-job-id="${escapeHtml(job.id)}">⏹ 停止</button>`
    : "";

  return `
    <article class="job">
      <div class="job-head">
        <div class="job-title" title="${escapeHtml(title)}">${escapeHtml(title)}</div>
        <span class="badge ${job.status === "error" ? "missing" : job.status === "cancelled" ? "missing" : "ok"}">${escapeHtml(statusText(job))}</span>
      </div>
      <div class="job-meta"><span>${escapeHtml(meta)}</span><span>${Math.round(percent)}%</span></div>
      <div class="progress-track" aria-label="处理进度">
        <div class="progress-bar" style="width: ${percent}%"></div>
      </div>
      ${job.error ? `<div class="message">${escapeHtml(job.error)}</div>` : ""}
      ${stopBtn}
      ${links ? `<div class="links">${links}</div>` : ""}
      ${paths}
      ${logs ? `<div class="logs">${logs}</div>` : ""}
    </article>
  `;
}

async function loadJobs() {
  const data = await api("/api/jobs");
  const jobs = data.jobs || [];
  jobCount.textContent = `${jobs.length} 个任务`;
  jobsNode.innerHTML = jobs.length ? jobs.map(renderJob).join("") : `<div class="empty">暂无任务</div>`;
  for (const job of jobs) {
    if ((job.status === "queued" || job.status === "running") && !pollers.has(job.id)) {
      pollJob(job.id);
    }
  }
}

async function loadBatches() {
  const data = await api("/api/batches");
  const batches = data.batches || [];
  batchesSection.hidden = batches.length === 0;
  batchCount.textContent = `${batches.length} 个批次`;
  batchesNode.innerHTML = batches.map(renderBatch).join("");
}

async function openBatchFolder(batchId) {
  await api(`/api/batches/${batchId}/open`, { method: "POST" });
  showMessage("已打开批次文件夹。", "info");
}

function pollJob(jobId) {
  let fails = 0;
  let notifiedDisconnect = false;
  const timer = window.setInterval(async () => {
    try {
      const job = await api(`/api/jobs/${jobId}`);
      // 重连成功：清除"重连中"提示
      if (notifiedDisconnect) {
        showMessage("已重新连接服务器。", "info");
        notifiedDisconnect = false;
      }
      fails = 0;
      await Promise.all([loadBatches(), loadJobs()]);
      if (job.status === "done" || job.status === "error" || job.status === "cancelled") {
        window.clearInterval(timer);
        pollers.delete(jobId);
      }
    } catch (error) {
      // 瞬时网络抖动（页面刷新、转写吃满 CPU 时偶发）：不放弃，自动重连，
      // 持续约 6 秒后提示一次"重连中"，连接恢复会自动接着更新进度
      fails += 1;
      if (fails >= 4 && !notifiedDisconnect) {
        notifiedDisconnect = true;
        showMessage("与服务器连接中断，正在自动重连…任务可能仍在后台运行。", "error");
      }
    }
  }, 1500);
  pollers.set(jobId, timer);
}

function currentMode() {
  const checked = Array.from(form.querySelectorAll('input[name="mode"]')).find((r) => r.checked);
  return checked?.value || "download";
}

function setMode(mode) {
  const radio = Array.from(form.querySelectorAll('input[name="mode"]'))
    .find((node) => node.value === mode);
  if (radio) radio.checked = true;
}

function applyLaunchParams() {
  const params = new URLSearchParams(window.location.search);
  const launchUrl = params.get("url");
  const launchMode = params.get("mode");
  const launchModelSize = params.get("modelSize");
  if (["download", "transcribe", "local", "cover-video"].includes(launchMode)) {
    setMode(launchMode);
  }
  if (launchModelSize) {
    const modelSelect = document.querySelector("#modelSize");
    if (Array.from(modelSelect.options).some((item) => item.value === launchModelSize)) {
      modelSelect.value = launchModelSize;
    }
  }
  if (launchUrl) {
    document.querySelector("#url").value = launchUrl;
    if (!launchMode) setMode("transcribe");
    showMessage("已带入当前页面链接，可直接开始处理。", "info");
  }
  syncTranscribeFields();
  if (launchUrl || launchMode || launchModelSize) {
    window.history.replaceState(null, "", window.location.pathname);
  }
}

function syncTranscribeFields() {
  const mode = currentMode();
  const isDownload = mode === "download";
  const isRemoteTranscribe = mode === "transcribe";
  const isLocal = mode === "local";
  const isCompose = mode === "cover-video";
  const hasRemoteSource = isDownload || isRemoteTranscribe;
  const hasTranscribe = isRemoteTranscribe || isLocal;
  setControlGroup(".remote-only", hasRemoteSource);
  setControlGroup(".download-only", hasRemoteSource);
  setControlGroup(".local-only", isLocal);
  setControlGroup(".transcribe-only", hasTranscribe);
  setControlGroup(".compose-only", isCompose);
  updateSubmitButtonLabel();
}

form.addEventListener("change", syncTranscribeFields);

batchList.addEventListener("change", updateBatchSelectedCount);
batchModeInputs.forEach((node) => node.addEventListener("change", syncBatchMode));
batchMergeTranscripts.addEventListener("change", updateBatchSelectedCount);
batchSelectAllButton.addEventListener("click", () => {
  // 有搜索时仅全选匹配项；无搜索时可见=全部，行为不变
  visibleBatchCheckboxes().forEach((node) => { node.checked = true; });
  updateBatchSelectedCount();
});
batchSelectNoneButton.addEventListener("click", () => {
  visibleBatchCheckboxes().forEach((node) => { node.checked = false; });
  updateBatchSelectedCount();
});
batchApplyRangeButton.addEventListener("click", applyBatchRangeSelection);
batchSearchInput.addEventListener("input", filterBatchList);
batchNumFilterInput.addEventListener("input", filterBatchList);
[batchSearchInput, batchNumFilterInput].forEach((node) => {
  node.addEventListener("keydown", (event) => {
    if (event.key === "Enter") event.preventDefault();
  });
});
batchLoadMoreButton.addEventListener("click", loadMoreBatch);
batchRangeInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    applyBatchRangeSelection();
  }
});
batchCloseButton.addEventListener("click", closeBatchDialog);
batchCancelButton.addEventListener("click", closeBatchDialog);
batchStartButton.addEventListener("click", startSelectedBatch);

batchesNode.addEventListener("click", async (event) => {
  const button = event.target.closest(".batch-open");
  if (!button) return;
  try {
    await openBatchFolder(button.dataset.batchId);
  } catch (error) {
    showMessage(error.message);
  }
});

// 任务卡片上的停止按钮（事件委托）
jobsNode.addEventListener("click", async (event) => {
  const button = event.target.closest(".job-stop");
  if (!button) return;
  const jobId = button.dataset.jobId;
  if (!jobId) return;
  button.disabled = true;
  button.textContent = "⏳ 停止中…";
  try {
    await stopJob(jobId);
  } catch (error) {
    showMessage(error.message);
    button.disabled = false;
    button.textContent = "⏹ 停止";
  }
});

async function stopJob(jobId) {
  await api(`/api/jobs/${jobId}`, { method: "DELETE" });
  showMessage("已请求停止任务。", "info");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  showMessage("");
  const submitButton = form.querySelector("button[type='submit']");
  const idleLabel = submitLabels[currentMode()] || submitButton.textContent;
  submitButton.dataset.busy = "true";
  submitButton.disabled = true;
  try {
    const mode = currentMode();
    let job;
    ensureConfirmedRights();
    if (mode === "cover-video") {
      const audio = document.querySelector("#audioFile")?.files?.[0];
      const cover = document.querySelector("#coverFile")?.files?.[0];
      if (!audio) throw new Error("请先选择音频文件");
      if (!cover) throw new Error("请先选择封面图片");
      const formData = new FormData();
      formData.append("audio", audio);
      formData.append("cover", cover);
      formData.append("title", document.querySelector("#outputTitle").value.trim());
      formData.append("resolution", document.querySelector("#resolution").value);
      formData.append("confirmRights", document.querySelector("#confirmRights").checked ? "true" : "false");
      showMessage("正在上传音频和封面。", "info");
      submitButton.textContent = "正在上传 0%";
      const data = await postMultipartJson("/api/cover-video", formData, (loaded, total) => {
        const text = uploadPercentText(loaded, total);
        submitButton.textContent = text;
        showMessage(`${text}。`, "info");
      });
      job = data;
    } else if (mode === "local") {
      const files = collectLocalFiles();
      if (!files.length) throw new Error("请先选择要转写的文件");
      const outputFormats = selectedOutputFormats();
      const docxStyle = selectedDocxStyle();
      const diarizeOpts = selectedDiarizeOptions();
      const localPayload = {
        modelSize: document.querySelector("#modelSize").value,
        asrEngine: document.querySelector("#asrEngine")?.value || "sensevoice",
        asrContext: document.querySelector("#asrContext")?.value || "",
        language: document.querySelector("#language").value,
        outputFormats,
        ...docxStyle,
        ...diarizeOpts,
        transcribe: true,
        confirmRights: document.querySelector("#confirmRights").checked,
      };
      if (files.length > 1) {
        const items = files.map((file, index) => ({
          id: file.webkitRelativePath || file.name,
          title: file.webkitRelativePath || file.name,
          size: file.size,
          index: index + 1,
          fileIndex: index,
        }));
        showBatchDialog(
          { batchTitle: "本地批量转写", items },
          localPayload,
          { kind: "local", files },
        );
        return;
      }
      const file = files[0];
      const formData = new FormData();
      formData.append("file", file, file.webkitRelativePath || file.name);
      formData.append("modelSize", document.querySelector("#modelSize").value);
      formData.append("asrEngine", document.querySelector("#asrEngine")?.value || "sensevoice");
      formData.append("asrContext", document.querySelector("#asrContext")?.value || "");
      formData.append("language", document.querySelector("#language").value);
      formData.append("outputFormats", JSON.stringify(outputFormats));
      formData.append("docxFont", docxStyle.docxFont);
      formData.append("docxFontSize", docxStyle.docxFontSize);
      formData.append("diarize", diarizeOpts.diarize ? "true" : "false");
      formData.append("deleteVideoAfterTranscribe", diarizeOpts.deleteVideoAfterTranscribe ? "true" : "false");
      formData.append("numSpeakers", diarizeOpts.numSpeakers);
      formData.append("confirmRights", document.querySelector("#confirmRights").checked ? "true" : "false");
      showMessage("正在上传本地文件，上传完成后会自动创建转写任务。", "info");
      submitButton.textContent = "正在上传 0%";
      const data = await postMultipartJson("/api/upload-transcribe", formData, (loaded, total) => {
        const text = uploadPercentText(loaded, total);
        submitButton.textContent = text;
        showMessage(`${text}，请保持页面打开。`, "info");
      });
      job = data;
    } else {
      const payload = {
        url: document.querySelector("#url").value.trim(),
        quality: document.querySelector("#quality").value,
        cookiesBrowser: document.querySelector("#cookiesBrowser").value,
        transcribe: mode === "transcribe",
        modelSize: document.querySelector("#modelSize").value,
        asrEngine: document.querySelector("#asrEngine")?.value || "sensevoice",
        asrContext: document.querySelector("#asrContext")?.value || "",
        language: document.querySelector("#language").value,
        outputFormats: mode === "transcribe" ? selectedOutputFormats() : undefined,
        ...(mode === "transcribe" ? selectedDocxStyle() : {}),
        ...(mode === "transcribe" ? selectedDiarizeOptions() : {}),
        ...(mode === "download" ? selectedAudioOptions() : {}),
        confirmRights: document.querySelector("#confirmRights").checked,
      };
      const rawInput = payload.url;
      if (!rawInput) throw new Error("请先输入视频链接或 UP 主名称");
      const looksUrl = /^(https?:\/\/|magnet:)/i.test(rawInput);

      // 链接（可能是合集/UP主主页）或 UP 主名称都先走预览
      submitButton.textContent = "正在解析…";
      let preview = null;
      try {
        preview = await api("/api/batch/preview", { method: "POST", body: JSON.stringify(payload) });
      } catch (err) {
        if (!looksUrl) throw err; // 名称搜索失败要报错；链接失败则继续按单视频处理
      }
      if (preview) {
        if (preview.items?.length > 1) {
          showBatchDialog(preview, payload);
          return;
        }
        if (!looksUrl) {
          // 输入的是名称：没有可批量的视频则明确报错
          if (!preview.items?.length) {
            throw new Error(`未找到 UP 主「${rawInput}」的视频，请确认名称，或直接粘贴其主页链接。`);
          }
          payload.url = preview.items[0].url; // 该 UP 主只有 1 个视频，直接处理
        }
      }
      submitButton.textContent = mode === "transcribe" ? "正在创建转写任务" : "正在创建下载任务";
      job = await api("/api/jobs", { method: "POST", body: JSON.stringify(payload) });
    }
    await loadJobs();
    if (job?.id) pollJob(job.id);
    showMessage("任务已创建，可以在任务区查看进度。", "info");
  } catch (error) {
    showMessage(error.message);
  } finally {
    submitButton.dataset.busy = "false";
    submitButton.disabled = false;
    submitButton.textContent = idleLabel;
    updateSubmitButtonLabel();
  }
});

refreshButton.addEventListener("click", async () => {
  showMessage("");
  await loadEnv();
  await loadBatches();
  await loadJobs();
});

// ——— 剪贴板 URL 检测 ———
let _lastClipUrl = "";
let _clipToast = null;

function _dismissToast() {
  if (_clipToast) { _clipToast.remove(); _clipToast = null; }
}

function _showClipToast(url) {
  _dismissToast();
  const toast = document.createElement("div");
  toast.style.cssText = [
    "position:fixed","top:16px","left:50%","transform:translateX(-50%)",
    "background:#1a1a1a","color:#fff","border-radius:12px",
    "padding:10px 16px","font-size:13px","display:flex",
    "align-items:center","gap:10px","z-index:9999",
    "box-shadow:0 4px 20px rgba(0,0,0,.25)","max-width:90vw",
  ].join(";");
  const shortUrl = url.length > 48 ? url.slice(0, 45) + "\u2026" : url;
  toast.innerHTML = [
    "<span>\uD83D\uDCCB 检测到链接：<b>" + shortUrl + "</b></span>",
    "<button id='toast-use' style='background:#4f8ef7;color:#fff;border:none;border-radius:6px;padding:4px 12px;cursor:pointer;font-size:13px;white-space:nowrap;'>使用</button>",
    "<button id='toast-dismiss' style='background:transparent;color:#aaa;border:none;cursor:pointer;font-size:18px;line-height:1;padding:0 2px;'>\u2715</button>",
  ].join("");
  document.body.appendChild(toast);
  _clipToast = toast;
  toast.querySelector("#toast-use").addEventListener("click", () => {
    document.querySelector("#url").value = url;
    _lastClipUrl = url;
    _dismissToast();
  });
  toast.querySelector("#toast-dismiss").addEventListener("click", () => {
    _lastClipUrl = url;
    _dismissToast();
  });
  setTimeout(_dismissToast, 10000);
}

async function _checkClipboard() {
  try {
    const text = (await navigator.clipboard.readText()).trim();
    if (!text || text === _lastClipUrl) return;
    if ((text.startsWith("http://") || text.startsWith("https://")) &&
        text !== document.querySelector("#url").value.trim()) {
      _showClipToast(text);
    }
  } catch (_) { /* 权限未授予或浏览器限制，静默失败 */ }
}

window.addEventListener("focus", _checkClipboard);
document.addEventListener("visibilitychange", () => { if (!document.hidden) _checkClipboard(); });
document.addEventListener("DOMContentLoaded", () => setTimeout(_checkClipboard, 500));

applyLaunchParams();
loadEnv().catch((error) => showMessage(error.message));
loadBatches().catch((error) => showMessage(error.message));
loadJobs().catch((error) => showMessage(error.message));