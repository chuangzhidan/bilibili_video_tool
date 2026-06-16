const localApp = "http://127.0.0.1:8765/";
const urlInput = document.querySelector("#url");
const statusNode = document.querySelector("#status");

async function loadCurrentTab() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  urlInput.value = tab?.url || "";
}

async function checkLocalApp() {
  try {
    const response = await fetch(`${localApp}api/check`);
    if (!response.ok) throw new Error("bad status");
    statusNode.textContent = "本地服务已连接";
  } catch {
    statusNode.textContent = "本地服务未启动，请先运行 app.py";
  }
}

function openLocal(mode) {
  const url = urlInput.value.trim();
  if (!url) {
    statusNode.textContent = "当前页面没有可发送的链接";
    return;
  }
  const params = new URLSearchParams({ mode, url });
  if (mode === "transcribe") {
    params.set("modelSize", "small");
  }
  const target = `${localApp}?${params.toString()}`;
  chrome.tabs.create({ url: target });
}

document.querySelector("#download").addEventListener("click", () => openLocal("download"));
document.querySelector("#transcribe").addEventListener("click", () => openLocal("transcribe"));

loadCurrentTab();
checkLocalApp();