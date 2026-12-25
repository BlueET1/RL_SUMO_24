"use strict";

const importFormat = document.getElementById("import-format");
const importFile = document.getElementById("video-file");
const importButton = document.getElementById("video-analyze");
const importStatus = document.getElementById("import-status");
const importProgress = document.getElementById("import-progress");
const fileLabel = document.getElementById("import-file-label");
let importing = false;
const formats = {
  csv: [".csv,text/csv", "CSV 車流資料（最多 2 MiB）", "匯入 CSV 並規劃時序", "/api/traffic-csv"],
  json: [".json,application/json", "JSON 路口場景（最多 2 MiB）", "匯入 JSON 並規劃時序", "/api/traffic-json"],
};

function upload(path, file) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", path);
    request.setRequestHeader("X-Video-View", "scene");
    request.responseType = "json";
    request.upload.onprogress = event => {
      if (!event.lengthComputable) return;
      const percent = Math.floor(100 * event.loaded / event.total);
      importProgress.value = percent;
      importStatus.textContent = "上傳中 " + percent + "%";
    };
    request.onerror = () => reject(Error("連線中斷，請確認分享服務仍在運作。"));
    request.onload = () => {
      if (request.status === 413) return reject(Error("檔案超過上傳限制，請縮小檔案。"));
      if (!request.response || request.status >= 400) {
        reject(Error(request.response?.error || "上傳失敗，請重新整理頁面。"));
      } else {
        resolve(request.response);
      }
    };
    request.send(file);
  });
}

function updateImportControls() {
  [importFile.accept, fileLabel.textContent, importButton.textContent] = formats[importFormat.value];
  for (const control of document.querySelectorAll("#lookup input, #lookup select, #lookup button, #matches button, #ask button, #ask input, #examples button")) control.disabled = importing;
  importFormat.disabled = importing;
  importFile.disabled = importing;
  importButton.disabled = importing || !importFile.files.length;
}

importFormat.addEventListener("change", () => {
  importFile.value = "";
  importStatus.textContent = "";
  importProgress.hidden = true;
  updateImportControls();
});
importFile.addEventListener("change", updateImportControls);
importButton.addEventListener("click", async () => {
  if (importing || !importFile.files.length) return;

  const file = importFile.files[0];
  if (file.size === 0 || file.size > 2097152) {
    importProgress.hidden = true;
    importStatus.textContent = "請選擇非空白檔案。CSV、JSON 上限 2 MiB。";
    return;
  }
  importing = true;
  updateImportControls();
  videoScene.pause();
  importProgress.hidden = false;
  importProgress.value = 0;
  importStatus.textContent = "正在讀取場景資料…";
  try {
    const path = formats[importFormat.value][3];
    let report = await upload(path, file);
    if (report.status !== "ready" || !report.scene_id) throw Error(report.error || "無法取得路口資料。");
    importProgress.value = 100;
    importStatus.textContent = "已載入車流，請在路口即時畫面查看。";
    message.textContent = "";
    matches.replaceChildren();
    await videoScene.open(report.scene_id, file.name);
    await tuneLoaded();
  } catch (error) {
    importProgress.hidden = true;
    importStatus.textContent = error.message;
  } finally {
    importing = false;
    updateImportControls();
  }
});

updateImportControls();

const message = document.getElementById("lookup-message");
const matches = document.getElementById("matches");

async function junction(body, endpoint = "/api/junction") {
  const response = await fetch(endpoint, {
    method: "POST", headers: {"Content-Type":"application/json", "X-Video-View":"scene"},
    body: JSON.stringify(body)
  });
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "搜尋失敗，請重新整理頁面。");
  return result;
}

function locate() {
  return new Promise((resolve, reject) => {
    const fail = () => reject(Error("無法定位，請允許位置權限或輸入縣市與兩條路名。"));
    if (!navigator.geolocation) return fail();
    navigator.geolocation.getCurrentPosition(({coords}) => {
      resolve([coords.latitude, coords.longitude].map(v => Number(v.toFixed(3))));
    }, fail, {timeout:10000, enableHighAccuracy:true});
  });
}

async function analyze(row) {
  videoScene.pause();
  const name = row.name + "（" + row.lat + ", " + row.lon + "）";
  message.textContent = name + "｜查詢交通偵測器並建立路網…";
  const scene = await junction({action:"select", node:row.node});
  message.textContent = scene.note + " 正在訓練 Q-learning 並比較固定時制…";
  await videoScene.open(scene.scene_id, name + " " + scene.source, scene.note);
  message.textContent = name + "｜" + scene.source + "｜" + scene.note;
}

async function runLookup(task) {
  if (importing) return;
  importing = true;
  importStatus.textContent = "";
  importProgress.hidden = true;
  updateImportControls();
  try {
    await task();
  } catch (err) {
    message.textContent = err.message;
  } finally {
    importing = false;
    updateImportControls();
  }
}

document.getElementById("lookup").addEventListener("submit", event => {
  event.preventDefault();
  runLookup(() => searchRoads(document.getElementById("roads").value.trim(), tuneLoaded));
});

async function searchRoads(query, after = null) {
    async function select(row) {
      await analyze(row);
      if (after) await after();
    }
    matches.replaceChildren();
    const mode = document.getElementById("location").value;
    const body = {query};
    if (!/^[一-鿿]{2,3}[市縣]/.test(query)) {
      if (mode === "city") throw Error("請輸入縣市及兩條路名，例如臺中市南區 興大路與學府路。");
      message.textContent = "正在定位…";
      if (mode === "host") body.host = true;
      else body.position = await locate();
    }
    message.textContent = "正在查詢道路交會點…";
    const {results} = await junction(body);
    if (results.length === 1) return select(results[0]);
    message.textContent = results.length ? "請選擇要模擬的路口。" : "找不到符合的雙向路口，請檢查路名或改用其他路口。";
    for (const row of results) {
      const choice = document.createElement("button");
      choice.textContent = row.name + (row.distance == null ? "" : " · 約 " + row.distance + " 公尺") + "（" + row.lat + ", " + row.lon + "）";
      choice.onclick = () => runLookup(() => select(row));
      matches.append(choice);
    }
}

const dialog = document.getElementById("dialog");
const question = document.getElementById("question");

function say(text, kind = "") {
  const line = document.createElement("p");
  line.className = kind;
  line.textContent = text;
  dialog.append(line);
  dialog.scrollTop = dialog.scrollHeight;
  return line;
}

async function reviewResults(text, model) {
  const metrics = videoScene.metrics();
  if (!metrics) throw Error("請先搜尋路口或試跑棒球場散場。");
  const {agent, baseline, vehicles, percent, manual} = metrics;
  if (agent?.mean_wait_s == null || baseline?.mean_wait_s == null) {
    say("本輪缺少可比較的平均停等資料，請查看下方通行比較。");
    return;
  }
  const label = metrics.baseline_type === "fixed" ? "固定時制" : "推估時序";
  const name = videoScene.strategyName().replace(/（.*）/, "");
  const difference = Number((agent.mean_wait_s - baseline.mean_wait_s).toFixed(2));
  const trend = difference === 0 ? "兩者相同" :
    "每輛" + (difference < 0 ? "少等 " : "多等 ") + Math.abs(difference).toFixed(2) + " 秒";
  const lines = [
    "原始車流的 " + percent + "%，共 " + vehicles + " 輛。",
    "平均停等｜" + name + " " + agent.mean_wait_s.toFixed(2) + " 秒，" +
      label + " " + baseline.mean_wait_s.toFixed(2) + " 秒，" + trend + "。",
    "完成通行｜" + name + " " + agent.arrived + " 輛，" + label + " " + baseline.arrived + " 輛。"
  ];
  if (manual?.mean_wait_s != null) lines.push("手動操作後平均停等 " + manual.mean_wait_s.toFixed(2) + " 秒。");
  if (agent.over_60_count != null) lines.push("停等超過 60 秒｜" + name + " " + agent.over_60_count + " 輛" +
    (baseline.over_60_count == null ? "" : "，" + label + " " + baseline.over_60_count + " 輛") + "。");
  if (agent.arrived < vehicles || baseline.arrived < vehicles) lines.push("有車輛尚未完成，平均值只含已通行車輛。");
  else if (difference > 0) lines.push("這次固定或推估時序較快。建議降低車流再測試，檢查結果是否隨負載改變。");
  else if (agent.over_60_count > baseline.over_60_count && baseline.over_60_count != null)
    lines.push("平均等待雖未增加，但久候車輛變多，建議檢查各入口排隊。");
  say(lines.join("\n"));
  if (model) {
    const result = await junction({text, metrics}, "/api/assistant");
    if (result.comment) say("模型解讀｜" + result.comment);
  }
}

async function openStadium() {
  const scene = await junction({action:"stadium"});
  await videoScene.open(scene.scene_id, "棒球場散場", "棒球場 JSON 模擬情境");
}

const agentPanel = document.getElementById("agent-run");
const agentStatus = document.getElementById("agent-status");
const agentSteps = document.getElementById("agent-steps");
const agentStop = document.getElementById("agent-stop");
const comparisonNote = document.getElementById("scene-agent-note");
const AUTO_GOAL = "自動調整：縮短等待，不要讓任何車等超過 60 秒";
const policyNames = {
  max_green: ["最長綠燈", " 秒"], starvation_limit: ["強制放行門檻", " 秒"], long_wait_start: ["久候起算", " 秒"],
  long_wait_weight: ["久候權重", ""], pedestrian_weight: ["行人權重", ""],
};

function element(tag, text, className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

function describePolicy(step) {
  const line = element("div", "", "agent-chips");
  for (const [name, [label, unit]] of Object.entries(policyNames)) {
    const value = step.policy[name], before = step.base?.[name];
    const changed = before != null && before !== value;
    line.append(element("span", label + " " + (changed ? before + " → " : "") + value + unit, changed ? "changed" : ""));
  }
  return line;
}

function describeMetrics(step, names) {
  const table = element("div", "", "agent-metrics");
  for (const [name, label] of Object.entries(names)) {
    const value = step.metrics[name], before = step.reference?.[name];
    if (value == null) continue;
    const cell = element("div", "");
    cell.append(element("small", label), element("strong", String(value)));
    if (before != null) {
      const difference = Number((value - before).toFixed(2));
      cell.append(element("span", difference === 0 ? "與原始相同" : (difference < 0 ? "▼ " : "▲ ") + Math.abs(difference),
        difference < 0 ? "better" : difference > 0 ? "worse" : ""));
    } else if (step.fixed?.[name] != null) {
      cell.append(element("span", "固定時制 " + step.fixed[name]));
    }
    table.append(cell);
  }
  return table;
}

function renderStep(step, names) {
  const item = element("li", "", "agent-step " + step.kind);
  const heading = element("h3", step.title);
  if (step.kind === "trial") {
    heading.append(element("span", step.improved ? "目前最佳" : "沒有更好", "tag " + (step.improved ? "good" : "")));
    if (step.meets_limits != null) heading.append(element("span", step.meets_limits ? "符合上限" : "超過上限",
      "tag " + (step.meets_limits ? "good" : "bad")));
    if (step.clears_enough === false) heading.append(element("span", "未完成通行過多，不能入選", "tag bad"));
  }
  item.append(heading);
  if (step.observation) item.append(element("p", "觀察｜" + step.observation));
  if (step.reason) item.append(element("p", "判斷｜" + step.reason));
  if (step.verdict) item.append(element("p", step.verdict, "agent-verdict"));
  if (step.text) item.append(element("p", step.text));
  if (step.tradeoff) item.append(element("p", "代價｜變差的指標：" + step.tradeoff));
  if (step.weights) {
    const line = element("div", "", "agent-chips");
    for (const [name, weight] of Object.entries(step.weights)) {
      if (weight) line.append(element("span", names[name] + " 重要度 " + weight));
    }
    for (const limit of step.limits) line.append(element("span", names[limit.metric] + " 上限 " + limit.maximum, "changed"));
    item.append(line);
  }
  if (step.policy) item.append(describePolicy(step));
  if (step.metrics) item.append(describeMetrics(step, names));
  return item;
}

function renderAgent(run) {
  agentPanel.hidden = false;
  document.getElementById("agent-goal").textContent = "目標：" + run.goal + "｜模型 " + run.model;
  const running = run.status === "running";
  agentStop.hidden = !running;
  comparisonNote.hidden = !running;
  comparisonNote.textContent = "LLM Agent 調整中：" + run.activity + "…完成後這裡會換成它決策後的結果，並與固定時制比較。";
  agentStatus.className = run.status;
  agentStatus.textContent = running ? run.activity + "…"
    : {done: "調整完成", stopped: "已停止", error: "Agent 中止：" + run.error}[run.status];
  for (const step of run.steps.slice(agentSteps.children.length)) agentSteps.append(renderStep(step, run.metrics));
}

async function agentState() {
  const response = await fetch("/api/agent");
  const run = await response.json();
  if (!response.ok) throw Error(run.error || "無法取得 Agent 進度。");
  return run;
}

async function followAgent(run) {
  agentSteps.replaceChildren();
  agentStop.disabled = false;
  renderAgent(run);
  // Bring the panel into view, unless the reader has already scrolled past it.
  if (!document.body.dataset.demo && agentPanel.getBoundingClientRect().top > innerHeight / 2)
    agentPanel.scrollIntoView();
  let failures = 0;
  while (run.status === "running") {
    await new Promise(resolve => setTimeout(resolve, 1000));
    try {
      run = await agentState();
      failures = 0;
    } catch (error) {
      // Phones drop requests when the screen locks or the network changes. The run itself continues.
      if (++failures > 20) {
        comparisonNote.hidden = true;
        throw error;
      }
      continue;
    }
    renderAgent(run);
  }
  return run;
}

async function runAgent(goal) {
  videoScene.pause();
  const run = await followAgent(await junction({goal, ...videoScene.request()}, "/api/agent"));
  if (!run.best) throw Error(run.error || "Agent 已停止，尚無可採用的方案。");
  if (!run.best.number) {
    videoScene.keepPolicy();
    return "Agent 試過的方案都沒有比較好，決定維持原本的參數。與固定時制的比較在下方。";
  }
  await videoScene.applyPolicy(run.best.policy);
  return "已套用第 " + run.best.number + " 次調整的策略，可在下方播放並查看與固定時制的比較。" +
    (run.status === "error" ? "（後續步驟中止：" + run.error + "）" : "");
}

// Every loaded junction goes to the agent, so the comparison ends with the strategy the LLM chose.
async function tuneLoaded(goal = AUTO_GOAL) {
  if (!videoScene.tunable()) return;
  const progress = say("LLM Agent 正在自動調整，判斷過程顯示在下方。");
  try {
    progress.textContent = await runAgent(goal);
  } catch (error) {
    progress.textContent = "LLM Agent 沒有完成：" + error.message + " 下方保留 Q-learning 與固定時制的比較。";
    return;
  }
  // Small models misjudge which number is larger, so they get the computed differences.
  await reviewResults("請依程式算好的差異說明優點與代價，「多」的停等時間代表變差。" + videoScene.versusBaseline(), true);
}

agentStop.onclick = async () => {
  agentStop.disabled = true;
  agentStatus.textContent = "完成手上這一步後停止…";
  try {
    await junction({}, "/api/agent/stop");
  } catch (error) {
    agentStatus.textContent = error.message;
  }
};

// Reattach to a run that is still working after the page reloads.
agentState().then(run => {
  if (run.status === "running") return runLookup(() => followAgent(run));
}).catch(() => {});

async function ask(text) {
  if (!text || importing) return;
  say(text, "request");
  question.value = "";
  const progress = say("正在解析任務…");
  await runLookup(async () => {
    try {
      const plan = await junction({text, current:videoScene.metrics()}, "/api/assistant");
      document.getElementById("model-name").textContent = plan.model || "內建指令模式 · Ollama 未回應或格式不符";
      const finish = async () => {
        progress.textContent = "正在解讀模擬結果…";
        await reviewResults(text, plan.model);
        progress.textContent = "分析完成";
        if (plan.tool !== "review") await tuneLoaded();
      };
      matches.replaceChildren();
      if (plan.tool === "search") {
        document.getElementById("roads").value = plan.roads;
        progress.textContent = "正在搜尋路口，請查看下方搜尋區。";
        await searchRoads(plan.roads, finish);
        if (progress.textContent !== "分析完成") progress.textContent = message.textContent;
        return;
      }
      if (plan.tool === "optimize") {
        if (!videoScene.request() && /球場|散場/.test(text)) {
          progress.textContent = "先載入棒球場散場情境…";
          await openStadium();
        }
        if (!videoScene.request()) throw Error("請先搜尋路口或按「模擬棒球場散場」，再交給 Agent 調整。");
        progress.textContent = "已把目標交給 LLM Agent。";
        await tuneLoaded(text);
        return;
      }
      if (plan.tool === "clarify") {
        progress.textContent = "請指定一個路口、棒球場範例、車流增減百分比、想達成的目標，或詢問本輪結果。";
        return;
      }
      if (plan.tool === "stadium") {
        progress.textContent = "正在模擬棒球場散場車流與行人…";
        message.textContent = "";
        await openStadium();
      } else if (plan.tool === "scale") {
        progress.textContent = "正在以原始車流的 " + plan.percent + "% 重跑兩組方案…";
        message.textContent = "";
        await videoScene.rescale(plan.percent);
      }
      await finish();
    } catch (error) {
      progress.textContent = error.message;
    }
  });
}

document.getElementById("ask").onsubmit = event => {
  event.preventDefault();
  ask(question.value.trim());
};
for (const button of document.querySelectorAll("#examples button")) {
  button.onclick = () => ask(button.textContent);
}
