"use strict";

// Answers the page's server requests from recorded data, so the demo needs no backend.
const demoRecording = {};

(() => {
  const UNAVAILABLE = "展示版只能播放錄製內容。即時模擬請在本機執行 app.py。";
  const PACE = 6, SHORTEST = 1200, LONGEST = 3500;
  let started = null, finished = 0;

  // Large simulations load on demand. Script tags also work when index.html is opened as a file.
  function load(name) {
    if (demoRecording[name]) return Promise.resolve(demoRecording[name]);
    return new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = `recording/${name}.js`;
      script.onload = () => resolve(demoRecording[name]);
      script.onerror = () => reject(Error("無法載入錄製檔，請重新整理頁面。"));
      document.head.append(script);
    });
  }

  function playAgent() {
    const {timeline, seconds} = demoRecording.session;
    finished = 0;
    started = [performance.now(), timeline.map(([at, activity, steps], index) => {
      const lasted = ((timeline[index + 1]?.[0] ?? seconds) - at) * 1000 / PACE;
      const begin = finished;
      finished += Math.min(LONGEST, Math.max(SHORTEST, lasted));
      return {begin, activity, steps};
    })];
  }

  function agent() {
    if (!started) return {status: "idle"};
    const run = demoRecording.session.agent;
    const [since, events] = started;
    const elapsed = performance.now() - since;
    if (elapsed >= finished) return run;
    const {activity, steps} = events.findLast(event => event.begin <= elapsed);
    return {...run, status: "running", activity, steps: run.steps.slice(0, steps), best: null};
  }

  function sameValues(a, b) {
    return Object.keys(a).length === Object.keys(b).length && Object.keys(a).every(key => a[key] === b[key]);
  }

  async function answer(path, body) {
    const {scene_id, scene, plans, comments, agent: run} = demoRecording.session;
    if (path === "/api/agent") {
      if (body) playAgent();
      return agent();
    }
    if (path === "/api/agent/stop") {
      finished = 0;
      return agent();
    }
    if (path === "/api/junction" && body.action === "stadium") return {scene_id};
    if (path === "/api/assistant") {
      if (!body.metrics) return plans[body.text];
      const tuned = demoRecording.tuned?.comparison.agent.mean_wait_s === body.metrics.agent.mean_wait_s;
      return tuned ? comments.tuned : comments[body.text] ?? {comment: ""};
    }
    if (path === "/api/video/scene/" + scene_id) return scene;
    if (path === `/api/video/scene/${scene_id}/simulate` && body.percent === 100 && !body.commands?.length) {
      if (!body.policy) return load("original");
      if (sameValues(body.policy, run.best.policy)) return load("tuned");
    }
  }

  window.fetch = async (path, options = {}) => {
    let result;
    try {
      result = await answer(path, options.body && JSON.parse(options.body));
    } catch (error) {
      result = {error: error.message};
    }
    result ??= {error: UNAVAILABLE};
    // Copy the data: the page adds fields to the simulation it receives.
    return new Response(JSON.stringify(result), {status: result.error ? 400 : 200});
  };

  // Only HTTPS is accepted, except for a server on this computer. Credentials must not be in a public link.
  function liveUrl() {
    try {
      const url = new URL(LIVE_URL.trim());
      const local = url.protocol === "http:" && ["localhost", "127.0.0.1"].includes(url.hostname);
      return (url.protocol === "https:" || local) && !url.username && !url.password ? url.href : null;
    } catch {
      return null;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    const url = liveUrl();
    if (url) {
      const link = document.getElementById("live-link");
      link.href = url;
      link.textContent = "開啟即時版：可選路口、使用 Ollama";
      link.title = "可選路口並即時執行 LLM Agent，需要帳號密碼";
    } else if (LIVE_URL.trim()) {
      console.warn("config.js 的 LIVE_URL 無效：須為 https 網址，且不含帳號密碼。");
    }
    document.querySelector("#examples button").click();
  });
})();
