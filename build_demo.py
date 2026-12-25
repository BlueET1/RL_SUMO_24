"""Build the static GitHub Pages demo in docs/demo from the live site and one recorded session.

    python build_demo.py --record   # needs app.py on port 8765 and Ollama, takes a few minutes
    python build_demo.py            # only rebuild the pages from the existing recording
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
WEB, DEMO = ROOT / "web", ROOT / "docs" / "demo"
SERVER = "http://127.0.0.1:8765"
STADIUM, REVIEW = "模擬棒球場散場", "比較目前停等結果"
GOAL = "自動調整：縮短等待，不要讓任何車等超過 60 秒"
METRICS = ("arrived", "mean_wait_s", "max_stop_s", "over_60_count", "pedestrian_mean_wait_s")


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = Request(SERVER + path, data, {"Content-Type": "application/json", "X-Video-View": "scene"})
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def screen_metrics(simulation):
    """The same summary that web/scene.js sends to the assistant."""
    comparison = simulation["comparison"]
    rows = {name: {key: comparison[name][key] for key in METRICS} for name in ("agent", "baseline")}
    return {"percent": 100, "vehicles": simulation["vehicles"], "baseline_type": comparison["baseline_type"],
            **rows, "manual": None}


def plan(text, tool, current):
    answer = call("/api/assistant", {"text": text, "current": current})
    if answer["tool"] != tool or not answer.get("model"):
        raise SystemExit(f"「{text}」沒有得到預期的模型回覆：{answer}")
    return answer


def follow(run):
    """Poll the agent and note when each activity or step first appeared."""
    started, timeline = monotonic(), []
    while run["status"] == "running":
        event = [run["activity"], len(run["steps"])]
        if not timeline or timeline[-1][1:] != event:
            timeline.append([round(monotonic() - started, 1), *event])
        sleep(.3)
        run = call("/api/agent")
    if run["status"] != "done":
        raise SystemExit(f"Agent 沒有完成：{run['error']}")
    return run, timeline, round(monotonic() - started)


def save(name, value):
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (DEMO / "recording" / f"{name}.js").write_text(f"demoRecording.{name} = {text};\n", encoding="utf-8")


def record():
    scene_id = call("/api/junction", {"action": "stadium"})["scene_id"]
    path = "/api/video/scene/" + scene_id
    scene = call(path)
    config = {"percent": 100, "center": [.5, .5], "arms": scene["arms"], "lane_counts": scene["lane_counts"],
              "ring_radius": 0}
    original = call(path + "/simulate", config)
    metrics = screen_metrics(original)
    plans = {STADIUM: plan(STADIUM, "stadium", None), REVIEW: plan(REVIEW, "review", metrics),
             GOAL: plan(GOAL, "optimize", metrics)}
    comments = {STADIUM: call("/api/assistant", {"text": STADIUM, "metrics": metrics}),
                REVIEW: call("/api/assistant", {"text": REVIEW, "metrics": metrics})}
    run, timeline, seconds = follow(call("/api/agent", {"goal": GOAL, "scene_id": scene_id, "config": config}))
    recordings = {"original": original}
    if run["best"]["number"]:
        recordings["tuned"] = call(path + "/simulate", config | {"policy": run["best"]["policy"]})
        comments["tuned"] = call("/api/assistant", {"text": REVIEW, "metrics": screen_metrics(recordings["tuned"])})
    (DEMO / "recording").mkdir(parents=True, exist_ok=True)
    for name, value in recordings.items():
        save(name, value)
    save("session", {"recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "scene_id": scene_id, "scene": scene,
                     "plans": plans, "comments": comments, "agent": run, "timeline": timeline, "seconds": seconds})


def session():
    text = (DEMO / "recording" / "session.js").read_text(encoding="utf-8")
    return json.loads(text.partition(" = ")[2].rstrip().removesuffix(";"))


def page():
    """web/index.html without the controls that need the Python server."""
    html = (WEB / "index.html").read_text(encoding="utf-8")
    recorded = session()
    minutes, seconds = divmod(recorded["seconds"], 60)
    notice = (f'<div class="demo-notice"><p><strong>錄製展示版</strong> 播放 {recorded["recorded_at"]} 錄下的 SUMO 模擬與 '
              f'{recorded["agent"]["model"]} 判斷，不會即時計算。Agent 實際執行 {minutes} 分 {seconds} 秒，這裡加速播放。模型的文字可能有誤，請以 SUMO 數據為準。</p>\n'
              '    <a id="live-link" class="button" target="_blank" rel="noopener noreferrer">即時版未開放</a></div>\n')
    for old, new in (
        ('href="/style.css">', 'href="style.css">\n  <link rel="stylesheet" href="demo.css">'),
        ('  <script src="/scene.js" defer></script>', '  <script src="config.js" defer></script>\n  <script src="demo.js" defer></script>\n'
         '  <script src="recording/session.js" defer></script>\n  <script src="scene.js" defer></script>'),
        ('src="/ui.js"', 'src="ui.js"'),
        ("<title>路口交管 Agent</title>", "<title>路口交管 Agent（錄製展示版）</title>"),
        ('<body>', '<body data-demo="true">'),
        ('<main>\n', '<main>\n  ' + notice),
        ("選擇路口，讓 Agent 建立 SUMO 路網並比較平均停等時間。", "棒球場散場情境：比較固定時制、Q-learning 與 LLM Agent 調整後的結果。"),
        ('<small id="model-name">本機模式</small>', '<small id="model-name">錄製內容</small>'),
        ('<form id="ask">', '<form id="ask" hidden>'),
        ("<button>搜尋附近路口</button>", ""),
        ("<button>車流增加 30%</button>", ""),
        ("停止並採用目前最佳", "直接看結果"),
        ('<section id="live-view">\n    <section class="panel junction">', '<section id="live-view">\n    <section class="panel junction" hidden>'),
        ('id="video-import">', 'id="video-import" hidden>'),
        ('<div class="modes"', '<div class="modes" hidden'),
        ('id="scene-control-note"', 'id="scene-control-note" hidden'),
        ('<div class="scene-actions">', '<div class="scene-actions" hidden>'),
    ):
        if html.count(old) != 1:
            raise SystemExit(f"web/index.html 已變更，請更新 build_demo.py：{old}")
        html = html.replace(old, new)
    return html


def build():
    for name in ("scene.js", "ui.js", "style.css"):
        (DEMO / name).write_bytes((WEB / name).read_bytes())
    (DEMO / "index.html").write_text(page(), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", action="store_true", help="重新錄製棒球場與一次 Agent 調整")
    if parser.parse_args().record:
        record()
    build()
    print(f"已產生 {DEMO / 'index.html'}")
