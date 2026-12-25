"""LLM agent that tunes the Q-learning signal policy by running and judging SUMO trials.

The model sets the evaluation criteria from the user's goal, proposes policy settings, reads each
result, and decides when to stop. Code validates every proposal, ranks trials by those criteria,
and keeps the signal timing safety rules out of the model's reach.
"""
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock, Thread
import traceback
from uuid import uuid4

from adaptive_rl import DEFAULT_POLICY, POLICY_LIMITS, SEED, check_policy
from assistant_api import MODEL, chat
from scene_network import simulate_scene

MAX_TRIALS = 5
MIN_TRIALS = 2
MAX_REJECTIONS = 3
# Single runs vary with driver behavior, so every trial averages several seeds.
TUNING_SEEDS = (SEED + 1, SEED + 2)
UNSEEN_SEEDS = (SEED + 3, SEED + 4, SEED + 5)
UNFINISHED_WEIGHT = 2
LIMIT_PENALTY = 3

METRICS = {
    "mean_wait_s": "平均停等（秒/輛）",
    "over_60_count": "停等超過 60 秒（輛）",
    "max_stop_s": "最久連續停等（秒）",
    "pedestrian_mean_wait_s": "行人平均停等（秒/人）",
    "unfinished": "未完成通行（人車合計）",
}
# Models copy field names into their sentences, so the page shows these labels instead.
READABLE = {
    "max_green": "最長綠燈", "starvation_limit": "強制放行門檻", "long_wait_start": "久候起算",
    "long_wait_weight": "久候權重", "pedestrian_weight": "行人權重", "pedestrian_mean_wait_s": "行人平均停等",
    "mean_wait_s": "平均停等", "over_60_count": "停等超過 60 秒的車輛數", "max_stop_s": "最久連續停等",
    "max_unfinished": "未完成通行上限", "unfinished": "未完成通行數", "meets_limits": "符合上限",
    "best_so_far": "目前最佳", "score_parts": "各項得分", "clears_enough": "放行量足夠",
}
# Scale floors stop a near-zero starting value from dominating the relative score.
FLOORS = {"mean_wait_s": 1, "over_60_count": 2, "max_stop_s": 10, "pedestrian_mean_wait_s": 1, "unfinished": 5}
WEIGHTED = [name for name in METRICS if name != "unfinished"]

TEXT = {"type": "string"}
GOAL_SCHEMA = {
    "type": "object",
    "properties": {
        "understanding": TEXT,
        "weights": {"type": "object", "properties": {name: {"type": "integer", "minimum": 0, "maximum": 5}
                                                     for name in WEIGHTED}, "required": WEIGHTED},
        "limits": {"type": "array", "maxItems": 4, "items": {
            "type": "object", "properties": {"metric": {"type": "string", "enum": WEIGHTED},
                                             "maximum": {"type": "number", "minimum": 0}},
            "required": ["metric", "maximum"]}},
    },
    "required": ["understanding", "weights", "limits"],
}
DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "observation": TEXT, "reason": TEXT,
        "action": {"type": "string", "enum": ["tune", "stop"]},
        "policy": {"type": "object",
                   "properties": {name: {"type": "number", "minimum": low, "maximum": high}
                                  for name, (_, low, high) in POLICY_LIMITS.items()},
                   "required": list(POLICY_LIMITS)},
    },
    "required": ["observation", "reason", "action", "policy"],
}
SUMMARY_SCHEMA = {"type": "object", "properties": {"summary": TEXT}, "required": ["summary"]}

ROLE = "你是台灣路口交管的自主代理人，負責調整 SUMO 模擬中 Q-learning 號誌控制器的策略。一律用臺灣繁體中文，不可出現簡體字，語句簡短。"
GOAL_PROMPT = ROLE + """
請把使用者的目標轉成評估標準。
understanding：用一句話說明你理解的目標。
weights：每個指標的重要程度，0 為不考慮，5 為最重要。數值越低越好的指標才會列出。
limits：只有使用者明確要求上限時才填。例如「不要讓任何車等超過 60 秒」填 over_60_count 的 maximum 為 0。
沒有明確要求就填空陣列，不能自行假設數字。
指標：mean_wait_s 每輛車平均停等秒數；over_60_count 連續停等超過 60 秒的車輛數；
max_stop_s 單一車輛最久連續停等秒數；pedestrian_mean_wait_s 每位行人平均停等秒數。"""
DECISION_PROMPT = ROLE + """
每一輪請先看歷次試驗，再決定下一步。observation 說明目前最需要改善的問題，reason 說明這次調整的理由。
action 選 tune 會用 policy 重新訓練並模擬；選 stop 表示已達成目標，或繼續調整沒有幫助。
policy 可調參數：
max_green：其他方向有需求時，綠燈最長秒數。越短越常換燈，但每次換燈會損失約 5 秒黃燈與全紅。
starvation_limit：其他方向有車等到這個秒數，就強制優先放行。越低越能避免久候，但會增加換燈，拉高平均停等。
long_wait_start：訓練時，單一車輛停等超過這個秒數後開始加重扣分。
long_wait_weight：久候扣分的權重，越高越重視久候車輛。
pedestrian_weight：等待過街行人的權重，越高越優先照顧行人。
規則：policy 不能與 history 中任何一筆相同。以 best_so_far 為 true 的試驗為基礎，改變一到三個參數，
並比較 changed_settings 和指標的變化，判斷哪個調整有效。
選方案的順序：clears_enough 為 false 的試驗不能入選；其餘先看 meets_limits，再比較 score，越低越好。
unfinished 是模擬結束時還沒通過路口的人車數，會計入 score；超過 max_unfinished 時 clears_enough 為 false。
score_parts 列出 score 由哪些指標組成，數字越大代表越拖累總分。某次調整讓總分變差時，要看是哪一項變大，並改回來或換方向。
已符合上限時，試著在不超過上限的前提下改善其他重要指標。
history 中的 change 是相對原始 Q-learning 的變化，負數代表改善。meets_limits 表示是否符合使用者的上限。
只能依據提供的數據說明，不能捏造原因或現場狀況。"""
SUMMARY_PROMPT = ROLE + """
程式已依評估標準選出方案。畫面已經顯示 verdict，不要重複它的句子，也不能與它矛盾。summary 用兩到三句話：
從「變好的指標」挑重點說明為何選這個方案，再說明「變差的指標」，沒有變差才可省略。
verification 是用全新隨機種子重跑的結果，與 verdict 一致。直接引用提供的數字和中文指標名稱，不要寫出英文。
只能引用提供的數字，不能捏造。結果僅代表模擬。"""


def readable(text):
    text = str(text)
    for name, label in READABLE.items():
        text = text.replace(name, label)
    return text


class AgentStopped(Exception):
    """The user asked the agent to stop."""


def measure(result, vehicles, pedestrians):
    values = {name: result.get(name) for name in WEIGHTED}
    values["unfinished"] = vehicles - result["arrived"] + pedestrians - result["pedestrians_arrived"]
    return values


def combine(rows):
    """Average seeds, but keep the worst single stop."""
    def value(name):
        values = [row[name] for row in rows]
        if None in values:
            return None
        return max(values) if name == "max_stop_s" else round(sum(values) / len(values), 2)
    return {name: value(name) for name in METRICS}


def meets_limits(values, criteria):
    return all(values[limit["metric"]] is not None and values[limit["metric"]] <= limit["maximum"]
               for limit in criteria["limits"])


def score_parts(values, criteria, reference):
    """Each metric's share of the score, or None when a metric could not be measured."""
    parts = {}
    weights = criteria["weights"] | {"unfinished": UNFINISHED_WEIGHT}
    for name, weight in weights.items():
        if reference[name] is None:
            continue
        if values[name] is None:
            return None
        parts[name] = weight * values[name] / max(reference[name], FLOORS[name])
    for limit in criteria["limits"]:
        name, maximum = limit["metric"], limit["maximum"]
        if values[name] is None:
            return None
        parts[name] = parts.get(name, 0) + LIMIT_PENALTY * max(0, values[name] - maximum) / max((reference[name] or 0) - maximum, FLOORS[name])
    return parts


def score(values, criteria, reference):
    """Weighted cost relative to the original policy. Lower is better and the original sums the weights."""
    parts = score_parts(values, criteria, reference)
    return float("inf") if parts is None else round(sum(parts.values()), 3)


def unfinished_cap(original, fixed):
    """A plan may not strand more people and vehicles than the worse of the two existing controllers."""
    return max(original["unfinished"], fixed["unfinished"], FLOORS["unfinished"])


def rank(trial):
    """Enough traffic must clear the junction first, then the user's limits count, then the score."""
    return not trial["clears_enough"], not trial["meets_limits"], trial["score"]


def differences(values, reference):
    """Name what improved and what got worse, so the conclusion does not rely on the model's arithmetic."""
    better, worse = [], []
    for name, label in METRICS.items():
        before, after = reference[name], values[name]
        if None not in (before, after) and before != after:
            (better if after < before else worse).append(f"{label} {before} → {after}")
    return better, worse


def verdict(best, criteria, verification):
    """State in code whether the goal was reached, so the model only has to phrase it."""
    if not best["number"]:
        return "沒有找到更好的策略，保留原始策略。" + (
            "" if best["meets_limits"] else "原始策略不符合使用者設定的上限。")
    if not verification["still_better"]:
        return "未確認改善。調整時較好，但換成新的隨機種子後沒有優於原始策略。"
    if not criteria["limits"]:
        return "達成改善，換成新的隨機種子後仍優於原始策略。"
    if not best["meets_limits"]:
        return "部分達成。比原始策略好，但仍超過使用者設定的上限。"
    if not verification["meets_limits"]:
        return "部分達成。調整時符合上限，但換成新的隨機種子後仍有超出，整體優於原始策略。"
    return "達成目標。符合使用者設定的上限，換成新的隨機種子後也成立。"


def change(values, reference):
    return {name: f"{values[name] - reference[name]:+.2f}" for name in METRICS
            if values[name] is not None and reference[name] is not None}


def read_criteria(answer, pedestrians):
    weights = {name: answer["weights"][name] for name in WEIGHTED}
    if any(type(value) is not int or not 0 <= value <= 5 for value in weights.values()):
        raise ValueError("評估權重須為 0 到 5 的整數。")
    limits = [{"metric": limit["metric"], "maximum": limit["maximum"]} for limit in answer["limits"]]
    if any(limit["metric"] not in WEIGHTED or type(limit["maximum"]) not in (int, float)
           or limit["maximum"] < 0 for limit in limits):
        raise ValueError("上限設定無效。")
    if not pedestrians:
        weights["pedestrian_mean_wait_s"] = 0
        limits = [limit for limit in limits if limit["metric"] != "pedestrian_mean_wait_s"]
    if not any(weights.values()):
        raise ValueError("至少要有一個指標的權重大於 0。")
    return {"weights": weights, "limits": limits}


class AgentRun:
    """One background tuning run. Readers use snapshot() while the worker appends steps."""

    def __init__(self, scene, config, goal, scene_id="", ask=chat, simulate=simulate_scene):
        if not isinstance(goal, str) or not 1 <= len(goal.strip()) <= 300:
            raise ValueError("請輸入 1 至 300 字的目標。")
        if not isinstance(config, dict):
            raise ValueError("路網設定格式錯誤。")
        self.scene, self.goal, self.scene_id = scene, goal.strip(), scene_id
        self.config = {key: value for key, value in config.items() if key not in ("commands", "policy")}
        self.ask, self.simulate = ask, simulate
        self.id = uuid4().hex
        self.lock, self.cancelled = Lock(), Event()
        self.steps, self.trials = [], []
        self.status, self.activity, self.error, self.best = "running", "準備中", None, None

    def start(self):
        Thread(target=self.run, daemon=True).start()

    def stop(self):
        self.cancelled.set()

    def snapshot(self):
        with self.lock:
            return {"id": self.id, "scene_id": self.scene_id, "goal": self.goal, "model": MODEL,
                    "status": self.status, "activity": self.activity, "error": self.error,
                    "metrics": METRICS, "steps": list(self.steps), "best": self.best, "max_trials": MAX_TRIALS}

    def note(self, activity):
        if self.cancelled.is_set():
            raise AgentStopped
        with self.lock:
            self.activity = activity

    def step(self, kind, title, **details):
        with self.lock:
            self.steps.append({"kind": kind, "title": title, **details})

    def query(self, prompt, payload, schema):
        try:
            answer = self.ask(prompt, payload, schema, num_predict=900, timeout=180)
            if not set(schema["required"]) <= set(answer):
                raise ValueError
            return answer
        except OSError as error:
            raise ValueError(f"無法連上語言模型 {MODEL}，請確認 Ollama 正在執行且已下載模型。") from error
        except ValueError as error:
            raise ValueError("語言模型回覆格式不符，請再試一次。") from error

    def trial(self, policy):
        """Train once, then average that policy over the tuning seeds."""
        result = self.simulate(self.scene, self.config | {"policy": policy})
        comparison = result["comparison"]
        if comparison["agent"] is None:
            raise ValueError("這個路口沒有可調整的號誌，請改用一般號誌路口。")
        runs = [comparison] + self.replay([(policy, seed) for seed in TUNING_SEEDS])
        return result, self.summarize(runs, "agent", result), (
            self.summarize(runs, "baseline", result) if policy == DEFAULT_POLICY else None)

    def replay(self, jobs):
        def one(job):
            policy, seed = job
            return self.simulate(self.scene, self.config | {"policy": policy}, seed=seed)["comparison"]["other_seed"]
        with ThreadPoolExecutor(3) as pool:
            return list(pool.map(one, jobs))

    @staticmethod
    def summarize(runs, name, result):
        return combine([measure(run[name], result["vehicles"], result["pedestrians"]) for run in runs])

    def run(self):
        try:
            self.tune()
            status = "done"
        except AgentStopped:
            status = "stopped"
        except Exception as error:
            status = "error"
            if not isinstance(error, (ValueError, OSError)):
                traceback.print_exc()
            with self.lock:
                self.error = str(error) if isinstance(error, (ValueError, OSError)) else "程式發生未預期的錯誤，詳見伺服器紀錄。"
        with self.lock:
            # A stopped or failed run still offers its best finished trial.
            if self.best is None and len(self.trials) > 1:
                self.best = self.pick()
            self.status, self.activity = status, ""

    def pick(self):
        return dict(min(self.trials, key=rank))

    def tune(self):
        self.note("正在用 SUMO 量測原始 Q-learning 與固定時制")
        result, original, fixed = self.trial(DEFAULT_POLICY)
        vehicles, pedestrians = result["vehicles"], result["pedestrians"]
        self.step("observe", "觀察現況", text=f"{vehicles} 輛車、{pedestrians} 名行人。先量測調整前的表現。"
                  f"每次試驗都用 {len(TUNING_SEEDS) + 1} 個隨機種子：最久停等取最差值，其他取平均，所以和下方的單次重播略有不同。",
                  policy=DEFAULT_POLICY, metrics=original, fixed=fixed)

        criteria = self.understand(original, fixed, pedestrians)
        self.trials.append({"number": 0, "policy": DEFAULT_POLICY, "metrics": original,
                            "score": score(original, criteria, original), "clears_enough": True,
                            "meets_limits": meets_limits(original, criteria)})
        self.search(criteria, original, unfinished_cap(original, fixed))

        best = self.pick()
        ok = best["meets_limits"]
        self.step("choose", "選定方案" if best["number"] else "保留原始策略",
                  text=(f"第 {best['number']} 次試驗最符合評估標準。" if best["number"] else "所有試驗都沒有比原始策略更好。")
                  + ("" if not criteria["limits"] else "符合你設定的上限。" if ok else "仍未完全符合你設定的上限。"),
                  policy=best["policy"], metrics=best["metrics"], reference=original)
        with self.lock:
            self.best = best
        verification = self.verify(best, criteria, result) if best["number"] else None
        better, worse = differences(best["metrics"], original)
        tradeoff = "、".join(worse) if worse else None
        self.note("LLM 正在整理結論")
        payload = {"goal": self.goal, "verdict": verdict(best, criteria, verification), "變好的指標": better,
                   "變差的指標": worse, "verification": verification and verification["text"]}
        try:
            text = readable(self.query(SUMMARY_PROMPT, payload, SUMMARY_SCHEMA)["summary"])
        except ValueError:
            text = "語言模型未能產生結論，請直接參考上方數據。"
        self.step("summary", "結論", verdict=payload["verdict"], text=text, tradeoff=tradeoff)

    def understand(self, original, fixed, pedestrians):
        payload = {"goal": self.goal, "current": original, "fixed_timing": fixed, "has_pedestrians": bool(pedestrians)}
        for _ in range(MAX_REJECTIONS):
            self.note("LLM 正在理解目標")
            answer = self.query(GOAL_PROMPT, payload, GOAL_SCHEMA)
            try:
                criteria = read_criteria(answer, pedestrians)
            except ValueError as error:
                payload["feedback"] = str(error)
                continue
            self.step("goal", "理解目標", text=readable(answer["understanding"]), **criteria)
            return criteria
        raise ValueError("語言模型無法把目標轉成評估標準，請換個說法。")

    def search(self, criteria, original, cap):
        feedback, rejections = None, 0
        while len(self.trials) <= MAX_TRIALS:
            number = len(self.trials)
            self.note(f"LLM 正在決定第 {number} 次調整")
            best = self.pick()
            history = [{"trial": row["number"], "policy": row["policy"],
                        "changed_settings": row.get("changed", {}), "metrics": row["metrics"],
                        "change": change(row["metrics"], original), "score": row["score"],
                        "score_parts": {name: round(part, 2) for name, part in
                                        (score_parts(row["metrics"], criteria, original) or {}).items() if part},
                        "meets_limits": row["meets_limits"], "clears_enough": row["clears_enough"],
                        "best_so_far": row["number"] == best["number"]} for row in self.trials]
            answer = self.query(DECISION_PROMPT, {
                "goal": self.goal, "weights": criteria["weights"] | {"unfinished": UNFINISHED_WEIGHT},
                "limits": criteria["limits"], "max_unfinished": cap, "history": history,
                "trials_left": MAX_TRIALS - number + 1, "feedback": feedback}, DECISION_SCHEMA)
            thought = {"observation": readable(answer["observation"]), "reason": readable(answer["reason"])}
            satisfied = best["meets_limits"]
            if answer["action"] == "stop" and (satisfied or number > MIN_TRIALS):
                self.step("stop", "決定停止調整", **thought)
                return
            try:
                if answer["action"] == "stop":
                    raise ValueError(f"尚未符合使用者的上限，而且只試了 {number - 1} 次，請繼續調整。")
                policy = check_policy(answer["policy"])
                repeated = next((row for row in self.trials if row["policy"] == policy), None)
                if repeated:
                    raise ValueError(f"這組參數與第 {repeated['number']} 次試驗相同，請提出不同的參數。")
            except ValueError as error:
                feedback, rejections = str(error), rejections + 1
                self.step("reject", "程式退回提案", text=feedback, **thought)
                if rejections >= MAX_REJECTIONS:
                    self.step("stop", "結束調整", text="提案連續未通過檢查，改從已完成的試驗中選擇。")
                    return
                continue
            feedback, rejections = None, 0
            self.note(f"第 {number} 次調整：重新訓練 Q-learning 並執行 SUMO")
            _, metrics, _ = self.trial(policy)
            row = {"number": number, "policy": policy, "metrics": metrics,
                   "score": score(metrics, criteria, original), "meets_limits": meets_limits(metrics, criteria),
                   "clears_enough": metrics["unfinished"] <= cap,
                   "changed": {name: f"{best['policy'][name]} → {value}" for name, value in policy.items()
                               if value != best["policy"][name]}}
            improved = rank(row) < rank(best)
            self.trials.append(row)
            self.step("trial", f"第 {number} 次調整", **thought, policy=policy, base=best["policy"], metrics=metrics,
                      reference=original, improved=improved, clears_enough=row["clears_enough"],
                      meets_limits=row["meets_limits"] if criteria["limits"] else None)

    def verify(self, best, criteria, result):
        self.note("用未參與調整的隨機種子驗證")

        runs = self.replay([(policy, seed) for policy in (DEFAULT_POLICY, best["policy"]) for seed in UNSEEN_SEEDS])
        before = self.summarize(runs[:len(UNSEEN_SEEDS)], "agent", result)
        after = self.summarize(runs[len(UNSEEN_SEEDS):], "agent", result)
        held = score(after, criteria, before) < score(before, criteria, before)
        ok = meets_limits(after, criteria)
        text = (f"換成 {len(UNSEEN_SEEDS)} 個沒用來調整的隨機種子重跑。"
                + ("新方案仍優於原始策略。" if held else "新方案沒有優於原始策略，改善可能不穩定。")
                + ("" if not criteria["limits"] else "仍符合你設定的上限。" if ok else "但未能每次都符合你設定的上限。"))
        self.step("verify", "獨立驗證", text=text, metrics=after, reference=before, improved=held)
        return {"text": text, "still_better": held, "meets_limits": ok}
