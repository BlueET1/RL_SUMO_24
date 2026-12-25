"""The published demo must match web/ and contain only what it can play back."""
import json
import re
import unittest

import build_demo
from build_demo import DEMO, GOAL, REVIEW, STADIUM, WEB


class DemoTests(unittest.TestCase):
    def test_demo_is_built_from_the_current_site(self):
        for name in ("scene.js", "ui.js", "style.css"):
            self.assertEqual((DEMO / name).read_bytes(), (WEB / name).read_bytes(), f"請執行 build_demo.py：{name}")
        self.assertEqual((DEMO / "index.html").read_text(encoding="utf-8"), build_demo.page())

    def test_every_asset_is_relative_and_present(self):
        links = re.findall(r'(?:src|href)="([^"]+)"', build_demo.page())
        local = [link for link in links if not link.startswith("https://")]
        self.assertGreaterEqual(len(local), 6)
        for link in local:
            self.assertFalse(link.startswith("/"), link)
            self.assertTrue((DEMO / link).is_file(), link)

    def test_live_link_settings_hold_no_credentials(self):
        setting = re.search(r'^const LIVE_URL = "(.*)";$', (DEMO / "config.js").read_text(encoding="utf-8"), re.M)
        self.assertIsNotNone(setting, "config.js 必須保留 const LIVE_URL = \"…\"; 這一行")
        self.assertRegex(setting.group(1), r"^$|^https://[^@\s]+$")
        self.assertIn('id="live-link"', build_demo.page())

    def test_recording_covers_every_visible_example(self):
        recorded = build_demo.session()
        examples = re.search(r'<div id="examples">(.*?)</div>', build_demo.page(), re.S).group(1)
        buttons = re.findall(r"<button>(.*?)</button>", examples)
        self.assertEqual(buttons, [STADIUM, REVIEW, GOAL])
        self.assertEqual([recorded["plans"][text]["tool"] for text in buttons], ["stadium", "review", "optimize"])

    def test_recorded_run_is_complete_and_uses_the_chosen_policy(self):
        recorded = build_demo.session()
        run = recorded["agent"]
        self.assertEqual((run["status"], run["goal"], run["steps"][-1]["kind"]), ("done", GOAL, "summary"))
        self.assertLessEqual(recorded["timeline"][-1][2], len(run["steps"]))
        names = ["original"] + (["tuned"] if run["best"]["number"] else [])
        for name in names:
            text = (DEMO / "recording" / f"{name}.js").read_text(encoding="utf-8")
            simulation = json.loads(text.partition(" = ")[2].rstrip().removesuffix(";"))
            self.assertGreater(len(simulation["frames"]), 0)
            if name == "tuned":
                self.assertEqual(simulation["comparison"]["policy"], run["best"]["policy"])


if __name__ == "__main__":
    unittest.main()
