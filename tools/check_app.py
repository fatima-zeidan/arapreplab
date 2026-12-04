"""Click through every part of the AraPrepLab app and report what works.

The real window opens and the script presses the buttons itself. File dialogs and message boxes are
replaced so nothing waits for you. Each check prints PASS or FAIL, and a summary is saved to
check_app_report.txt at the end.

    python tools/check_app.py               # everything, about 10 minutes
    python tools/check_app.py --quick       # skips the slow runs, about 3 minutes
    python tools/check_app.py --bert-model camelbert_mix   # also runs the real BERT check (needs internet once)

Run it from the repository root, after `pip install -e ".[dev]"`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox

import pandas as pd

from arapreplab.io.console import utf8_output

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "data"


class Recorder:
    """Stands in for message boxes and file dialogs."""

    def __init__(self) -> None:
        self.messages = []
        self.next_path = ""
        self.answer_yes = True

    def install(self) -> None:
        for kind in ("showinfo", "showerror", "showwarning"):
            setattr(messagebox, kind, lambda title="", message="", _k=kind, **kw: self.messages.append(
                (_k, str(title), str(message))))
        messagebox.askyesno = lambda title="", message="", **kw: self.answer_yes
        filedialog.asksaveasfilename = lambda **kw: self.next_path
        filedialog.askopenfilename = lambda **kw: self.next_path
        filedialog.askdirectory = lambda **kw: self.next_path

    def clear(self) -> None:
        self.messages.clear()

    def last(self, kind: str = "") -> str:
        hits = [m for m in self.messages if not kind or m[0] == kind]
        return f"{hits[-1][1]}: {hits[-1][2]}" if hits else ""


class Checker:
    def __init__(self, quick: bool, bert_model: str) -> None:
        from arapreplab.gui.app import AraPrepLabApp, TABS
        import customtkinter as ctk

        ctk.set_appearance_mode("light")
        self.rec = Recorder()
        self.rec.install()
        self.app = AraPrepLabApp()
        self.TABS = TABS
        self.st = self.app.appstate
        self.quick = quick
        self.bert_model = bert_model
        self.tmp = Path(tempfile.mkdtemp(prefix="arapreplab_check_"))
        self.results = []

    # helpers --------------------------------------------------------------------
    def pump(self, seconds: float = 0.3) -> None:
        end = time.time() + seconds
        while time.time() < end:
            self.app.update()
            time.sleep(0.02)

    def wait(self, cond, timeout: float = 900) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            self.app.update()
            if cond():
                return True
            time.sleep(0.05)
        return False

    def check(self, name: str, fn) -> None:
        self.rec.clear()
        t0 = time.time()
        try:
            detail = fn() or ""
            ok = True
        except AssertionError as exc:
            ok, detail = False, str(exc) or "assertion failed"
        except Exception as exc:  # noqa: BLE001 - every crash is a finding
            ok, detail = False, f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}"
        self.results.append((name, ok, detail, time.time() - t0))
        print(f"{'PASS' if ok else 'FAIL'}  {name}  ({time.time() - t0:.1f}s)" + (f"\n      {detail}" if detail else ""),
              flush=True)

    def load(self, path: Path) -> None:
        self.app.data.load(str(path))
        self.pump(0.2)

    def run_experiment(self, timeout: float = 900):
        self.st.result = None
        self.app.experiment.run()
        assert self.wait(lambda: self.st.result is not None or self.app.experiment.run_btn.cget("state") == "normal",
                         timeout), "experiment did not finish in time"
        assert self.st.result is not None, f"no result: {self.rec.last()}"
        return self.st.result

    def small_settings(self, folds: str = "3", repeats: str = "1", steps=("normalize_alef", "remove_punctuation")):
        ex = self.app.experiment
        for k, v in ex.factor_vars.items():
            v.set(k in steps)
        for k, v in ex.stem_vars.items():
            v.set(True)
        ex.splits_var.set(folds)
        ex.repeats_var.set(repeats)
        ex.design_var.set("screening")
        ex.update_estimate()

    # checks ---------------------------------------------------------------------
    def window(self):
        assert list(self.app.tabs._tab_dict) == self.TABS, "tabs are missing or out of order"
        for name in self.TABS:
            self.app.show_tab(name)
            self.pump(0.1)
        self.app.show_tab(self.TABS[0])
        for _ in self.TABS[1:]:
            self.app.next_tab()
        assert self.app.tabs.get() == self.TABS[-1] and self.app.next_btn.cget("state") == "disabled"
        for _ in self.TABS[1:]:
            self.app.back_tab()
        assert self.app.tabs.get() == self.TABS[0] and self.app.back_btn.cget("state") == "disabled"
        self.app.how_it_works()
        self.pump(0.3)
        for value in ("Dark", "Light"):
            self.app._theme(value)
            self.pump(0.2)
        for value in ("Small", "Large", "Larger", "Normal"):
            self.app._scale(value)
            self.pump(0.2)
        return "7 tabs, Back/Next, How it works, both themes and all text sizes"

    def wrong_order(self):
        """Every button pressed before any data is loaded must give a message, not a crash."""
        ex = self.app.export
        actions = {"Preview": self.app.cleaning.preview, "Run experiment": self.app.experiment.run,
                   "Use best configuration": self.app.results.use_best, "Find topics": self.app.topics.run,
                   "Train final model": ex.train, "Check the model": ex.check, "Predict": ex.predict,
                   "Export JSON": ex.export_json, "Export script": ex.export_script,
                   "Export notebook": ex.export_notebook, "Export cleaned data": ex.export_clean,
                   "Save model": ex.save_model, "BERT compare": self.app.bert.run,
                   "Use columns & audit": self.app.data.apply_columns, "Auto analysis": self.app.auto_analysis}
        silent = []
        for name, fn in actions.items():
            self.rec.clear()
            fn()
            self.pump(0.05)
            if not self.rec.messages:
                silent.append(name)
        assert not silent, f"no message for: {', '.join(silent)}"
        return f"{len(actions)} buttons pressed with no data; each one explained what to do first"

    def switch_during_run(self):
        """Opening another file while jobs run must drop their results, not show them on the new data."""
        self.load(DATA / "arabic_twitter.csv")
        self.small_settings(folds="5", repeats="2", steps=tuple(self.app.experiment.factor_vars))
        self.st.result = None
        self.app.experiment.run()
        self.pump(1)
        self.app.export.train()
        self.app.topics.run()
        self.app.export.check()
        self.pump(0.3)
        self.app.data.load_sample()
        busy = lambda: (self.app.experiment.run_btn.cget("state") == "disabled"
                        or self.app.export.train_btn.cget("text") != "Train final model"
                        or self.app.topics.btn.cget("text") != "Find topics"
                        or self.app.export.check_btn.cget("text").startswith("Checking"))
        assert self.wait(lambda: not busy(), 600), "jobs did not finish"
        left = [n for n, v in [("result", self.st.result), ("model", self.st.final_model),
                               ("topics", self.st.topics), ("check", self.st.check)] if v is not None]
        assert not left, f"results from the old file were kept: {', '.join(left)}"
        return "four jobs finished after the switch; all four results were dropped"

    def one_long_job_at_a_time(self):
        """The experiment and Auto analysis must not run at the same time."""
        self.app.data.load_sample()
        self.small_settings(folds="5", repeats="5", steps=tuple(self.app.experiment.factor_vars))
        self.app.experiment.run()
        self.pump(0.5)
        self.app.auto_analysis()
        w = self.app.auto_window
        self.rec.clear()
        w.start()
        assert w.task is None and "still running" in self.rec.last("showinfo"), "Auto analysis started anyway"
        self.app.experiment.cancel()
        assert self.wait(lambda: self.app.experiment.run_btn.cget("state") == "normal", 120)
        self.rec.answer_yes = True
        w.close()
        return "Auto analysis waits for the experiment, with a message"

    def auto(self):
        """One click runs everything, fills every tab, and the summary and report can be saved."""
        self.load(DATA / ("sample_reviews.csv" if self.quick else "arabic_twitter.csv"))
        self.app.experiment.use_preset("Quick check" if self.quick else "Standard")
        for v in self.app.experiment.factor_vars.values():
            v.set(True)
        for v in self.app.experiment.stem_vars.values():
            v.set(True)
        self.app.auto_analysis()
        w = self.app.auto_window
        w.start()
        assert self.wait(lambda: w.report is not None or w.start_btn.cget("state") == "normal", 1800), "did not finish"
        assert w.report is not None, w.box.get("1.0", "end")[:300]
        r = w.report
        assert self.st.result is r.result and self.st.final_model is r.model and self.st.config == r.config
        assert self.app.export.model_label.cget("text").startswith("Model:")
        assert self.app.topics.box.get("1.0", "end").strip(), "topics tab is empty"
        assert self.app.results.short.winfo_children()[0].cget("text") == "In short"
        assert self.st.log.actions[-1].kind == "auto"
        for name, fn in [("auto.txt", w.save_text), ("auto.json", w.save_json)]:
            self.rec.next_path = str(self.tmp / name)
            fn()
            assert (self.tmp / name).exists(), f"{name} not saved"
        rec = next(line for line in r.summary if line.startswith("Recommended cleaning"))
        w.close()
        self.app.experiment.use_preset("Standard")
        return f"{r.runtime_s:.0f}s; {rec}"

    def stale_results(self):
        """Opening another file must clear the old results, topics and model."""
        self.app.data.load_sample()
        self.small_settings()
        self.run_experiment()
        self.app.export.train()
        assert self.wait(lambda: self.st.final_model is not None, 300)
        self.app.topics.run()
        assert self.wait(lambda: self.st.topics is not None, 300)
        self.load(DATA / "arabic_twitter.csv")
        left = [n for n, v in [("result", self.st.result), ("model", self.st.final_model),
                               ("topics", self.st.topics)] if v is not None]
        assert not left, f"still there after opening a new file: {', '.join(left)}"
        assert self.app.export.model_label.cget("text") == "No model trained yet."
        self.app.data.load_sample()
        self.app.export.train()
        assert self.wait(lambda: self.st.final_model is not None, 300)
        self.app.cleaning.use_config()
        assert self.st.final_model is None and self.app.export.model_label.cget("text") == "No model trained yet."
        self.app.data.load_sample()
        return "a new file clears results, topics and the model; a new cleaning setup clears the model"

    def seed(self):
        for bad in ("abc", "-5", str(2 ** 40), "1.5"):
            self.app.seed_var.set(bad)
            self.rec.clear()
            assert self.app.get_seed() == 42 and "whole number" in self.rec.last("showwarning"), bad
        self.app.seed_var.set("7")
        assert self.app.get_seed() == 7
        self.app.seed_var.set("42")
        self.app.get_seed()

    def load_files(self):
        found = []
        for name, text, label in [("sample_reviews.csv", "review", "sentiment"), ("oclar.csv", "review", "sentiment"),
                                  ("arabic_twitter.csv", "tweet", "sentiment"), ("arsarcasm.csv", "tweet", None)]:
            path = DATA / name
            if not path.exists():
                found.append(f"{name} missing (run examples/prepare_datasets.py)")
                continue
            self.load(path)
            assert self.st.text_column == text, f"{name}: text column guessed as {self.st.text_column}"
            if label:
                assert self.st.label_column == label, f"{name}: label column guessed as {self.st.label_column}"
            assert self.st.audit is not None and self.st.audit.n_rows > 0
            found.append(f"{name} {self.st.audit.n_rows} rows")
        self.app.data.load_sample()
        assert self.st.ready, "Load sample data did not work"
        return "; ".join(found)

    def repeated_texts(self):
        self.load(DATA / "oclar.csv")
        before = self.st.audit.n_rows
        self.app.data.dedup_var.set(True)
        self.app.data.apply_columns()
        after = self.st.audit.n_rows
        assert after < before and len(self.st.texts()) == after and self.st.audit.exact_duplicates == 0
        assert self.st.log.actions[0].params.get("drop_duplicates")
        self.app.data.dedup_var.set(False)
        self.app.data.apply_columns()
        assert self.st.audit.n_rows == before
        assert self.st.audit.dialect_rows > 0
        return f"{before} texts, {after} after dropping repeats; {self.st.audit.dialect_rows} with dialect words"

    def odd_files(self):
        notes = []
        df = pd.read_csv(DATA / "sample_reviews.csv")
        cases = {}
        p = self.tmp / "reviews.xlsx"
        df.to_excel(p, index=False)
        cases["Excel"] = p
        p = self.tmp / "reviews.tsv"
        df.to_csv(p, sep="\t", index=False)
        cases["TSV"] = p
        p = self.tmp / "reviews_cp1256.csv"
        df.to_csv(p, index=False, encoding="cp1256", errors="replace")
        cases["Windows Arabic encoding"] = p
        for name, path in cases.items():
            self.load(path)
            assert self.st.ready and len(self.st.df) == len(df), f"{name} did not load"
            share = self.st.df[self.st.text_column].astype(str).str.contains("[\u0600-\u06ff]").mean()
            assert share > 0.8, f"{name}: Arabic text came out garbled ({share:.0%} of rows have Arabic letters)"
            notes.append(name)
        empty = self.tmp / "empty.csv"
        empty.write_text("text,label\n", encoding="utf-8")
        self.load(empty)
        assert "Empty file" in self.rec.last("showerror"), "no message for an empty file"
        self.rec.clear()
        self.load(self.tmp / "does_not_exist.csv")
        assert self.rec.last("showerror"), "no message for a missing file"
        one = self.tmp / "one_class.csv"
        pd.DataFrame({"text": ["نص جيد", "نص آخر", "كلام"], "label": ["pos"] * 3}).to_csv(one, index=False)
        self.rec.clear()
        self.load(one)
        assert "fewer than two classes" in self.rec.last("showerror"), "no message for a single class"
        self.app.data.load_sample()
        self.app.data.label_var.set(self.app.data.text_var.get())
        self.rec.clear()
        self.app.data.apply_columns()
        assert "must be different" in self.rec.last("showerror")
        self.app.data.load_sample()
        return ", ".join(notes) + "; empty, missing, one-class and same-column files all get a clear message"

    def cleaning(self):
        cl = self.app.cleaning
        cl._set_all(False)
        for key, var in cl.vars.items():
            for k, v in cl.vars.items():
                v.set(k == key)
            cl.preview()
            assert cl.box.get("1.0", "end").strip(), f"preview empty for {key}"
        for stem in ("none", "light", "isri"):
            cl.stem_var.set(stem)
            cl.preview()
        cl.stop_var.set(True)
        cl.neg_var.set(True)
        cl._set_all(True)
        cl.preview()
        cl.use_config()
        cfg = self.st.config
        assert cfg.stopwords and cfg.negation and len(cfg.steps) == len(cl.vars), "Use this configuration did not stick"
        cl._set_all(False)
        cl.stem_var.set("none")
        cl.neg_var.set(False)
        cl.use_config()
        return f"{len(cl.vars)} steps one by one, 3 stemmers, stopwords, negation, All and None"

    def presets(self):
        ex = self.app.experiment
        for name, (folds, repeats) in {"Quick check": ("5", "2"), "Standard": ("5", "5"),
                                       "Thorough": ("10", "5")}.items():
            ex.use_preset(name)
            s = ex.read_settings()
            assert (str(s.n_splits), str(s.n_repeats)) == (folds, repeats), name
        ex.repeats_var.set("3")
        ex._options_changed()
        assert ex.preset_var.get() == ""
        ex.use_preset("Standard")

    def models_and_features(self):
        from arapreplab.core.models import FEATURE_LABELS, MODEL_LABELS
        ex = self.app.experiment
        done = []
        for m in MODEL_LABELS.values():
            for f in FEATURE_LABELS.values():
                self.small_settings()
                ex.model_var.set(m)
                ex.feat_var.set(f)
                r = self.run_experiment()
                done.append(f"{m} + {f}: {r.best.mean(r.settings.metric):.3f}")
        ex.model_var.set(MODEL_LABELS["svm"])
        ex.feat_var.set(FEATURE_LABELS["word_1_2"])
        return "; ".join(done)

    def metrics_and_designs(self):
        ex = self.app.experiment
        out = []
        for metric in ("balanced_accuracy", "accuracy", "f1_macro"):
            self.small_settings()
            ex.metric_var.set(metric)
            r = self.run_experiment()
            out.append(f"{metric} {r.best.mean(metric):.3f}")
        self.small_settings(steps=("normalize_alef", "remove_punctuation", "remove_diacritics"))
        ex.design_var.set("factorial")
        r = self.run_experiment()
        assert len(r.scores) == 8 * 3, f"factorial with 3 steps and 3 stemmers should give 24 setups, got {len(r.scores)}"
        out.append("factorial 24 setups")
        for v in ex.factor_vars.values():
            v.set(True)
        ex.update_estimate()
        self.rec.clear()
        ex.run()
        assert "Factorial design needs" in self.rec.last("showerror"), "no message for a factorial design that is too big"
        ex.design_var.set("screening")
        for v in ex.factor_vars.values():
            v.set(False)
        for k, v in ex.stem_vars.items():
            v.set(k == "none")
        self.rec.clear()
        ex.run()
        assert "at least one step" in self.rec.last("showerror"), "no message when nothing is ticked"
        return "; ".join(out) + "; both error messages shown"

    def cancel(self):
        ex = self.app.experiment
        self.small_settings(folds="5", repeats="5", steps=tuple(ex.factor_vars))
        self.st.result = None
        ex.run()
        self.pump(1.5)
        ex.cancel()
        assert self.wait(lambda: ex.run_btn.cget("state") == "normal", 120), "cancel did not stop the run"
        assert ex.status.cget("text") == "Cancelled" and self.st.result is None
        return "stopped cleanly"

    def standard_run(self):
        ex = self.app.experiment
        path = DATA / ("sample_reviews.csv" if self.quick else "arabic_twitter.csv")
        self.load(path)
        for v in ex.factor_vars.values():
            v.set(True)
        for v in ex.stem_vars.values():
            v.set(True)
        ex.design_var.set("screening")
        ex.metric_var.set("f1_macro")
        ex.use_preset("Quick check" if self.quick else "Standard")
        r = self.run_experiment()
        assert self.app.tabs.get() == "4 Results", "did not switch to Results"
        lines = [w.cget("text") for w in self.app.results.short.winfo_children()]
        assert lines and lines[0] == "In short" and any("planned test" in x for x in lines)
        self.app.results.use_best()
        assert self.st.config == r.best.config, "Use best configuration did not copy the setup"
        helps = [e.factor + ("" if e.level == "on" else " " + e.level) for e in r.effects if e.verdict == "helps"]
        return f"{path.name}: {len(r.scores)} setups in {r.runtime_s:.0f}s, clear help: {', '.join(helps) or 'none'}"

    def topics(self):
        out = []
        for method in ("nmf", "lda"):
            for k in ("2", "5", "10"):
                self.st.topics = None
                self.app.topics.method_var.set(method)
                self.app.topics.k_var.set(k)
                self.app.topics.run()
                assert self.wait(lambda: self.st.topics is not None, 300), f"{method} k={k} did not finish"
                assert len(self.st.topics.topics) == int(k)
                out.append(f"{method}/{k}")
        return ", ".join(out)

    def predict(self):
        ex = self.app.export
        self.st.final_model = None
        ex.train()
        assert self.wait(lambda: self.st.final_model is not None, 300), "training did not finish"
        ex.input.delete("1.0", "end")
        self.rec.clear()
        ex.predict()
        assert "Nothing to predict" in self.rec.last("showinfo"), "no message for an empty box"
        ex.input.insert("1.0", "الخدمة كانت ممتازة والاكل طيب\nهاد القرار ظالم ومرفوض\n\n")
        ex.predict()
        out = ex.out.get("1.0", "end").strip().splitlines()
        assert len(out) == 2, f"expected 2 predictions, got {out}"
        self.st.check = None
        ex.check()
        assert self.wait(lambda: self.st.check is not None, 300), "the model check did not finish"
        c = self.st.check
        assert sum(map(sum, c.matrix)) == len(self.st.texts())
        ex.check_window.destroy()
        return f"2 predictions, model check: {len(c.mistakes)} mistakes"

    def exports(self):
        ex = self.app.export
        made = {}
        for name, fn in [("report.json", ex.export_json), ("session.py", ex.export_script),
                         ("session.ipynb", ex.export_notebook), ("clean.csv", ex.export_clean),
                         ("model.joblib", ex.save_model)]:
            self.rec.next_path = str(self.tmp / name)
            fn()
            assert (self.tmp / name).exists(), f"{name} was not written ({self.rec.last()})"
            made[name] = self.tmp / name
        self.rec.next_path = str(self.tmp)
        ex.export_capsule()
        cap = self.tmp / "arapreplab_capsule"
        assert (cap / "environment.json").exists() and (cap / "requirements-freeze.txt").exists(), "capsule missing"
        rep = json.loads(made["report.json"].read_text(encoding="utf-8"))
        assert rep["experiment"]["best"] and rep["actions"], "report has no result or no actions"
        nb = json.loads(made["session.ipynb"].read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4 and len(nb["cells"]) > 4
        clean = pd.read_csv(made["clean.csv"])
        assert self.st.text_column + "_clean" in clean.columns
        from arapreplab.core import FinalModel
        fm = FinalModel.load(made["model.joblib"])
        same = fm.predict(["الخدمة ممتازة"]) == self.st.final_model.predict(["الخدمة ممتازة"])
        assert same, "the saved model predicts differently"
        out = subprocess.run([sys.executable, str(made["session.py"])], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", cwd=self.tmp,
                             timeout=1800)
        assert out.returncode == 0, f"the exported script failed:\n{out.stderr[-800:]}"
        best = f"{self.st.result.best.mean(self.st.result.settings.metric):.4f}"
        assert best in out.stdout, f"the exported script gave a different best score than the app ({best})"
        return f"all 7 exports written; the exported script reproduces the best score {best}"

    def sessions(self):
        ex = self.app.experiment
        ex.repeats_var.set("3")
        self.app.seed_var.set("11")
        self.st.config = self.st.config  # keep what Use best set
        cfg = self.st.config
        path = self.tmp / "session.json"
        self.rec.next_path = str(path)
        self.app.save_session()
        assert path.exists()
        ex.repeats_var.set("1")
        self.app.seed_var.set("1")
        self.app.open_session()
        assert ex.repeats_var.get() == "3" and self.app.seed_var.get() == "11", "settings not restored"
        assert self.st.config == cfg, "cleaning not restored"
        bad = self.tmp / "bad.json"
        bad.write_text('{"tool": "something else"}', encoding="utf-8")
        self.rec.next_path = str(bad)
        self.rec.clear()
        self.app.open_session()
        assert "not an AraPrepLab session" in self.rec.last("showerror")
        moved = json.loads(path.read_text(encoding="utf-8"))
        moved["data"]["path"] = str(self.tmp / "gone.csv")
        other = self.tmp / "moved.json"
        other.write_text(json.dumps(moved), encoding="utf-8")
        self.rec.next_path = str(other)
        self.rec.clear()
        self.app.open_session()
        assert "not found" in self.rec.last("showwarning")
        self.app.seed_var.set("42")
        ex.use_preset("Standard")
        return "save, open, wrong file and moved data file all handled"

    def bert(self):
        from arapreplab.core import transformer as tr
        tab = self.app.bert
        if not tr.is_available():
            assert tab.run_btn.cget("state") == "disabled"
            return 'skipped: torch and transformers are not installed (pip install -e ".[bert]")'
        if self.bert_model:
            model, note = self.bert_model, f"real model {self.bert_model}"
            label = tr.TRANSFORMERS.get(model, {}).get("label")
            if label:
                tab.model_var.set(label)
            else:
                tab.local_path, note = model, f"model {model}"
                tab.model_var.set("Local folder…")
            tab.offline_var.set(False)
        else:
            path = tr.make_tiny_model(self.tmp / "tiny_bert", self.st.texts()[:2000])
            tab.local_path = str(path)
            tab.model_var.set("Local folder…")
            tab.offline_var.set(True)
            note = "tiny test model (its scores mean nothing)"
        self.app.experiment.use_preset("Quick check")
        self.st.transformer = None
        tab.run()
        assert self.wait(lambda: self.st.transformer is not None or tab.run_btn.cget("state") == "normal", 3600)
        assert self.st.transformer is not None, f"failed: {self.rec.last()}"
        r = self.st.transformer
        tab.local_path = str(self.tmp / "no_model_here")
        tab.model_var.set("Local folder…")
        tab.offline_var.set(True)
        self.rec.clear()
        tab.run()
        self.wait(lambda: tab.run_btn.cget("state") == "normal", 120)
        assert self.rec.last("showerror"), "no message for a missing model"
        self.app.experiment.use_preset("Standard")
        return f"{note}: {r.verdict}, BERT {r.mean('bert'):.3f} vs TF-IDF {r.mean('tfidf'):.3f}; missing model reported"

    # run ------------------------------------------------------------------------
    def run_all(self) -> int:
        steps = [
            ("window, tabs, Back/Next, themes, text sizes", self.window),
            ("buttons pressed in the wrong order", self.wrong_order),
            ("seed box", self.seed),
            ("load every example dataset", self.load_files),
            ("drop repeated texts, dialect count in the audit", self.repeated_texts),
            ("Excel, TSV, cp1256 and broken files", self.odd_files),
            ("every cleaning step, stemmer and option", self.cleaning),
            ("experiment presets", self.presets),
            ("every model with every feature type", self.models_and_features),
            ("every metric, factorial design, error messages", self.metrics_and_designs),
            ("cancel a running experiment", self.cancel),
            ("full experiment and results", self.standard_run),
            ("topics: NMF and LDA, 2, 5 and 10 topics", self.topics),
            ("train, predict, model check", self.predict),
            ("every export, and the exported script re-run", self.exports),
            ("sessions", self.sessions),
            ("switching files clears old results", self.stale_results),
            ("Auto analysis", self.auto),
            ("switching files while jobs run", self.switch_during_run),
            ("one long job at a time", self.one_long_job_at_a_time),
            ("BERT check", self.bert),
        ]
        if self.quick:
            steps = [s for s in steps if s[1] not in (self.models_and_features,)]
        print(f"Checking AraPrepLab, temporary files in {self.tmp}\n", flush=True)
        for name, fn in steps:
            self.check(name, fn)
        failed = [r for r in self.results if not r[1]]
        lines = [f"{'PASS' if ok else 'FAIL'}  {name}  ({sec:.1f}s)" + (f"\n      {d}" if d else "")
                 for name, ok, d, sec in self.results]
        summary = f"\n{len(self.results) - len(failed)} of {len(self.results)} checks passed."
        report = ROOT / "check_app_report.txt"
        report.write_text("\n".join(lines) + summary + "\n", encoding="utf-8")
        print(summary, f"Report saved to {report}")
        self.app.destroy()
        return 1 if failed else 0


def main() -> None:
    utf8_output()
    ap = argparse.ArgumentParser(description="Click through every part of the AraPrepLab app.")
    ap.add_argument("--quick", action="store_true", help="skip the slow checks")
    ap.add_argument("--bert-model", default="", help="run the BERT check with this model (a key such as "
                                                     "camelbert_mix, a Hugging Face name, or a folder)")
    args = ap.parse_args()
    sys.exit(Checker(args.quick, args.bert_model).run_all())


if __name__ == "__main__":
    main()
