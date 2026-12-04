"""Repeated letters, stopwords with و, topic words, the dialect profile and dropping repeated texts."""
import json
from pathlib import Path

from arapreplab.cli import main
from arapreplab.core import PreprocessConfig, audit_dataset, fit_topics
from arapreplab.core.audit import dialect_profile
from arapreplab.core.normalize import reduce_repeats
from arapreplab.core.stopwords import remove_stopwords
from arapreplab.io import ActionLog, Session, load_session, save_session


def test_repeats_only_shortens_letters():
    assert reduce_repeats("جمييييل 2000 هههه") == "جميل 2000 ه"


def test_stopwords_with_and_attached():
    assert remove_stopwords("وهذه المطعم وفي جميل") == "المطعم جميل"
    assert remove_stopwords("ولا وما وطيب") == "ولا وما وطيب"


def test_topics_skip_common_words_and_show_real_words():
    texts = (["الاكل في المطعم لذيذ لكن المطاعم كثيرة", "المطاعم في بيروت انه والاكل طيب"] * 15
             + ["الطقس حار في الصيف والشمس قوية", "الشمس في الصيف حارة جدا"] * 15)
    result = fit_topics(texts, PreprocessConfig(stemmer="isri"), 2, "nmf", n_top_words=4, seed=1)
    words = {w for t in result.topics for w in t.words}
    assert not words & {"في", "لكن", "انه"}
    assert words <= {w for t in texts for w in t.split()}  # every shown word appears in the texts
    assert all(len(t.terms) == len(t.words) for t in result.topics)


def test_dialect_profile():
    rows, words = dialect_profile(["شو هيك الاكل", "الطعام جيد", "ايه ده"])
    assert rows == 2 and {w for w, _ in words} >= {"شو", "هيك", "ده"}
    assert audit_dataset(["شو هيك", "جيد"], ["a", "b"]).dialect_rows == 1
    # كيف is also MSA, so it does not count as a dialect word
    assert dialect_profile(["كيف الحال"])[0] == 0


def test_dropping_repeats_is_replayed_and_saved(tmp_path):
    log = ActionLog()
    log.start("data.csv", "text", "label", drop_duplicates=True)
    assert "drop_duplicates(subset=['text'])" in "\n".join(code for _, code in log.blocks())
    path = tmp_path / "s.json"
    save_session(Session("data.csv", "text", "label", drop_duplicates=True), path)
    assert load_session(path).drop_duplicates


def test_cli_dedup(tmp_path: Path, capsys):
    data = tmp_path / "d.csv"
    rows = ["text,label"] + ["ممتاز جدا,pos", "سيء جدا,neg"] * 12 + [f"نص رقم {i} جيد,pos" for i in range(10)] + \
        [f"نص رقم {i} سيء,neg" for i in range(10)]
    data.write_text("\n".join(rows), encoding="utf-8")
    main(["auto", str(data), "--preset", "quick", "--topics", "0", "--dedup", "--quiet", "--out", str(tmp_path / "o")])
    answer = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert answer["ok"] and answer["texts"] == 22
