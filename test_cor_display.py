#!/usr/bin/env python3
"""
Tests how PEBBL shows corrugator EMG (COR), on physiopipe's planted COR
recording (fixtures/cor_planted_75-140s.npz; see fixtures/README.md): a
held frown, an ordinary 0.3-mV burst and electrode pops in quiet muscle.

The COR row's scale comes from its quiet signal, so all three reach the
row's edge and can't be told apart by height (the render check, HLU
2026-11-01). The fix, checked here:

  1. A read-only full-range row, emg_cor_full, sits right under emg_cor
     whenever COR is reviewed and has data (guide rows on or off), never
     otherwise; it has COR's unit.
  2. Its scale is the recording's largest value, so the pops fill it while
     the burst and the frown stay well below.
  3. Both COR rows are kept inside their own band, in the viewer's copy
     only; the data saved reviews come from are untouched, and so is every
     other row (an ECG row in the same session).
  4. A whole Step 2 session: the row and its opening line are there; the
     saved review is the same as without the row, which is never saved.
  5. Step 3 (reconciliation) shows and clamps it the same way.
  6. Both COR rows are shown in µV (HLU, 2026-11-12): COR is stored in mV
     but is tiny there, and the viewer rounds its readout and scale-bar
     numbers to 2 decimals, so in mV most of it read "0.0 mV". Only the
     numbers on screen are multiplied by 1000. Step 3 now takes every row's
     unit, as Step 2 does; before, the full-range row kept MNE's default
     (µV, with numbers 1,000,000 times the file's).
  7. A range's numbers and its unit come from one source (HLU's plan of
     2026-12-26). Before, COR's range was saved, printed and logged as mV
     numbers labelled "µV". The saved review holds the column's own numbers
     with the column's own unit (mV, or "" when the file gives none PEBBL
     knows; RSP shown as rsp_raw takes rsp_raw's); the opening text, the
     over-90% warning and the tracking log hold the numbers as the viewer
     shows them, with its label. An EDA range is as before.

Run with: annotate_env\\Scripts\\python.exe test_cor_display.py
"""

import contextlib
import io
import json
import os
import shutil
import tempfile
from unittest.mock import patch

import mne
import numpy as np

import annotation_io
import processing_log
import session_summary_gui
import study_profile
from annotation_io import combine_with_reference_channels, run_stage_b
from channel_config import CHANNELS, FULL_RANGE_CHANNELS, FULL_RANGE_TEXT
from physio_io import (SIDECAR_UNIT_LABELS, build_raw, channel_value_ranges, clamp_display_rows, compute_scalings,
                       generate_synthetic_demo, sidecar_unit_labels, value_ranges_log_text)
from reconcile import run_stage_c

ORIGINAL = {k: dict(mne.defaults.DEFAULTS[k]) for k in ("units", "si_units", "scalings")}  # before any session
HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "fixtures", "cor_planted_75-140s.npz")
BURST, FROWN, POPS = range(3)  # the fixture's events, in its order
# The clamp centres each row on its mean before clipping; the viewer recentres on the mean of what it shows
# (MNE's remove_dc), which clipping shifts by a sliver. For high-pass-filtered COR, well under 2% of a row.
BAND = 0.5 + 0.02


def load_fixture():
    z = np.load(FIXTURE)
    assert z["source_sha256"] == "6d5ccc8d505b2aaf90a1b515eb40189ce02530a5ccf0c6b9cdca7be6e6534766"
    spans = [(int((a - z["start_s"]) * z["sfreq"]), int((b - z["start_s"]) * z["sfreq"])) for a, b in z["event_spans_s"]]
    return z["emg_cor"].astype(float), float(z["sfreq"]), spans


def recording(cor, sfreq):
    """A synthetic recording of the fixture's length, its EMG column replaced by the planted COR."""
    df, demo_sfreq = generate_synthetic_demo(duration_sec=len(cor) / sfreq)
    assert demo_sfreq == sfreq and len(df) == len(cor)
    df["emg_cor"] = cor
    return df


def row(raw, ch):
    """A row's data, picked by position: a row named "ecg" is ambiguous with MNE's "ecg" type."""
    return raw.get_data(picks=[raw.ch_names.index(ch)])[0]


def on_screen(raw, scalings, ch):
    """A row's values as the viewer places them: its mean removed, in row heights (MNE: data / (2 * scale))."""
    x = row(raw, ch)
    return (x - x.mean()) / (2 * scalings[raw.get_channel_types(picks=[raw.ch_names.index(ch)])[0]])


def main():
    cor, sfreq, spans = load_fixture()
    df = recording(cor, sfreq)
    reviewed = {"ecg": CHANNELS["ecg"], "emg_cor": CHANNELS["emg_cor"]}

    print("1. emg_cor_full sits under emg_cor when COR is reviewed and has data; never otherwise...")
    for guides in (True, False):
        combined = combine_with_reference_channels(reviewed, df, ppg_guide=guides)
        keys = list(combined)
        assert keys[keys.index("emg_cor") + 1] == "emg_cor_full", keys
    assert "emg_cor_full" not in combine_with_reference_channels({"ecg": CHANNELS["ecg"]}, df), "COR not reviewed"
    for empty, why in ((np.nan, "COR without data"), (0.0, "an all-zero placeholder, as in the synthetic demo")):
        no_cor = df.copy()
        no_cor["emg_cor"] = empty
        assert "emg_cor_full" not in combine_with_reference_channels(reviewed, no_cor), why
    units, _ = sidecar_unit_labels({"emg_cor": {"Units": "mV"}}, combine_with_reference_channels(reviewed, df))
    assert units.get("emg") == "µV" and units.get("eog") == "µV", "COR in mV is shown in µV, on both rows"
    units, _ = sidecar_unit_labels({"emg_cor": {"Units": "V"}, "ecg": {"Units": "mV"}},
                                   combine_with_reference_channels(reviewed, df))
    assert units == {"emg": "V", "eog": "V", "ecg": "mV"}, ("only COR in mV is converted", units)
    assert "µV" not in SIDECAR_UNIT_LABELS.values(), "µV must only ever label the mV-to-µV conversion"
    print("   OK")

    print("2-3. Its scale is the largest value; both COR rows stay in their band; nothing else changes...")
    full = combine_with_reference_channels(reviewed, df)
    raw = build_raw(df, full, sfreq)
    assert np.array_equal(row(raw, "emg_cor_full"), cor)
    assert raw.get_channel_types(picks=[raw.ch_names.index("emg_cor_full")]) == ["eog"]
    scalings = compute_scalings(df, full)
    assert scalings == {**compute_scalings(df, reviewed), "eog": scalings["eog"]}, "other rows' scales unchanged"
    assert np.isclose(scalings["eog"], np.max(np.abs(cor - cor.mean())))
    unclamped = on_screen(raw, scalings, "emg_cor")
    clamp_display_rows(raw, full, scalings)
    fine, wide = on_screen(raw, scalings, "emg_cor"), on_screen(raw, scalings, "emg_cor_full")
    assert np.abs(unclamped).max() > 3, "without the clamp, COR's tall parts run over the rows below"
    for shown in (fine, wide):
        assert np.abs(shown).max() <= BAND, np.abs(shown).max()
    peak = [{name: np.abs(shown[a:b]).max() for name, shown in (("fine", fine), ("full", wide))} for a, b in spans]
    assert all(p["fine"] > 0.49 for p in peak), f"on emg_cor all three reach the edge: {peak}"
    assert peak[POPS]["full"] > 0.49 and peak[BURST]["full"] < 0.2 and peak[FROWN]["full"] < 0.05, peak
    assert np.array_equal(row(raw, "ecg"), df["ecg"].to_numpy()), "the ECG row isn't clamped"
    assert np.array_equal(df["emg_cor"].to_numpy(), cor), "the data reviews are saved from are untouched"
    print(f"   OK: on emg_cor_full the pops reach {peak[POPS]['full']:.2f} of a row, the burst "
          f"{peak[BURST]['full']:.2f}, the frown {peak[FROWN]['full']:.3f}")

    print("4. A whole Step 2 session: the row and its line are shown; the saved review is as without it...")
    n = len(df)
    sidecar = {"Provenance": {"NumberOfSamples": n}, "ecg": {"Units": "mV"}, "emg_cor": {"Units": "mV"},
               "MachineQC": {"Channels": {"emg_cor": {"BadSegments": [[1000, 2000]], "Rule": "planted"}}}}
    tmp = tempfile.mkdtemp()
    seen = {}

    def capture(self, *args, **kwargs):
        seen["ch_names"] = list(self.ch_names)
        seen["rows"] = {ch: on_screen(self, kwargs["scalings"], ch) for ch in self.ch_names
                        if ch in ("emg_cor", "emg_cor_full")}
        seen["ecg"] = row(self, "ecg") if "ecg" in self.ch_names else None
        seen["units"] = {t: (mne.defaults.DEFAULTS["units"][t], mne.defaults.DEFAULTS["scalings"][t])
                         for t in ("emg", "eog", "ecg")}
        seen["scalings"] = dict(kwargs["scalings"])

    def mne_defaults_for(types):
        """Puts MNE's own unit defaults back, so each session must set COR's units itself."""
        for t in types:
            for k in ("units", "si_units", "scalings"):
                mne.defaults.DEFAULTS[k][t] = ORIGINAL[k][t]

    def session(initials, without_row=False, meta=None, channels=None, frame=None):
        out = io.StringIO()
        with patch.object(mne.io.RawArray, "plot", capture), \
             patch.object(processing_log, "LOCAL_SNAPSHOT_DIR", tmp), \
             patch.object(session_summary_gui, "show_session_summary", session_summary_gui.headless_decision()), \
             patch.object(annotation_io, "FULL_RANGE_CHANNELS", {} if without_row else FULL_RANGE_CHANNELS), \
             contextlib.redirect_stdout(out):
            run_stage_b((df if frame is None else frame).copy(), sfreq, dict(channels or reviewed), initials, tmp,
                        "sub-999_ses-run1_task-planted", "planted", sidecar=sidecar if meta is None else meta)
        with open(os.path.join(tmp, f"sub-999_ses-run1_task-planted_annotations_{initials}.json")) as f:
            return out.getvalue(), json.load(f)["channels"]

    try:
        mne_defaults_for(("emg", "eog"))
        text, with_row = session("aaa")
        step2_units = seen["units"]
        names = seen["ch_names"]
        assert names[names.index("emg_cor") + 1] == "emg_cor_full", names
        assert FULL_RANGE_TEXT in text, text[-1500:]
        assert all(np.abs(shown).max() <= BAND for shown in seen["rows"].values())
        assert np.array_equal(seen["ecg"], df["ecg"].to_numpy())
        text, without = session("bbb", without_row=True)
        assert "emg_cor_full" not in seen["ch_names"] and FULL_RANGE_TEXT not in text
        assert "emg_cor_full" not in with_row and set(with_row) == set(without), (set(with_row), set(without))
        assert with_row["emg_cor"]["bad_segments"] == without["emg_cor"]["bad_segments"] == [[1000, 2000]]
        assert with_row["ecg"]["indices"] == without["ecg"]["indices"]
        print("   OK")

        print("5. Step 3 (reconciliation) shows and clamps it the same way...")
        seen.clear()
        mne_defaults_for(("emg", "eog"))
        segments = {"emg_cor": {"mode": "segment", "bad_segments": [[1000, 2000]]}}
        with patch.object(mne.io.RawArray, "plot", capture), \
             patch.object(processing_log, "LOCAL_SNAPSHOT_DIR", tmp), \
             patch.object(session_summary_gui, "show_session_summary", session_summary_gui.headless_decision()), \
             contextlib.redirect_stdout(io.StringIO()) as out:
            run_stage_c(df.copy(), sfreq, {"emg_cor": CHANNELS["emg_cor"]}, tmp, "sub-999_ses-run1_task-planted",
                        "planted", segments, segments, "aaa", "bbb", reconciler="hlu", sidecar=sidecar)
        step3_units = seen["units"]
        names = seen["ch_names"]
        assert names[names.index("emg_cor") + 1] == "emg_cor_full", names
        assert FULL_RANGE_TEXT in out.getvalue()
        assert set(seen["rows"]) == {"emg_cor", "emg_cor_full"}
        assert all(np.abs(shown).max() <= BAND for shown in seen["rows"].values())
        print("   OK")

        print("6. Both COR rows are shown in µV, in Step 2 and in Step 3; ECG stays in mV...")
        for step, shown in (("Step 2", step2_units), ("Step 3", step3_units)):
            assert shown["emg"] == ("µV", 1000.0) and shown["eog"] == ("µV", 1000.0), (step, shown)
            assert shown["ecg"] == ("mV", 1.0), (step, shown)
        # The scale bar's number is twice the row's scale times the unit factor (mne_qt_browser), rounded to 2
        # decimals; the cursor readout is the value times the factor, rounded the same way.
        fine_bar_mv = 2 * seen["scalings"]["emg"]
        quiet_mv = float(np.percentile(np.abs(cor - cor.mean()), 75))
        assert round(fine_bar_mv, 2) < 0.1 and round(quiet_mv, 2) == 0.0, "in mV the numbers were unreadable"
        assert round(fine_bar_mv * 1000, 2) >= 1 and round(quiet_mv * 1000, 2) > 0, "in µV they read"
        assert np.array_equal(df["emg_cor"].to_numpy(), cor), "the data stay in mV"
        print(f"   OK: emg_cor's scale bar reads {fine_bar_mv * 1000:.2f} µV (was {round(fine_bar_mv, 2)} mV); "
              f"quiet COR reads about {quiet_mv * 1000:.2f} µV (was {round(quiet_mv, 2)} mV)")

        print("7. A range's numbers and its unit come from one source: the column's in the saved review, the "
              "viewer's in the text and the tracking log...")
        cor_label = CHANNELS["emg_cor"]["label"]
        with_eda = {"ecg": CHANNELS["ecg"], "emg_cor": CHANNELS["emg_cor"], "eda": CHANNELS["eda"]}

        def low_mean_high(frame, column):
            values = frame[column].dropna()
            return float(values.min()), float(values.mean()), float(values.max())

        lo, mean, hi = low_mean_high(df, "emg_cor")
        eda_lo, eda_mean, eda_hi = low_mean_high(df, "eda")

        def unit_session(initials, cor_units, bad=(1000, 2000)):
            """A Step 2 session on COR with the given sidecar Units; then the tracking log's text, as taken after it."""
            meta = {"Provenance": {"NumberOfSamples": n}, "ecg": {"Units": "mV"}, "eda": {"Units": "microsiemens"},
                    "MachineQC": {"Channels": {"emg_cor": {"BadSegments": [list(bad)], "Rule": "planted"}}}}
            if cor_units:
                meta["emg_cor"] = {"Units": cor_units}
            mne_defaults_for(("emg", "eog"))
            text, saved = session(initials, meta=meta, channels=with_eda)
            _stored, shown = channel_value_ranges(df, with_eda, meta)
            return text, saved, value_ranges_log_text(shown, with_eda)

        # mV in the file: saved in mV; shown and logged as the screen has it, times 1000 with µV.
        text, saved, log_text = unit_session("ccc", "mV")
        assert saved["emg_cor"]["value_range"] == {"min": lo, "mean": mean, "max": hi, "unit": "mV"}, (
            saved["emg_cor"]["value_range"])
        in_uv = f"{cor_label}: {lo * 1000:.2f}-{hi * 1000:.2f} µV (mean {mean * 1000:.2f})"
        assert f"     {in_uv}\n" in text.split("Real value ranges:")[1], text[-1500:]
        assert in_uv.replace("µ", "u") in log_text.split("; ") and "µ" not in log_text, log_text
        # Positive control: EDA's saved range and its line are what they were before this rule.
        eda_line = f"EDA: {eda_lo:.2f}-{eda_hi:.2f} µS (mean {eda_mean:.2f})"
        assert saved["eda"]["value_range"] == {"min": eda_lo, "mean": eda_mean, "max": eda_hi, "unit": "µS"}
        assert f"     {eda_line}\n" in text and eda_line.replace("µ", "u") in log_text.split("; "), log_text
        # V in the file: nothing is rescaled, so saved and shown agree.
        text, saved, log_text = unit_session("ddd", "V")
        in_v = f"{cor_label}: {lo:.2f}-{hi:.2f} V (mean {mean:.2f})"
        assert saved["emg_cor"]["value_range"] == {"min": lo, "mean": mean, "max": hi, "unit": "V"}
        assert f"     {in_v}\n" in text and in_v in log_text.split("; "), (text[-1500:], log_text)
        # No Units in the file: the saved unit is unknown, never the screen's "µV".
        _text, saved, _log = unit_session("eee", None)
        assert saved["emg_cor"]["value_range"] == {"min": lo, "mean": mean, "max": hi, "unit": ""}, (
            saved["emg_cor"]["value_range"])
        # The over-90% warning (a study that doesn't keep the machine's COR stretches) quotes the shown range.
        assert "emg_cor" not in study_profile.active().keep_machine_stretches
        text, _saved, _log = unit_session("fff", "mV", bad=(0, int(0.95 * n)))
        assert f"only ranges from {lo * 1000:.3g} to {hi * 1000:.3g} µV." in text, text[-3000:]
        # RSP shown as rsp_raw: the saved range is rsp_raw's, with rsp_raw's unit, whatever rsp's is.
        belt = df.copy()
        belt["rsp_raw"] = belt["rsp"] * 1000.0 + 5.0
        belt_meta = {"Provenance": {"NumberOfSamples": n}, "rsp": {"Units": "V"}, "rsp_raw": {"Units": "mV"},
                     "MachineQC": {"Channels": {}}}
        raw_lo, raw_mean, raw_hi = low_mean_high(belt, "rsp_raw")
        study_profile.activate(study_profile.StudyProfile(name="raw-row", task="planted", path="test", sha256="test",
                                                          raw_rows=["rsp_raw"]))
        try:
            text, saved = session("ggg", meta=belt_meta, channels={"rsp": CHANNELS["rsp"]}, frame=belt)
        finally:
            study_profile.activate(study_profile.BUILT_IN)
            mne_defaults_for(("resp", "seeg"))
        assert "rsp_raw" in seen["ch_names"] and "rsp" not in seen["ch_names"], seen["ch_names"]
        assert saved["rsp"]["value_range"] == {"min": raw_lo, "mean": raw_mean, "max": raw_hi, "unit": "mV"}, (
            saved["rsp"]["value_range"])
        assert f"     {CHANNELS['rsp']['label']}: {raw_lo:.2f}-{raw_hi:.2f} mV (mean {raw_mean:.2f})\n" in text, (
            text[-1500:])
        print(f"   OK: saved {lo:.4f} to {hi:.4f} mV; shown and logged as {in_uv!r}; no Units saves ''; "
              f"EDA unchanged ({eda_line!r}); rsp_raw's range saved in mV")
        mne_defaults_for(("emg", "eog"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\nALL COR DISPLAY TESTS PASSED.")


if __name__ == "__main__":
    main()
