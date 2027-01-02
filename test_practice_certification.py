#!/usr/bin/env python3
"""
Tests practice_certification.py (key version 5, 2026-10-04) against answers
known in advance:
  1. make writes sub-990 runs 1 and 2 (loadable by the tool's own reader) and
     the encoded answer key in the practice folder; the key round-trips;
  2. a PERFECT review passes every channel in both runs;
  3. the UNTOUCHED starting marks, saved through the real Step 2 code (viewer
     mocked), fail and name what to fix (missed beats, extra marks, the
     machine's missed artifact and false flag);
  4. deleting the premature beat or marking a real skin conductance response
     fails; a PPG mark on either crest of a two-humped pulse passes, and two
     marks on one pulse count as an extra; beats inside the RA's own bad
     stretch are excused;
  5. the command-line scorer reads the run from the file name;
  6. the tool's interval check flags the premature beat (so RAs look at it,
     and must keep it).
Items 7 to 9 are described where they run. Key version 9 (2027-01-01; HLU's
plan of 2026-12-26 and its amendment 1):
 10. the files have the real sdi files' thirteen columns; rsp_raw is the
     planted belt; the rsp, ppg and sbp texts are the real files'; dbp keeps
     its column and machine check but has no answers, and a review that
     holds dbp is scored without it; a version-8 key is refused;
 11. under sdi's settings (breathing on rsp_raw, no diastolic) a breathing
     session shows rsp_raw, saves under rsp, cuts off no planted case and
     stops if the column is missing; SBP opens; DBP is refused; a review that
     follows the key passes with no diastolic line. Without those settings
     the same files open as before;
 12. the three texts and the thirteen columns are those of a real sdi file
     (sub-001 run 1's sidecar; needs the lab's real test data, testdata.py).

Run with: annotate_env\\Scripts\\python.exe test_practice_certification.py
"""

import contextlib
import copy
import gzip
import io
import json
import os
import shutil
import tempfile
from unittest.mock import patch

import mne
import numpy as np

import practice_certification as pc
import session_summary_gui
import study_profile
import testdata
from annotation_io import check_interval_regularity, run_stage_b
from channel_config import CHANNELS, select_channels
from physio_io import load_physio_tsv, read_sidecar, sidecar_path_for

session_summary_gui.show_session_summary = session_summary_gui.headless_decision()

# The texts RAs read in the real sdi files (physioProcess 3b1ca62, as its maintainer gave them on 2027-01-01):
# the practice files carry them word for word.
REAL_TEXTS = {
    "rsp": ("Breathing belt around the participant's torso. Review it on rsp_raw, the belt as recorded; the "
            "filtered copy is for analysis. Each rise and fall is one breath."),
    "ppg": ("Finger pulse signal from the CareTaker, filtered to make each heartbeat's pulse easy to see. Each "
            "pulse should have one mark, on its top. Leave a mark that is already on the top of its pulse, even if "
            "the pulse has two humps and the mark is on the lower one. If a pulse has no mark, add one at its "
            "tallest point. Where the CareTaker lost the signal or was not recording, the trace shows slow, smooth "
            "curves instead of pulses; these stretches are already marked as bad. This channel is empty if the "
            "CareTaker recorded no pulse for this run."),
    "sbp": ("Systolic (upper) blood pressure from the CareTaker finger cuff, one reading per heartbeat, so the "
            "trace steps from value to value. Gaps where the CareTaker had no reading are blank and already marked "
            "as bad, as are the rare implausible values. Your marks here count for diastolic (lower) blood "
            "pressure too."),
}
# sdi's settings as HLU's master has them (pebbl-private studies/sdi.toml, 2027-01-01).
SDI_SETTINGS = ('schema_version = 1\nname = "sdi"\ntask = "sdi"\nraw_rows = ["rsp_raw"]\n'
                'channels = ["ecg", "rsp", "ppg", "eda", "sbp"]\n')


def perfect(run_key):
    channels = {}
    for ch, truth in run_key["channels"].items():
        if truth["mode"] == "point":
            channels[ch] = {"mode": "point", "indices": list(truth["true_peaks"])}
        else:
            channels[ch] = {"mode": "segment", "bad_segments": [[a["start"], a["end"]] for a in truth["artifacts"]]}
    return {"initials": "key", "channels": channels}


def main():
    tmp = tempfile.mkdtemp(prefix="practice_cert_")
    try:
        practice = os.path.join(tmp, "practice")
        print("1. make: sub-990 runs 1 and 2 plus the encoded key in the practice folder...")
        with contextlib.redirect_stdout(io.StringIO()):
            written, key_path = pc.make(practice, seed=2024, plain_key_copy=os.path.join(tmp, "staff", "key.json"))
        assert key_path == os.path.join(practice, "practice_key.pebbl") and len(written) == 2
        with open(key_path, encoding="utf-8") as f:
            raw_key = f.read()
        assert raw_key.startswith(pc.KEY_HEADER) and '"true_peaks"' not in raw_key, "not readable at a glance"
        key = pc.load_key(key_path)
        assert key == pc.load_key(os.path.join(tmp, "staff", "key.json")), "the plain copy is the same key"
        assert key["version"] == pc.KEY_VERSION and sorted(key["runs"]) == ["1", "2"]
        for run, tsv in zip(pc.RUNS, written):
            assert f"ses-run{run}" in tsv
            df, sfreq = load_physio_tsv(tsv)
            assert sfreq == 1000 and len(df) == pc.DURATION_SEC * 1000 and list(df.columns) == pc.COLUMNS
            sidecar = read_sidecar(sidecar_path_for(tsv))
            assert sidecar["Provenance"]["Practice"] is True and sidecar["Provenance"]["NumberOfSamples"] == len(df)
            assert df["sbp"].isna().any(), "blank no-reading stretches"
        run1 = key["runs"]["1"]
        assert set(run1["channels"]) == {"ecg", "bad_ecg", "ppg", "bad_ppg", "rsp", "eda", "sbp"}
        assert any(len(a) > 1 for a in run1["channels"]["ppg"]["accept"]), "some pulses have two crests"
        print(f"   OK: runs 1 and 2; ECG beats {[len(key['runs'][r]['channels']['ecg']['true_peaks']) for r in pc.RUNS]}")

        print("2. A perfect review passes every channel in both runs...")
        for run in pc.RUNS:
            ok, results, lines = pc.score_run(key, perfect(key["runs"][run]), run)
            assert ok and all(results.values()), "\n".join(lines)
        print("   OK")

        print("3. The untouched starting marks, saved through the real Step 2 code, fail and say what to fix...")
        tsv = written[0]
        df, sfreq = load_physio_tsv(tsv)
        sidecar = read_sidecar(sidecar_path_for(tsv))
        review = os.path.join(tmp, "review")
        everything_but_ppg = {k: v for k, v in select_channels(None).items() if k in df.columns}
        with patch.object(mne.io.RawArray, "plot", return_value=None), contextlib.redirect_stdout(io.StringIO()):
            run_stage_b(df, sfreq, everything_but_ppg, "zz", review, "sub-990_ses-run1_task-sdi", "practice",
                        sidecar=sidecar, ecg_ppg_guide=False)
            result = run_stage_b(df, sfreq, select_channels(["ppg"]), "zz", review, "sub-990_ses-run1_task-sdi",
                                 "practice", sidecar=sidecar)
        with open(result.saved_path) as f:
            untouched = json.load(f)
        for ch in ("rsp", "eda", "sbp", "dbp"):
            assert untouched["channels"][ch]["bad_segments"] == sidecar["MachineQC"]["Channels"][ch]["BadSegments"], ch
        ok, results, lines = pc.score_run(key, untouched, "1")
        text = "\n".join(lines)
        assert not ok and results["bad_ppg"] is True, (results, text)
        assert "OK   finger-pulse dropout" in text, "the machine's dropout mark is right, and it's bad_ppg's only one"
        assert "the weak, odd pulse" not in text, "key 8: the small pulse after the premature beat is a pulse"
        assert "OK   the small pulse after the premature beat: a real pulse, keep its mark" in text, \
            "the machine's seed marks it, so the untouched review keeps it"
        for ch in ("ecg", "bad_ecg", "ppg", "rsp", "eda", "sbp"):
            assert results[ch] is False, (ch, text)
        assert "dbp" in untouched["channels"] and "dbp" not in results and "DBP" not in text, "dbp is never scored"
        assert "extra mark(s) where there's no heartbeat" in text and "with no mark within 20 ms" in text, text
        for ch in ("rsp", "eda", "sbp"):
            missed = run1["channels"][ch]["machine_qc"]["missed"]
            assert f"FIX  {missed}" in text, (ch, missed)
        assert "the machine's mark on shallow breathing (flagged by mistake)" in text, text
        print(f"   OK: {sum(1 for v in results.values() if not v)} channels NOT YET; missed beats, extras, the "
              f"machine's missed artifacts and false flags all listed")

        print("4. Traps, either crest, two marks on one pulse, beats inside the RA's own bad stretch...")
        sub = perfect(run1)
        pvc = run1["channels"]["ecg"]["traps"][0]["sample"]
        sub["channels"]["ecg"]["indices"].remove(pvc)
        scr = run1["channels"]["eda"]["traps"][0]
        sub["channels"]["eda"]["bad_segments"].append([scr["start"], scr["end"]])
        ok, results, lines = pc.score_run(key, sub, "1", ["ecg", "eda", "ppg"])
        text = "\n".join(lines)
        assert results == {"ecg": False, "eda": False, "ppg": True}, results
        assert "premature (early) beat: real, keep its mark" in text and "skin conductance response" in text
        sub = perfect(run1)
        ppg = run1["channels"]["ppg"]
        i = next(k for k, a in enumerate(ppg["accept"]) if len(a) > 1)
        top = ppg["true_peaks"][i]
        other = next(c for c in ppg["accept"][i] if c != top)
        sub["channels"]["ppg"]["indices"] = [other if x == top else x for x in sub["channels"]["ppg"]["indices"]]
        assert pc.score_run(key, sub, "1", ["ppg"])[1] == {"ppg": True}, "the other hump counts"
        sub["channels"]["ppg"]["indices"].append(top)
        ok, results, lines = pc.score_run(key, sub, "1", ["ppg"])
        assert results == {"ppg": False} and "1 extra mark(s)" in "\n".join(lines), lines
        noise = run1["channels"]["bad_ecg"]["artifacts"][0]
        sub = perfect(run1)
        sub["channels"]["ecg"]["indices"] = [x for x in sub["channels"]["ecg"]["indices"]
                                             if not noise["start"] <= x < noise["end"]]
        ok, results, lines = pc.score_run(key, sub, "1", ["ecg", "bad_ecg"])
        assert ok and "inside your bad stretches (fine)" in "\n".join(lines), lines
        sub["channels"]["bad_ecg"]["bad_segments"] = []
        assert pc.score_run(key, sub, "1", ["ecg"])[1] == {"ecg": False}, "unmarked noise: the beats there count"
        print("   OK")

        print("5. The command-line scorer finds the run in the file name...")
        path = os.path.join(tmp, "sub-990_ses-run2_task-sdi_annotations_key.json")
        with open(path, "w") as f:
            json.dump(perfect(key["runs"]["2"]), f)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = pc.main(["score", "--key", key_path, "--annotations", path])
        assert code == 0 and "run 2" in out.getvalue() and "OVERALL: PASS" in out.getvalue(), out.getvalue()
        print("   OK")

        print("6. The tool's interval check flags the premature beat in a perfect ECG...")
        with contextlib.redirect_stdout(io.StringIO()):
            flagged = check_interval_regularity({"ecg": {"mode": "point", "indices": run1["channels"]["ecg"]["true_peaks"]}},
                                                {"ecg": CHANNELS["ecg"]}, sfreq)
        assert any(abs(onset - pvc / sfreq) < 2.0 for _ch, onset, *_ in flagged), flagged
        print(f"   OK: flagged near {pvc / sfreq:.1f} s")

        print("7. The ends of a run aren't scored (HLU, 2026-10-05: a correct mark on a visible beat at ~179.7 s "
              "was called extra, because the key leaves out the last 0.6 s); the premature beat's key sample is "
              "the top of the final signal...")
        n = run1["n_samples"]
        ecg_df, _ = load_physio_tsv(os.path.join(practice, "sub-990", "ses-run1", "beh",
                                                 "sub-990_ses-run1_task-sdi_physio.tsv.gz"))
        signal = ecg_df["ecg"].to_numpy()
        last_true = max(run1["channels"]["ecg"]["true_peaks"])
        tail = signal[last_true + 400:]  # a beat after the key's last one, if the run has one there
        sub = perfect(run1)
        sub["channels"]["ecg"]["indices"].append(n - 300)   # in the last second: never "extra"
        sub["channels"]["ecg"]["indices"].append(int(0.2 * sfreq))  # in the first half second: never "extra"
        assert pc.score_run(key, sub, "1", ["ecg"])[1] == {"ecg": True}, "edge marks aren't extra"
        sub = perfect(run1)
        sub["channels"]["ecg"]["indices"] = [i for i in sub["channels"]["ecg"]["indices"] if i < n - 1000]
        dropped = len(perfect(run1)["channels"]["ecg"]["indices"]) - len(sub["channels"]["ecg"]["indices"])
        ok, _res, lines = pc.score_run(key, sub, "1", ["ecg"])
        assert ok, f"beats in the last second aren't required ({dropped} left unmarked): {lines}"
        sub["channels"]["ecg"]["indices"].append(n - 5000)  # 5 s from the end is scored as usual
        assert not pc.score_run(key, sub, "1", ["ecg"])[0], "an extra mark away from the ends still fails"
        assert signal[pvc] == signal[max(0, pvc - 30):pvc + 31].max(), "the PVC's key sample is the final signal's top"
        print(f"   OK: marks in the first 0.5 s / last 1.0 s are never extra; beats there aren't required "
              f"({len(tail)} samples after the key's last beat); the PVC sample is the signal's top")

        print("8. RSP (HLU, 2026-10-05: mark bad wherever you can't see where each breath peaks): the flat held "
              "breath and real clipping (tops cut flat at the run's maximum) are artifacts; the sigh is one whole "
              "breath; the 'marked bad where the signal is fine' line is a total and says where...")
        rsp_key = run1["channels"]["rsp"]
        kinds = [a["type"] for a in rsp_key["artifacts"]]
        assert any(k.startswith("flat line (a held breath)") for k in kinds), kinds
        assert any(k.startswith("clipped breath tops") for k in kinds), kinds
        assert [t["type"].split(":")[0] for t in rsp_key["traps"]] == ["a sigh (one deep breath)", "shallow breathing"]
        rsp_signal = ecg_df["rsp"].to_numpy()
        clip = next(a for a in rsp_key["artifacts"] if a["type"].startswith("clipped"))
        at_max = np.flatnonzero(rsp_signal >= rsp_signal.max() - 1e-9)
        assert len(at_max) > 0.5 * sfreq and clip["start"] <= at_max.min() and at_max.max() < clip["end"], \
            "the flat tops sit at the run's maximum, inside the clipping artifact"
        sigh = rsp_key["traps"][0]
        assert 2.5 <= (sigh["end"] - sigh["start"]) / sfreq <= 8.0, "a whole breath"
        sub = perfect(run1)
        sub["channels"]["rsp"]["bad_segments"] += [[sigh["start"], sigh["end"]]]
        ok, _res, lines = pc.score_run(key, sub, "1", ["rsp"])
        fine_line = next(line for line in lines if "marked bad where the signal is fine" in line)
        assert not ok and "s in all marked bad" in fine_line, fine_line
        assert f"at {sigh['start'] / sfreq:.1f}-" in fine_line, fine_line
        print(f"   OK: {fine_line.strip()}")

        print("9. PPG (key 8; HLU, 2026-11-08: one bad_ppg guidance for sdi and urglab): the small pulse after the "
              "premature beat is a pulse to mark, not a bad_ppg stretch; marking up to 2 s either side of the "
              "dropout is fine...")
        bad_ppg = run1["channels"]["bad_ppg"]
        [drop] = bad_ppg["artifacts"]
        assert drop.get("leeway_sec") == 2.0
        [small] = run1["channels"]["ppg"]["traps"]
        assert "small pulse after the premature beat" in small["type"] and small["sample"] in \
            run1["channels"]["ppg"]["true_peaks"]
        sub = perfect(run1)
        sub["channels"]["bad_ppg"]["bad_segments"] = [[drop["start"] - 1900, drop["end"] + 1900]]
        assert pc.score_run(key, sub, "1", ["bad_ppg"])[1] == {"bad_ppg": True}, "1.9 s each side of the dropout"
        sub["channels"]["bad_ppg"]["bad_segments"][0] = [drop["start"] - 4500, drop["end"] + 4500]
        assert pc.score_run(key, sub, "1", ["bad_ppg"])[1] == {"bad_ppg": False}, "4.5 s each side is too much"
        sub = perfect(run1)
        sub["channels"]["ppg"]["indices"].remove(small["sample"])
        ok, _res, lines = pc.score_run(key, sub, "1", ["ppg", "bad_ppg"])
        assert not ok and any(l.startswith("  FIX  the small pulse after the premature beat") for l in lines), lines
        sub["channels"]["bad_ppg"]["bad_segments"].append([small["sample"] - 300, small["sample"] + 300])
        ok, results, lines = pc.score_run(key, sub, "1", ["ppg", "bad_ppg"])
        assert not ok and results == {"ppg": False, "bad_ppg": True}, \
            "marking it bad_ppg instead of giving it a peak fails PPG: it's a pulse to keep"
        print("   OK: the small pulse is a pulse to keep (unmarked, or marked bad_ppg instead, fails PPG); 1.9 s "
              "around the dropout passes, 4.5 s doesn't")

        print("10. Key version 9: the real sdi files' thirteen columns; rsp_raw is the planted belt; the rsp, ppg "
              "and sbp texts are the real files'; dbp keeps its column and machine check but has no answers; a "
              "version-8 key is refused...")
        assert pc.KEY_VERSION == 9 and pc.KEY_VERSIONS == {"sdi": 9, "urglab": 4}
        assert pc.COLUMNS == ["ecg", "rsp", "ppg", "eda", "sbp", "dbp", "ecg_peaks", "rsp_peaks", "ppg_peaks",
                              "eda_peaks", "event", "rsp_raw", "ppg_raw"]
        for run, run_tsv in zip(pc.RUNS, written):
            with gzip.open(run_tsv, "rt") as f:
                assert len(f.readline().rstrip("\n").split("\t")) == 13, "thirteen fields in the first row"
            frame, _ = load_physio_tsv(run_tsv)
            meta = read_sidecar(sidecar_path_for(run_tsv))
            assert meta["Columns"] == pc.COLUMNS
            assert frame["rsp_raw"].notna().all() and np.array_equal(frame["rsp_raw"].to_numpy(),
                                                                      frame["rsp"].to_numpy()), "the belt as made"
            assert meta["rsp_raw"]["Units"] == meta["rsp"]["Units"] == "V"
            assert meta["ppg_raw"]["Units"] == "arbitrary" and frame["ppg_raw"].notna().all()
            assert not np.array_equal(frame["ppg_raw"].to_numpy(), frame["ppg"].to_numpy()), "before the band-pass"
            assert "dbp" not in key["runs"][run]["channels"], "no diastolic answers"
            assert frame["dbp"].notna().any() and meta["MachineQC"]["Channels"]["dbp"]["BadSegments"], \
                "dbp stays in the files, with its machine check"
            assert {ch: meta[ch]["Description"] for ch in REAL_TEXTS} == REAL_TEXTS
        ok, results, lines = pc.score_run(dict(key, version=8), perfect(run1), "1")
        assert not ok and results == {} and "(version 8)" in lines[0] and "(version 9)" in lines[0] \
            and "make the practice folder again" in lines[0], lines
        sub = perfect(run1)
        sub["channels"]["dbp"] = {"mode": "segment", "bad_segments": [[1000, 2000]]}  # e.g. a review from key 8
        ok, results, lines = pc.score_run(key, sub, "1")
        assert ok and "dbp" not in results and "DBP" not in "\n".join(lines), lines
        ok, results, lines = pc.score_run(key, sub, "1", ["sbp", "dbp"])
        assert ok and results == {"sbp": True} and "DBP: NOT SCORED (this practice has no answers for it)" in lines
        ok, results, lines = pc.score_run(key, sub, "1", ["dbp"])
        assert not ok and results == {} and "DBP: NOT SCORED (this practice has no answers for it)" in lines, lines
        print("   OK")

        print("11. Under sdi's settings (breathing on rsp_raw, no diastolic): RSP shows rsp_raw and saves under rsp; "
              "no planted case is cut off; a file without the column stops; SBP opens; DBP is refused; a review "
              "that follows the key passes with no diastolic line. Without them, as before...")
        seen = {}

        def capture(self, *args, **kwargs):
            seen["rows"] = list(self.ch_names)
            seen["scalings"] = dict(kwargs["scalings"])
            seen["rsp_raw"] = (self.get_data(picks=[self.ch_names.index("rsp_raw")])[0].copy()
                               if "rsp_raw" in self.ch_names else None)

        def step2(frame, channels, folder, run, tsv_path, meta):
            """One Step 2 session (viewer mocked): what it printed and the channels it saved."""
            with patch.object(mne.io.RawArray, "plot", capture), contextlib.redirect_stdout(io.StringIO()) as out:
                result = run_stage_b(frame, sfreq, channels, "zz", os.path.join(tmp, folder),
                                     f"sub-990_ses-run{run}_task-sdi", "practice", sidecar=meta, tsv_path=tsv_path)
            with open(result.saved_path) as f:
                return out.getvalue(), json.load(f)["channels"]

        _text, saved = step2(df, select_channels(["rsp"]), "as_before", "1", tsv, sidecar)
        assert "rsp" in seen["rows"] and "rsp_raw" not in seen["rows"], seen["rows"]
        assert "raw_column" not in saved["rsp"]["provenance"], "without the setting the extra column is ignored"
        settings = os.path.join(tmp, study_profile.PROFILE_FILE)
        with open(settings, "w", encoding="utf-8") as f:
            f.write(SDI_SETTINGS)
        study_profile.activate(study_profile.read_profile(settings))
        try:
            assert set(select_channels(None)) == {"ecg", "rsp", "eda", "sbp"}, "what sdi reviews, PPG on its own"
            try:
                select_channels(["dbp"])
                raise AssertionError("a session asked for dbp must stop")
            except SystemExit as e:
                assert "This study (sdi) doesn't review DBP" in str(e), str(e)
            sizes = []
            for run, run_tsv in zip(pc.RUNS, written):
                frame, _ = load_physio_tsv(run_tsv)
                meta = read_sidecar(sidecar_path_for(run_tsv))
                text, saved = step2(frame, select_channels(["rsp"]), "sdi_settings", run, run_tsv, meta)
                assert "rsp_raw" in seen["rows"] and "rsp" not in seen["rows"], seen["rows"]
                assert f"RSP: {REAL_TEXTS['rsp']}" in text, "rsp's text is the one printed"
                assert saved["rsp"]["provenance"]["raw_column"] == "rsp_raw"
                assert len(saved["rsp"]["provenance"]["raw_signal_sha256"]) == 64
                assert saved["rsp"]["bad_segments"] == meta["MachineQC"]["Channels"]["rsp"]["BadSegments"]
                # The row is cut beyond 2.5 times its scale either side of its mean (channel_config.RAW_ROWS).
                belt = frame["rsp_raw"].to_numpy()
                limit = 2.5 * seen["scalings"]["seeg"]
                reach = float(np.abs(belt - belt.mean()).max())
                assert reach < limit and np.array_equal(seen["rsp_raw"], belt), (run, reach, limit)
                sizes.append(f"run {run}: farthest point {reach:.3f} V from the mean, cut at {limit:.3f} V")
                channels = pc.channels_to_score(list(select_channels(None)) + ["ppg"])
                ok, results, lines = pc.score_run(key, perfect(key["runs"][run]), run, channels)
                assert ok and set(results) == {"ecg", "bad_ecg", "rsp", "eda", "sbp", "ppg", "bad_ppg"}, lines
                assert "DBP" not in "\n".join(lines), lines
            _text, saved = step2(df, select_channels(["sbp"]), "sdi_settings_sbp", "1", tsv, sidecar)
            assert "sbp" in saved and "sbp" in seen["rows"]
            try:
                step2(df.drop(columns=["rsp_raw"]), select_channels(["rsp"]), "no_raw_row", "1", tsv, sidecar)
                raise AssertionError("a breathing review of a file without rsp_raw must stop")
            except SystemExit as e:
                assert "has no rsp_raw column" in str(e), str(e)
        finally:
            study_profile.activate(study_profile.BUILT_IN)
        print(f"   OK: {'; '.join(sizes)}")

        print("12. The rsp, ppg and sbp texts and the thirteen columns are a real sdi file's own (sub-001 run 1)...")
        real_tsv = testdata.path("sub-001_ses-run1_task-sdi_physio.tsv.gz")
        if os.path.exists(real_tsv):
            with open(real_tsv.replace("_physio.tsv.gz", "_physio.json"), encoding="utf-8-sig") as f:
                real = json.load(f)
            differ = {ch: (real.get(ch) or {}).get("Description") for ch, text in REAL_TEXTS.items()
                      if (real.get(ch) or {}).get("Description") != text}
            assert not differ, differ
            assert real["Columns"] == pc.COLUMNS, real["Columns"]
            print("   OK: word for word, and the same columns in the same order")
        else:
            testdata.skip("12. the real sdi files' rsp, ppg and sbp texts and columns")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nALL PRACTICE CERTIFICATION TESTS PASSED.")


if __name__ == "__main__":
    main()
