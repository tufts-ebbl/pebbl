#!/usr/bin/env python3
"""
Tests provenance.py's per-channel content hash against the byte-exact
definition shared with physioProcess (request R7; reference script
physioProcess/phase_c_20260925/physioprocess_column-hash-reference_20260926.py):

  - known answers: sub-001 run 1's ecg, ppg and ppg_peaks hash to the
    physioProcess maintainer's test vectors for the file from the sdi
    re-make HLU accepted on 2027-01-01 (3b1ca62: 1619b8ff0d30...14334,
    e911c7658fac...3654c, 97df1dfb7317...ced55, computed by the maintainer's
    reference script on its own copy and sent before this test was run on
    the new file; in the rewrite of 2026-12-24, b4df9a9: ecg and ppg the
    same, ppg_peaks 1f0579c29e51...43263; before that, 1d74b15: ecg
    9ac73527262d...4504e, ppg 4ec43a9a88a6...2a893). Needs the lab's real
    test data (testdata.py);
  - known answers without real data: a synthetic file whose five columns
    hash to the values physioProcess's own reference script printed for the
    same bytes (2026-10-31), covering mixed CRLF/LF, empty fields, "1.0" vs
    "1" vs "0.5120", and negative and scientific-notation values;
  - CRLF and LF line endings give the same hash (negative control for the
    line-terminator rule);
  - changing one written value, even only its formatting ("1.0" -> "1"),
    changes the hash; an empty field (a missing value) hashes as b"";
  - provenance_mismatch() flags a changed sample count or hash, and stays
    silent when either side has no provenance.

Run with: annotate_env\\Scripts\\python.exe test_provenance.py
"""

import gzip
import hashlib
import json
import os
import shutil
import tempfile

import testdata
from provenance import channel_provenance, column_sha256, provenance_mismatch

# The copy of sub-001 run 1 in test_input/run8/ (the folder name is
# historical). Since 2027-01-01 it is the file from the sdi re-make HLU
# accepted that day (physioProcess 3b1ca62: thirteen columns, with rsp_raw
# and ppg_raw; pulse marks on the first hump). The vectors below are the
# physioProcess maintainer's, computed by its reference script on its own
# copy and sent on 2027-01-01 before this test was run on the new file
# (physioprocess-column-sha256-v1). ecg and ppg are the values of the
# rewrite of 2026-12-24 (b4df9a9), which the re-make left as they were;
# ppg_peaks is new (it was 1f0579c29e51...43263). The pipeline commit is
# fixed so that an older copy, or a new data file next to an old sidecar,
# can't pass. Before the rewrite of 2026-12-24 (1d74b15, from 2026-10-03):
# ecg 9ac73527262d...4504e, ppg 4ec43a9a88a6...2a893.
SUB001 = testdata.path("sub-001_ses-run1_task-sdi_physio.tsv.gz")
SUB001_VECTORS = {
    "ecg": "1619b8ff0d30ca907be2a011a1ab2b191496f67a87c0547ecb9bc2856d414334",
    "ppg": "e911c7658fac3eefb9f747ba1fd51e13652aa0158f66e36b4ba211bf1c03654c",
    "ppg_peaks": "97df1dfb731755a80382e2c459ffe1b899d471d9f1807a45dfaaaef21cdced55",
}
SUB001_PIPELINE_COMMIT = "3b1ca627ce0d934fd53d4d087370418a9f76fdff"

# A synthetic physio file (no header; 2 CRLF and 3 LF line endings) and the
# hashes physioProcess's reference script printed for exactly these bytes:
# phase_c_20260925/physioprocess_column-hash-reference_20260926.py, SHA-256
# 682fe58cec4f...dfff8fd8, run unchanged by the physioProcess maintainer on
# 2026-10-31 and matched by a second implementation it wrote from the definition.
SYNTHETIC_COLUMNS = ["ecg", "ppg", "ppg_peaks", "sbp", "event"]
SYNTHETIC_BYTES = (b"0.512\t1.0\t0\t\t20\r\n"
                   b"-0.031\t1\t1\t118.25\t20\n"
                   b"1e-05\t-2.5\t0\t\t30\r\n"
                   b"0.000\t\t0\t119\t30\n"
                   b"0.5120\t3.25\t1\t119.0\t0\n")
SYNTHETIC_VECTORS = {
    "ecg": "fc7cdcaefff733b755fbd8ecb5b9c6af1bd5f18a086532ac95e2db6a9834e425",
    "ppg": "928e483bcbe130c46a2bcbae0c6433978cc4bfc22f25ccccbe2b35a494d12c70",
    "ppg_peaks": "c4398c7508e159f3891a00b48f42d0e60a01bba488d5b3273f0818e764c946af",
    "sbp": "2a797a381e6bd63b9a457abf8863b1f873d3c6ad2561d2a24fad71f69f25f719",
    "event": "f75b5ad108e68ca6f9092355e06c4730396581e3e274dbc810dfecb7d09cf0d7",
}


def write_gz(path, text_bytes):
    with gzip.open(path, "wb") as f:
        f.write(text_bytes)


def main():
    print("1. sub-001 run 1 matches the physioProcess maintainer's test vectors...")
    if os.path.exists(SUB001):
        with open(SUB001.replace("_physio.tsv.gz", "_physio.json"), encoding="utf-8-sig") as f:
            sidecar = json.load(f)
        assert sidecar["Provenance"]["PipelineCommit"] == SUB001_PIPELINE_COMMIT, (
            "the copy in test_input/run8/ isn't from the 2027-01-01 re-make (see the comment above SUB001)",
            sidecar["Provenance"]["PipelineCommit"])
        hashes = column_sha256(SUB001, sidecar["Columns"], wanted=["ecg", "ppg", "ppg_peaks"])
        assert hashes["ecg"].startswith("1619b8ff0d30") and hashes["ecg"].endswith("14334"), hashes
        assert hashes["ppg"].startswith("e911c7658fac") and hashes["ppg"].endswith("3654c"), hashes
        assert hashes["ppg_peaks"].startswith("97df1dfb7317") and hashes["ppg_peaks"].endswith("ced55"), hashes
        assert hashes == SUB001_VECTORS, hashes
        prov = channel_provenance(SUB001, sidecar, ["ppg"], 742091)
        assert prov["ppg"] == {"number_of_samples": 742091, "pipeline_commit": SUB001_PIPELINE_COMMIT,
                               "signal_sha256": SUB001_VECTORS["ppg"],
                               "signal_sha256_def": "physioprocess-column-sha256-v1"}, prov
        print("   OK: " + ", ".join(f"{c} {hashes[c][:12]}...{hashes[c][-5:]}" for c in ("ecg", "ppg", "ppg_peaks")))
    else:
        testdata.skip("1. sub-001 run 1's published ecg, ppg and ppg_peaks hashes")

    tmp = tempfile.mkdtemp()
    try:
        print("1b. A synthetic file matches physioProcess's reference script's hashes (no real data needed)...")
        synthetic = os.path.join(tmp, "sub-900_ses-run1_task-synthetic_physio.tsv.gz")
        write_gz(synthetic, SYNTHETIC_BYTES)
        assert column_sha256(synthetic, SYNTHETIC_COLUMNS) == SYNTHETIC_VECTORS
        assert column_sha256(synthetic, SYNTHETIC_COLUMNS, wanted=["sbp"]) == {"sbp": SYNTHETIC_VECTORS["sbp"]}
        # Negative control: one value written differently ("0.512" -> "0.5120") changes only its column.
        write_gz(synthetic, SYNTHETIC_BYTES.replace(b"0.512\t1.0", b"0.5120\t1.0", 1))
        changed = column_sha256(synthetic, SYNTHETIC_COLUMNS)
        assert [c for c in SYNTHETIC_COLUMNS if changed[c] != SYNTHETIC_VECTORS[c]] == ["ecg"], changed
        print("   OK: all five columns")

        print("2. The definition itself: line endings don't matter; values and formatting do; empty = b''...")
        cols = ["a", "b"]
        lf, crlf = os.path.join(tmp, "lf.tsv.gz"), os.path.join(tmp, "crlf.tsv.gz")
        write_gz(lf, b"1.0\t\n2.5\t1\n")
        write_gz(crlf, b"1.0\t\r\n2.5\t1\r\n")
        h_lf, h_crlf = column_sha256(lf, cols), column_sha256(crlf, cols)
        assert h_lf == h_crlf, (h_lf, h_crlf)
        assert h_lf["a"] == hashlib.sha256(b"1.0\n2.5\n").hexdigest()
        assert h_lf["b"] == hashlib.sha256(b"\n1\n").hexdigest(), "an empty field hashes as the empty byte string"
        reformatted = os.path.join(tmp, "fmt.tsv.gz")
        write_gz(reformatted, b"1\t\n2.5\t1\n")
        assert column_sha256(reformatted, cols)["a"] != h_lf["a"] and column_sha256(reformatted, cols)["b"] == h_lf["b"]
        print("   OK")

        print("3. provenance_mismatch()...")
        saved = {"number_of_samples": 10, "signal_sha256": "x"}
        assert provenance_mismatch(saved, {"number_of_samples": 10, "signal_sha256": "x"}) is None
        assert "samples" in provenance_mismatch(saved, {"number_of_samples": 11, "signal_sha256": "x"})
        assert "changed" in provenance_mismatch(saved, {"number_of_samples": 10, "signal_sha256": "y"})
        assert provenance_mismatch(None, saved) is None and provenance_mismatch(saved, None) is None
        # The hash definition is tagged; an entry without the tag is v1; a different tag can't be compared.
        tagged = {**saved, "signal_sha256_def": "physioprocess-column-sha256-v1"}
        assert provenance_mismatch(saved, tagged) is None
        assert "different definition" in provenance_mismatch({**saved, "signal_sha256_def": "v2"}, tagged)
        assert channel_provenance(None, {}, ["ppg"], 5) == {}
        print("   OK")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nALL PROVENANCE TESTS PASSED.")


if __name__ == "__main__":
    main()
