#!/usr/bin/env python3
"""
RA certification practice: a simulated participant (sub-990, runs 1 and 2)
with known answers, an answer key, and automatic scoring (HLU 2026-10-04;
the key's version is KEY_VERSION below).

    make   -- lab staff, once: writes sub-990 (runs 1 and 2) in the lab's
              usual sub-XXX/ses-runY/beh/*_physio.tsv.gz + .json layout into a
              PRACTICE folder (on Box: a "practice" folder next to
              "derivatives"), and the answer key into that folder too
              (practice_key.pebbl, encoded so it isn't readable at a glance).
    score  -- scores an RA's saved *_annotations_<initials>.json for one run
              and prints a PASS/FAIL report per channel.

RAs normally never run this: the PEBBL form's "Practice for certification"
box opens sub-990 from the practice folder, and after each Step 2 save PEBBL
scores the review, shows the report, and offers to show the RA's marks next
to the answer key (view only). Trainees build their own ECG template in
Step 1 first, as on real data.

The recordings (simulated, never participant data)
  ECG  neurokit2's ECGSYN model (realistic P-QRS-T beats with heart-rate
       variability), made to look like scanner ECG: enlarged T waves, narrow
       gradient spikes, baseline wander, noise, one premature beat, and one
       stretch of heavy noise where R peaks can't be found (to mark bad_ecg).
       The true R peaks come from the clean simulation.
  PPG  CareTaker-shaped pulses (an early systolic hump, the main hump, a
       dicrotic wave), one per true heartbeat, passed through the pipeline's
       0.5-8 Hz band-pass, with a device dropout (a zero run, smoothed into a
       low arc). neurokit2's pulse model lacks CareTaker's two humps, so the
       shape is built here.
  RSP  neurokit2's breathmetrics model, with a sigh, a breath hold, shallow
       breathing and clipped tops (all real: leave them) and two stretches
       where the belt stopped recording (mark them).
  EDA  neurokit2 tonic level and noise, plus skin conductance responses (real:
       leave them) and an electrode lift, motion spikes and a stuck sensor
       (mark them).
  SBP/DBP  one reading per pulse, with blank no-reading stretches, BP inside
       the PPG dropout, a recalibration (held flat) and an implausible spike
       (mark them all). DBP is in the file with its machine check, as in
       real files, but sdi doesn't review it (HLU, 2027-01-01), so from key
       version 9 the key has no DBP answers and nothing about it is scored.
  rsp_raw, ppg_raw  as in the real files of 2027-01-01. rsp_raw is the belt
       as recorded, the row sdi's breathing is reviewed on (the study's
       raw_rows setting); nothing filters the practice belt, so it equals
       rsp. ppg_raw is the pulse before the band-pass; it is never shown.
  As on real files, ppg/rsp/eda/sbp/dbp start with a machine check (the
  sidecar's MachineQC) that is deliberately partly wrong: per channel it
  misses one artifact and falsely flags one clean stretch.

Scoring (by outcome, so any starting marks work: a Step 1 template or the
automatic detections)
  ECG/PPG: every true beat needs one mark within 20 ms (ECG) or 30 ms (PPG)
    of it; for PPG any crest of that pulse counts (either hump; HLU's
    "don't move a mark between humps", 2026-10-04). Beats inside the RA's own
    bad stretches are excused; the bad stretches themselves are scored as the
    bad_ecg/bad_ppg channel. Missed beats and extra marks are listed with
    their times; the premature beat (ECG) must be kept, and so must the small
    pulse after it (PPG: give it a peak on its tallest bump; HLU, 2026-11-08,
    one bad_ppg guidance for sdi and urglab).
  Segment channels: every artifact at least 80% marked, no real event or
    machine false flag more than 25% marked, at most 2 s marked outside the
    artifacts (1 s of leeway around each; 2 s around the PPG dropout).

Usage (lab staff)
  annotate_env\\Scripts\\python.exe practice_certification.py make --out-dir "<Box>\\DATA\\Processed\\physioProcessing\\practice"
  annotate_env\\Scripts\\python.exe practice_certification.py score --key "<practice folder>\\practice_key.pebbl" --annotations <file> [--channels ecg,bad_ecg]
"""

import argparse
import base64
import json
import os
import re
import secrets
import sys
import zlib

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

FS = 1000
DURATION_SEC = 180
PRACTICE_SUBJECT = "990"
RUNS = ("1", "2")
KEY_VERSION = 9  # 5 (2026-10-04): neurokit2 signals, runs 1 and 2, outcome scoring, key in the practice folder
#                 6 (2026-10-05, HLU's practice run): a textbook PVC; RSP flat hold and real clipping are artifacts
#                 7 (2026-10-05, HLU): the weak pulse after the PVC is a bad_ppg stretch to mark, not a pulse to keep
#                 8 (2026-11-08, HLU: "I want sdi and urglab to follow the same bad_ppg guidance"): the weak pulse
#                   after the PVC is a pulse to mark again; the signals are unchanged, only the key
#                 9 (2027-01-01; HLU's plan of 2026-12-26 and its amendment 1): the files gain rsp_raw (the belt
#                   as recorded, which sdi's breathing is now reviewed on) and ppg_raw, as the real files have;
#                   the rsp, ppg and sbp texts are the real files'; the key has no dbp answers (sdi doesn't
#                   review diastolic pressure). The other columns and every other answer are unchanged
# One key version per study (HLU, 2026-11-08: "a change to a study's practice data bumps *that study's* key
# version"). An sdi key has no "study" field, so its bytes don't change; urglab keys (practice_urglab.py) say
# "study": "urglab" and hold several practice participants under "subjects".
KEY_VERSIONS = {"sdi": KEY_VERSION, "urglab": 4}  # urglab 2 (2026-11-08, A7): physiopipe's own computer marks;
#                                                   3 (2026-11-08, HLU's pilot): a real PPG hand movement, and the
#                                                   small pulse after the premature beat is a pulse to keep;
#                                                   4 (2026-11-10): physiopipe's refreshed texts (a new EDA
#                                                   Description and four Rules); the signals are unchanged
KEY_FILENAME = "practice_key.pebbl"
KEY_HEADER = "PEBBL practice answer key (encoded; lab staff: practice_certification.py score)\n"

PASS_CRITERIA = {
    "tolerance_ms": {"ecg": 20, "ppg": 30},
    "artifact_min_coverage": 0.80,
    "trap_max_coverage": 0.25,
    "max_seconds_marked_outside": 2.0,
    "artifact_leeway_sec": 1.0,
}

# Scoring skips the first 0.5 s and last 1.0 s of a run (HLU, 2026-10-05): the key leaves out beats cut off
# at the ends (the last 0.6 s), so a correct mark on a visible beat there was counted as "extra".
EDGE_SEC = (0.5, 1.0)
# Marking up to this far on either side of the PPG dropout is fine (HLU, 2026-10-05: the 1 s leeway was
# too tight there; the machine already pre-marks 0.6 s each side, and RAs round out to the next pulses).
DROPOUT_LEEWAY_SEC = 2.0
PVC_COUPLING = 0.66        # the premature beat comes this far through the normal beat-to-beat interval
PPG_HUMP_GAP = 0.12        # s between the early and the main systolic hump
PPG_PULSE_DELAY = 0.30     # s from the R peak to the pulse's main hump
PPG_MASK_DILATION = 600    # samples each side, as physioProcess widens zero runs

# The real sdi files' thirteen columns, in their order (physioProcess 3b1ca62, 2027-01-01).
COLUMNS = ["ecg", "rsp", "ppg", "eda", "sbp", "dbp", "ecg_peaks", "rsp_peaks", "ppg_peaks", "eda_peaks", "event",
           "rsp_raw", "ppg_raw"]
# Key channels an RA is scored on. dbp has a column and a machine check but no answers (key version 9).
NOT_SCORED = ("dbp",)
COLUMN_INFO = {
    "ecg": ("mV", "The heart's electrical signal (ECG), filtered to reduce scanner noise. Each tall, sharp spike is "
                  "one heartbeat. Stretches with heavy scanner noise can make beats hard to see."),
    # rsp, ppg and sbp: the real files' texts, word for word (the sdi maintainer's, 2027-01-01). sbp's "already
    # marked as bad" is not fully true here: the practice machine check is partly wrong on purpose (MachineQC Rule).
    "rsp": ("V", "Breathing belt around the participant's torso. Review it on rsp_raw, the belt as recorded; the "
                 "filtered copy is for analysis. Each rise and fall is one breath."),
    "ppg": ("arbitrary", "Finger pulse signal from the CareTaker, filtered to make each heartbeat's pulse easy to "
                         "see. Each pulse should have one mark, on its top. Leave a mark that is already on the top "
                         "of its pulse, even if the pulse has two humps and the mark is on the lower one. If a pulse "
                         "has no mark, add one at its tallest point. Where the CareTaker lost the signal or was not "
                         "recording, the trace shows slow, smooth curves instead of pulses; these stretches are "
                         "already marked as bad. This channel is empty if the CareTaker recorded no pulse for this "
                         "run."),
    "eda": ("microsiemens", "Skin conductance (the sweat response). Rises lasting a few seconds are normal responses."),
    "sbp": ("mmHg", "Systolic (upper) blood pressure from the CareTaker finger cuff, one reading per heartbeat, so "
                    "the trace steps from value to value. Gaps where the CareTaker had no reading are blank and "
                    "already marked as bad, as are the rare implausible values. Your marks here count for diastolic "
                    "(lower) blood pressure too."),
    "dbp": ("mmHg", "Diastolic (lower) blood pressure from the CareTaker finger cuff, one reading per heartbeat. Gaps "
                    "with no reading are blank."),
    "event": ("code", "Task phase at each moment: 0 = outside the task, 20 = baseline, 30 = reading, 40 = imagery, "
                      "50 = recovery, 65 = ratings."),
    "rsp_raw": ("V", "The breathing belt as recorded, before any filter. Breathing is reviewed on this row."),
    "ppg_raw": ("arbitrary", "The CareTaker finger pulse before filtering. Not reviewed."),
}

# Where things are planted, per run (seconds; lengths in seconds). Hand-placed
# so nothing overlaps within a channel and every kind of item appears in both runs.
RUN_PLANS = {
    "1": {
        "heart_rate": 72, "pvc_at": 95.0, "mhd_heavy": (40.0, 25.0),
        "spikes_at": (18.3, 52.7, 77.1, 133.4, 161.9), "ecg_noise": (118.0, 4.0),
        "ecg_missed": (22.0, 61.0, 150.0), "ecg_on_t": (88.0, 170.0), "ecg_misplaced": (140.0,),
        "ppg_flips": (30.0, 65.0, 100.0, 145.0), "ppg_dropout_near": 125.0,
        "ppg_missed": (35.0, 84.0, 156.0), "ppg_on_dicrotic": (50.0, 110.0), "ppg_on_slope": (75.0,),
        "rsp_dead": ((35.0, 6.0), (150.0, 4.0)), "rsp_sigh": 120.0, "rsp_hold": (70.0, 8.0),
        "rsp_shallow": (95.0, 15.0), "rsp_clip": (160.0, 10.0),
        "eda_scrs": (20.0, 58.0, 101.0, 146.0, 165.0), "eda_lift": (40.0, 2.5), "eda_spikes": (85.0, 1.2),
        "eda_flat": (128.0, 5.0),
        "bp_recal": (50.0, 8.0), "bp_spike": (112.0, 1.5), "bp_blank": (30.0, 3.0), "bp_sliver": (75.0, 1.2),
        "bp_false": {"sbp": (150.0, 6.0), "dbp": (165.0, 6.0)},
    },
    "2": {
        "heart_rate": 66, "pvc_at": 60.0, "mhd_heavy": (100.0, 25.0),
        "spikes_at": (12.5, 44.2, 97.8, 141.3, 170.6), "ecg_noise": (30.0, 4.0),
        "ecg_missed": (80.0, 125.0, 160.0), "ecg_on_t": (20.0, 110.0), "ecg_misplaced": (55.0,),
        "ppg_flips": (25.0, 70.0, 120.0, 150.0), "ppg_dropout_near": 85.0,
        "ppg_missed": (40.0, 100.0, 165.0), "ppg_on_dicrotic": (15.0, 130.0), "ppg_on_slope": (55.0,),
        "rsp_dead": ((140.0, 5.0), (45.0, 5.0)), "rsp_sigh": 85.0, "rsp_hold": (110.0, 8.0),
        "rsp_shallow": (20.0, 15.0), "rsp_clip": (160.0, 8.0),
        "eda_scrs": (15.0, 48.0, 95.0, 132.0, 160.0), "eda_lift": (70.0, 2.5), "eda_spikes": (110.0, 1.2),
        "eda_flat": (35.0, 5.0),
        "bp_recal": (120.0, 8.0), "bp_spike": (60.0, 1.5), "bp_blank": (150.0, 3.0), "bp_sliver": (95.0, 1.2),
        "bp_false": {"sbp": (20.0, 6.0), "dbp": (40.0, 6.0)},
    },
}


# --------------------------------------------------------------------------
# Signal construction
# --------------------------------------------------------------------------

def _gauss(t, center, width, amplitude):
    return amplitude * np.exp(-0.5 * ((t - center) / width) ** 2)


def _span(start_sec, length_sec):
    return int(round(start_sec * FS)), int(round((start_sec + length_sec) * FS))


def _nearest(values, target):
    return int(np.argmin(np.abs(np.asarray(values, dtype=float) - target)))


def _refine_max(signal, index, half=15):
    lo, hi = max(0, index - half), min(len(signal), index + half + 1)
    return lo + int(np.argmax(signal[lo:hi]))


def _lowpass(x, cutoff):
    return sosfiltfilt(butter(3, cutoff, btype="lowpass", fs=FS, output="sos"), x)


def _build_ecg(rng, plan, n, t):
    """ECG from neurokit2's ECGSYN model, made scanner-like. Returns (ecg, true R peaks, PVC R, artifacts)."""
    import neurokit2 as nk
    clean = np.asarray(nk.ecg_simulate(duration=DURATION_SEC, sampling_rate=FS, heart_rate=plan["heart_rate"],
                                       heart_rate_std=3, method="ecgsyn", random_state=int(rng.integers(2**31))))[:n]
    _, info = nk.ecg_peaks(clean, sampling_rate=FS, method="neurokit")
    r = [_refine_max(clean, int(p)) for p in info["ECG_R_Peaks"] if 40 <= p < n - 600]
    r = np.asarray(sorted(set(r)))
    ecg = clean.copy()
    baseline = float(np.median(clean))
    r_amp = float(np.median(clean[r])) - baseline

    # A premature ventricular beat (PVC): remove beat k and put a wide, oddly shaped beat with a large
    # T wave pointing the other way PVC_COUPLING of the way from beat k-1, after that beat's T wave; the
    # next beat keeps its time (a full compensatory pause). HLU (2026-10-05): v5's PVC was narrow, sat on
    # the previous T wave and looked like an artifact; this one has the textbook shape (QRS about 0.16 s).
    k = max(1, min(len(r) - 2, _nearest(r / FS, plan["pvc_at"])))
    lo, hi = int(r[k] - 0.30 * FS), int(r[k] + 0.45 * FS)
    ecg[lo:hi] = np.linspace(ecg[lo], ecg[hi], hi - lo)
    pvc_t = (r[k - 1] + PVC_COUPLING * (r[k] - r[k - 1])) / FS
    plo, phi = int((pvc_t - 0.20) * FS), int((pvc_t + 0.65) * FS)
    tt = t[plo:phi]
    ecg[plo:phi] += (_gauss(tt, pvc_t, 0.032, 1.5 * r_amp)              # broad R
                     + _gauss(tt, pvc_t + 0.075, 0.032, -0.55 * r_amp)  # deep, broad S
                     + _gauss(tt, pvc_t + 0.29, 0.095, -0.70 * r_amp))  # large T, opposite to the QRS
    pvc_r = _refine_max(ecg, int(round(pvc_t * FS)))
    true_r = np.asarray(sorted([int(x) for i, x in enumerate(r) if i != k] + [pvc_r]))

    # Enlarged T waves (scanner MHD), more so in one stretch.
    heavy_lo, heavy_hi = _span(*plan["mhd_heavy"])
    for i, p in enumerate(true_r[:-1]):
        if p == pvc_r:
            continue
        a, b = int(p + 0.12 * FS), int(min(p + 0.42 * FS, true_r[i + 1] - 0.08 * FS))
        if b <= a + 10:
            continue
        line = np.linspace(ecg[a], ecg[b], b - a)
        gain = 2.4 if heavy_lo <= p < heavy_hi else 1.7
        ecg[a:b] = line + (ecg[a:b] - line) * gain

    # Baseline wander and noise.
    ecg += 0.08 * r_amp * np.sin(2 * np.pi * 0.25 * t) + rng.normal(0, 0.025 * r_amp, n)

    # Narrow gradient spikes, kept at least 0.2 s from any R peak.
    for s in plan["spikes_at"]:
        c = int(s * FS)
        near = true_r[np.argmin(np.abs(true_r - c))]
        if abs(near - c) < 0.2 * FS:
            c = int(near + 0.35 * FS)
        ecg[c - 3:c + 4] += r_amp * 1.15 * (1 - np.abs(np.arange(-3, 4)) / 4)

    # Heavy noise where R peaks can't be found: mark it bad_ecg.
    nlo, nhi = _span(*plan["ecg_noise"])
    burst = rng.normal(0, 1, nhi - nlo)
    burst = burst / np.std(burst) * 0.9 * r_amp + _lowpass(rng.normal(0, 1, nhi - nlo), 3.0) * 2.5 * r_amp
    ecg[nlo:nhi] += burst
    artifacts = [{"type": "heavy scanner noise: R peaks can't be found here (mark it bad_ecg)", "start": nlo,
                  "end": nhi}]
    # The PVC's top is rounded, so its key sample is the highest point of the FINAL signal (after the
    # noise), which is where a reviewer's box over it lands.
    final_pvc = _refine_max(ecg, pvc_r, half=30)
    true_r = np.where(true_r == pvc_r, final_pvc, true_r)
    return ecg, true_r, final_pvc, artifacts


def _seed_with_errors(signal, true_peaks, detected, plan_missed, plan_extra, plan_misplaced, protect, rng):
    """The automatic detections the review starts from: a detector's own output, plus planted mistakes."""
    seed = set(int(x) for x in detected)
    true_peaks = np.asarray(true_peaks)
    used = set(protect)

    def pick(time_sec):
        for i in np.argsort(np.abs(true_peaks / FS - time_sec)):
            if int(true_peaks[i]) not in used:
                used.add(int(true_peaks[i]))
                return int(true_peaks[i])
        raise RuntimeError("no free beat to plant a mistake on")

    def drop_near(sample, tol=40):
        for s in [s for s in seed if abs(s - sample) <= tol]:
            seed.discard(s)

    for time_sec in plan_missed:
        drop_near(pick(time_sec))
    for time_sec, offset in plan_extra:
        seed.add(_refine_max(signal, int(pick(time_sec) + offset * FS), half=40))
    for time_sec, offset in plan_misplaced:
        p = pick(time_sec)
        drop_near(p)
        seed.add(int(p + offset * FS))
    return sorted(seed)


def _peaks_column(indices, n):
    col = np.zeros(n, dtype=bool)
    idx = np.asarray([i for i in indices if 0 <= i < n], dtype=int)
    col[idx] = True
    return col


def _local_maxima(x, lo, hi):
    seg = x[lo:hi]
    return [lo + i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] > seg[i + 1]]


def _build_ppg(rng, plan, n, t, true_r, pvc_r):
    """CareTaker-shaped finger pulse, one per true heartbeat, with a smoothed device dropout."""
    centers = [r / FS + PPG_PULSE_DELAY + rng.normal(0, 0.004) for r in true_r]
    flips = {_nearest(centers, x) for x in plan["ppg_flips"]}
    pvc_i = int(np.where(true_r == pvc_r)[0][0])
    ppg = 0.2 * np.sin(2 * np.pi * 0.1 * t) + rng.normal(0, 0.01, n)
    for i, c in enumerate(centers):
        amp = 0.45 if i == pvc_i else 1.0  # the premature beat ejects less blood
        early = (0.95 if i in flips else 0.5) * amp
        lo, hi = int(max(0, (c - 0.35) * FS)), int(min(n, (c + 0.6) * FS))
        tt = t[lo:hi]
        ppg[lo:hi] += (_gauss(tt, c, 0.04, amp) + _gauss(tt, c - PPG_HUMP_GAP, 0.025, early)
                       + _gauss(tt, c + 0.30, 0.06, 0.35 * amp))
    # The dropout covers one whole pulse and sits in the diastoles on either side.
    kb = _nearest(centers, plan["ppg_dropout_near"])
    drop_lo = int((centers[kb] + 0.35) * FS)
    drop_hi = int((centers[kb + 2] - PPG_HUMP_GAP - 0.30) * FS)
    ppg[drop_lo:drop_hi] = 0.0
    unfiltered = ppg.copy()  # the ppg_raw column: the pulse as made, zero through the dropout
    ppg = sosfiltfilt(butter(3, [0.5, 8.0], btype="bandpass", fs=FS, output="sos"), ppg)

    pulses = []  # (center index, top, acceptable crests)
    for i, c in enumerate(centers):
        lo, hi = int(round((c - PPG_HUMP_GAP - 0.05) * FS)), int(round((c + 0.05) * FS))
        if hi >= n or (drop_lo / FS <= c + 0.05 and c - PPG_HUMP_GAP - 0.05 <= drop_hi / FS):
            continue
        top = lo + int(np.argmax(ppg[lo:hi]))
        floor = float(np.min(ppg[lo:hi]))
        height = ppg[top] - floor
        crests = [m for m in _local_maxima(ppg, lo, hi) if ppg[m] - floor >= 0.6 * height]
        pulses.append((i, top, sorted(set(crests + [top]))))
    tops = np.asarray([p[1] for p in pulses])
    accept = [p[2] for p in pulses]
    flip_crest = {p[1]: min(p[2]) for p in pulses if p[0] in flips and len(p[2]) > 1}
    pvc_top = next(p[1] for p in pulses if p[0] == pvc_i)
    # The weak pulse after the premature beat, trough to trough: HLU (2026-10-05) reads it as an
    # artifact and wants it marked bad_ppg, since a peak you can't trust can't be placed reliably.
    # It runs from the trough before it to the end of its own wave (top + 0.45 s, past its dicrotic
    # wave), not across the quiet pause after it, so marking the odd pulse itself is enough.
    j = int(np.searchsorted(tops, pvc_top))
    weak_lo = int(tops[j - 1] + np.argmin(ppg[tops[j - 1]:pvc_top]))
    weak_hi = int(min(pvc_top + 0.45 * FS, pvc_top + np.argmin(ppg[pvc_top:tops[j + 1]])))

    # The machine's marks: every pulse top (on the early hump on some beats, as the machine does), plus mistakes.
    detected = [flip_crest.get(top, top) for top in tops]
    extra = [(x, 0.30) for x in plan["ppg_on_dicrotic"]] + [(x, -0.06) for x in plan["ppg_on_slope"]]
    seed = _seed_with_errors(ppg, tops, detected, plan["ppg_missed"], extra[:len(plan["ppg_on_dicrotic"])],
                             [(x, -0.06) for x in plan["ppg_on_slope"]], [pvc_top], rng)
    arc = [i for i in range(drop_lo + 60, drop_hi - 60) if ppg[i] == ppg[i - 50:i + 51].max()]
    if arc:
        seed = sorted(set(seed) | {max(arc, key=lambda i: ppg[i])})  # a machine mark on the dropout's arc
    return ppg, tops, accept, pvc_top, seed, (drop_lo, drop_hi), (weak_lo, weak_hi), unfiltered


def _taper(length, ease_sec=1.5):
    """0 at both ends rising to 1 over ease_sec (a raised cosine), for changes that ease in and out."""
    taper = np.ones(length)
    edge = min(int(ease_sec * FS), length // 3)
    taper[:edge] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, edge))
    taper[length - edge:] = taper[:edge][::-1]
    return taper


def _build_rsp(rng, plan, n, t):
    """Breathing from neurokit2, with real oddities to leave alone and dead-belt stretches to mark."""
    import neurokit2 as nk
    rsp = np.asarray(nk.rsp_simulate(duration=DURATION_SEC, sampling_rate=FS, respiratory_rate=15,
                                     method="breathmetrics", random_state=int(rng.integers(2**31))))[:n]
    _, info = nk.rsp_peaks(rsp, sampling_rate=FS)
    troughs = np.asarray([int(x) for x in info["RSP_Troughs"] if x == x])
    peaks = np.asarray([int(x) for x in info["RSP_Peaks"] if x == x])
    top = float(np.percentile(rsp[peaks], 50))
    bottom = float(np.percentile(rsp[troughs], 50))
    traps = []

    # A sigh: one whole breath (trough to trough, 2.5-8 s) twice as deep. v5 took the nearest two
    # detected troughs, which in run 2 were 0.17 s apart, so that run had no visible sigh.
    gaps = np.diff(troughs) / FS
    whole = np.flatnonzero((gaps >= 2.5) & (gaps <= 8.0))
    j = int(whole[np.argmin(np.abs(troughs[whole] / FS - plan["rsp_sigh"]))])
    a, b = troughs[j], troughs[j + 1]
    line = np.linspace(rsp[a], rsp[b], b - a)
    rsp[a:b] = line + (rsp[a:b] - line) * 2.0
    traps.append({"type": "a sigh (one deep breath): real, leave it", "start": int(a), "end": int(b)})

    # The RSP rule (HLU, 2026-10-05): mark bad wherever you can't see where each breath peaks, because
    # "it's not possible to reliably place a peak that one can't see". So a flat stretch (here a held
    # breath) and clipped tops are artifacts; a sigh and shallow breathing, whose peaks show, are not.
    artifacts = []

    # A held breath after breathing in: flat, with a small heartbeat ripple. No breath peaks: bad.
    h0 = peaks[_nearest(peaks / FS, plan["rsp_hold"][0])]
    h1 = h0 + int(plan["rsp_hold"][1] * FS)
    hold = rsp[h0] + 0.02 * (top - bottom) * np.sin(2 * np.pi * 1.2 * t[: h1 - h0]) + rng.normal(0, 0.003, h1 - h0)
    ramp = np.linspace(0, 1, 500)
    rsp[h0:h1] = hold
    rsp[h1:h1 + 500] = hold[-1] * (1 - ramp) + rsp[h1:h1 + 500] * ramp
    artifacts.append({"type": "flat line (a held breath): no breath peaks to see, mark it bad", "start": int(h0),
                      "end": int(h1)})

    # Shallow breathing: the breaths and their peaks still show, so not bad. It eases in and out over
    # 1.5 s (v5 switched abruptly, leaving a step an RA could take for an artifact).
    s0, s1 = _span(*plan["rsp_shallow"])
    mean = float(np.mean(rsp[s0:s1]))
    rsp[s0:s1] = mean + (rsp[s0:s1] - mean) * (1 - 0.65 * _taper(s1 - s0))
    traps.append({"type": "shallow breathing: real, leave it", "start": s0, "end": s1})

    # Real clipping: a few deep in-breaths (from normal troughs) run past the belt's ceiling, the highest
    # value in the run (just above the sigh's top), so their tops are cut flat there. v5 cut breaths at
    # 60% of a normal breath, below breaths elsewhere, which isn't clipping. The depth eases in and out
    # over 1.5 s. The artifact runs from the trough before the first cut top to the trough after the last.
    c0, c1 = _span(*plan["rsp_clip"])
    ceiling = float(max(rsp[:c0].max(), rsp[c1:].max())) + 0.03 * (top - bottom)  # just above the sigh
    base = float(np.percentile(rsp[c0:c1], 5))
    local_top = float(np.percentile(rsp[c0:c1], 95))
    depth = max(1.6, 1.25 * (ceiling - base) / max(local_top - base, 1e-9))
    rsp[c0:c1] = np.minimum(base + (rsp[c0:c1] - base) * (1 + (depth - 1) * _taper(c1 - c0)), ceiling)
    cut = c0 + np.flatnonzero(rsp[c0:c1] >= ceiling)
    before, after = troughs[troughs <= cut[0]], troughs[troughs >= cut[-1]]
    k0 = int(before[-1]) if len(before) else c0
    k1 = int(after[0]) if len(after) else c1
    artifacts.append({"type": "clipped breath tops (the belt hit its maximum): no breath peaks to see, mark it bad",
                      "start": k0, "end": k1})

    # The belt stopped recording: a dead-flat line.
    for start, length in plan["rsp_dead"]:
        d0, d1 = _span(start, length)
        rsp[d0:d1] = bottom - 0.15 * (top - bottom) + rng.normal(0, 2e-5, d1 - d0)
        artifacts.append({"type": "belt stopped recording (flat line)", "start": d0, "end": d1})
    return rsp, peaks, artifacts, traps


def _build_eda(rng, plan, n, t):
    """Skin conductance: neurokit2 tonic level and noise, placed responses, and artifacts to mark."""
    import neurokit2 as nk
    base = np.asarray(nk.eda_simulate(duration=DURATION_SEC, sampling_rate=FS, scr_number=0, drift=-0.003,
                                      noise=0.01, random_state=int(rng.integers(2**31))))[:n]
    eda = 4.5 + (base - base.mean()) * 0.5 + 0.3 * np.sin(2 * np.pi * t / 150)
    traps = []
    for onset in plan["eda_scrs"]:
        amp = rng.uniform(0.3, 0.7)
        tt = np.clip(t - onset, 0, None)
        eda += amp * 1.8 * (np.exp(-tt / 4.0) - np.exp(-tt / 0.75)) * (t >= onset)
        traps.append({"type": "a skin conductance response: real, leave it", "start": int(onset * FS),
                      "end": int((onset + 6) * FS)})
    artifacts = []
    l0, l1 = _span(*plan["eda_lift"])
    eda[l0:l1] = 0.4 + rng.normal(0, 0.005, l1 - l0)
    artifacts.append({"type": "electrode lift (sudden drop)", "start": l0, "end": l1})
    m0, m1 = _span(*plan["eda_spikes"])
    eda[m0:m1] += rng.choice([0, 0, 0, 1.5, -1.2], m1 - m0)
    artifacts.append({"type": "motion spikes", "start": m0, "end": m1})
    f0, f1 = _span(*plan["eda_flat"])
    eda[f0:f1] = eda[f0]
    artifacts.append({"type": "stuck sensor (flat line)", "start": f0, "end": f1})
    return eda, artifacts, traps


def _build_bp(rng, plan, n, pulse_samples, dropout):
    """Beat-by-beat SBP/DBP held between readings, with blank and bad stretches to mark."""
    sbp, dbp = np.full(n, np.nan), np.full(n, np.nan)
    edges = list(pulse_samples) + [n]
    for i, p in enumerate(pulse_samples):
        sec = p / FS
        sbp[p:edges[i + 1]] = round(118 + 4 * np.sin(2 * np.pi * sec / 10) + rng.normal(0, 1.0))
        dbp[p:edges[i + 1]] = round(72 + 2 * np.sin(2 * np.pi * sec / 10) + rng.normal(0, 0.7))
    first = pulse_samples[0]
    lead = (0, first)  # no reading before the first pulse
    out = {}
    for ch, sig, spike in (("sbp", sbp, 185.0), ("dbp", dbp, 25.0)):
        r0, r1 = _span(*plan["bp_recal"])
        sig[r0:r1] = sig[r0]
        k0, k1 = _span(*plan["bp_spike"])
        sig[k0:k1] = spike
        b0, b1 = _span(*plan["bp_blank"])
        sig[b0:b1] = np.nan
        v0, v1 = _span(*plan["bp_sliver"])
        sig[v0:v1] = np.nan
        artifacts = [
            {"type": "no reading at the start (blank): keep it marked", "start": lead[0], "end": lead[1]},
            {"type": "device recalibration (value held flat)", "start": r0, "end": r1},
            {"type": "implausible spike", "start": k0, "end": k1},
            {"type": "no CareTaker reading (blank): keep it marked", "start": b0, "end": b1},
            {"type": "short no-reading gap (blank): keep it marked", "start": v0, "end": v1},
            {"type": "BP inside the finger-pulse dropout: not real, keep it marked", "start": dropout[0],
             "end": dropout[1]},
        ]
        out[ch] = artifacts
    return sbp, dbp, out


def build_run(seed, run):
    """(DataFrame, key for this run, MachineQC block) for one practice run."""
    plan = RUN_PLANS[run]
    rng = np.random.default_rng(seed)
    n = DURATION_SEC * FS
    t = np.arange(n) / FS
    channels = {}

    ecg, true_r, pvc_r, ecg_art = _build_ecg(rng, plan, n, t)
    import neurokit2 as nk
    _, info = nk.ecg_peaks(ecg, sampling_rate=FS, method="neurokit")
    detected = [int(x) for x in info["ECG_R_Peaks"]]
    ecg_seed = _seed_with_errors(ecg, true_r, detected, plan["ecg_missed"], [(x, 0.28) for x in plan["ecg_on_t"]],
                                 [(x, 0.12) for x in plan["ecg_misplaced"]], [pvc_r], rng)
    channels["ecg"] = {"mode": "point", "true_peaks": [int(x) for x in true_r],
                       "traps": [{"type": "the premature (early) beat: real, keep its mark", "sample": int(pvc_r)}]}
    channels["bad_ecg"] = {"mode": "segment", "artifacts": ecg_art, "traps": []}

    ppg, tops, accept, pvc_top, ppg_seed, dropout, _weak, ppg_raw = _build_ppg(rng, plan, n, t, true_r, pvc_r)
    # Key version 8 (HLU, 2026-11-08: one bad_ppg guidance for sdi and urglab): the small pulse after the
    # premature beat is a pulse to mark, on its tallest bump; it's no longer a bad_ppg stretch.
    channels["ppg"] = {"mode": "point", "true_peaks": [int(x) for x in tops],
                       "accept": [[int(c) for c in a] for a in accept],
                       "traps": [{"type": "the small pulse after the premature beat: a real pulse, keep its mark",
                                  "sample": int(pvc_top)}]}
    channels["bad_ppg"] = {"mode": "segment", "traps": [], "artifacts": [
        {"type": "finger-pulse dropout (a low, smooth arc): mark it bad_ppg", "start": dropout[0],
         "end": dropout[1], "leeway_sec": DROPOUT_LEEWAY_SEC}]}

    rsp, rsp_peaks, rsp_art, rsp_traps = _build_rsp(rng, plan, n, t)
    channels["rsp"] = {"mode": "segment", "artifacts": rsp_art, "traps": rsp_traps}
    eda, eda_art, eda_traps = _build_eda(rng, plan, n, t)
    channels["eda"] = {"mode": "segment", "artifacts": eda_art, "traps": eda_traps}
    pulse_samples = [int(round(c)) for c in tops]
    sbp, dbp, bp_art = _build_bp(rng, plan, n, pulse_samples, dropout)
    channels["sbp"] = {"mode": "segment", "artifacts": bp_art["sbp"], "traps": []}
    channels["dbp"] = {"mode": "segment", "artifacts": bp_art["dbp"], "traps": []}

    event = np.zeros(n, dtype=int)
    for start_s, end_s, code in ((10, 40, 20), (40, 80, 30), (80, 120, 40), (120, 160, 50), (160, 172, 65)):
        event[start_s * FS:end_s * FS] = code

    df = pd.DataFrame({
        "ecg": ecg, "rsp": rsp, "ppg": ppg, "eda": eda, "sbp": sbp, "dbp": dbp,
        "ecg_peaks": _peaks_column(ecg_seed, n), "rsp_peaks": _peaks_column(rsp_peaks, n),
        "ppg_peaks": _peaks_column(ppg_seed, n), "eda_peaks": np.zeros(n, dtype=bool), "event": event,
        # The belt as it is made above: nothing filters it, so rsp_raw and rsp are the same numbers, and the
        # planted cases and their answers are the same on either row (plan of 2026-12-26, D7).
        "rsp_raw": rsp, "ppg_raw": ppg_raw,
    })[COLUMNS]
    machine_qc = _plant_machine_qc(channels, plan, n, dropout)
    # The machine check is planted from every channel's cases, dbp's included, so the files keep dbp's column and
    # MachineQC entry as real files do. The key then drops the channels nobody is scored on.
    for ch in NOT_SCORED:
        del channels[ch]
    return df, {"n_samples": n, "channels": channels}, machine_qc


def _plant_machine_qc(channels, plan, n, dropout):
    """
    A MachineQC block shaped like physioProcess's, deliberately partly wrong:
    per channel it flags some artifacts, MISSES one, and FALSELY flags one
    clean stretch. Records what was planted in each channel's key entry.
    """
    def span(item):
        return [int(item["start"]), int(item["end"])]

    scr = channels["eda"]["traps"][1]
    shallow = next(t for t in channels["rsp"]["traps"] if t["type"].startswith("shallow"))
    false_flags = {
        "rsp": ("shallow breathing (flagged by mistake)", span(shallow)),
        "eda": ("a real skin conductance response (flagged by mistake)", span(scr)),
        "sbp": ("clean blood pressure (flagged by mistake)", list(_span(*plan["bp_false"]["sbp"]))),
        "dbp": ("clean blood pressure (flagged by mistake)", list(_span(*plan["bp_false"]["dbp"]))),
    }
    # (indices of the artifacts the machine flags; index of the one it misses)
    flagged = {"rsp": ((0, 1, 2), 3), "eda": ((0, 1), 2), "sbp": ((0, 1, 3, 4, 5), 2), "dbp": ((0, 1, 3, 4, 5), 2)}
    qc = {}
    for ch, (flag_idx, miss_idx) in flagged.items():
        artifacts = channels[ch]["artifacts"]
        false_type, false_span = false_flags[ch]
        segments = sorted([span(artifacts[i]) for i in flag_idx] + [false_span])
        entry = {"ProportionBad": round(sum(e - s for s, e in segments) / n, 4), "BadSegments": segments,
                 "Rule": "Practice file: a planted machine check that is deliberately partly wrong"}
        if ch in ("sbp", "dbp"):
            arts = artifacts
            entry["SegmentsByReason"] = {
                "no_coverage": [span(arts[0]), span(arts[3]), span(arts[4])],
                "out_of_range": [false_span],
                "ordering": [],
                "ppg_dropout": [span(arts[5])],
            }
            entry["BadSegments"] = sorted([span(arts[i]) for i in flag_idx] + [false_span])
        qc[ch] = entry
        channels[ch]["machine_qc"] = {"flagged": [artifacts[i]["type"] for i in flag_idx],
                                      "missed": artifacts[miss_idx]["type"],
                                      "false_flag": {"type": false_type, "start": false_span[0],
                                                     "end": false_span[1]}}
    ppg_span = [max(0, dropout[0] - PPG_MASK_DILATION), min(n, dropout[1] + PPG_MASK_DILATION)]
    qc["ppg"] = {"ProportionBad": round((ppg_span[1] - ppg_span[0]) / n, 4), "BadSegments": [ppg_span],
                 "SegmentsByReason": {"zero_run": [ppg_span], "bridged": [], "window_rule": [], "counter_loss": []},
                 "Rule": "Practice file: a planted device dropout (zero run, widened 0.6 s each side)"}
    return {"CoordinateSpace": "tsv row index at SamplingFrequency; segments are [start, end)", "Channels": qc}


# --------------------------------------------------------------------------
# Making the practice folder, and the answer key
# --------------------------------------------------------------------------

def key_path_for(practice_root):
    return os.path.join(practice_root, KEY_FILENAME)


def encode_key(key):
    return KEY_HEADER + base64.b64encode(zlib.compress(json.dumps(key).encode("utf-8"), 9)).decode("ascii") + "\n"


def load_key(path):
    """The answer key from practice_key.pebbl (encoded) or a plain .json copy."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text.startswith(KEY_HEADER):
        return json.loads(zlib.decompress(base64.b64decode(text[len(KEY_HEADER):].strip())).decode("utf-8"))
    return json.loads(text)


def make(out_dir, seed=None, plain_key_copy=None):
    """Writes sub-990 runs 1 and 2 into out_dir and the encoded key to out_dir/practice_key.pebbl."""
    if seed is None:
        seed = secrets.randbits(31)
    out_dir = os.path.abspath(out_dir)
    key = {"version": KEY_VERSION, "seed": int(seed), "subject": PRACTICE_SUBJECT, "sampling_rate": FS,
           "criteria": PASS_CRITERIA, "runs": {}}
    written = []
    for run in RUNS:
        df, run_key, machine_qc = build_run(int(seed) + int(run), run)
        stem = f"sub-{PRACTICE_SUBJECT}_ses-run{run}_task-sdi"
        beh = os.path.join(out_dir, f"sub-{PRACTICE_SUBJECT}", f"ses-run{run}", "beh")
        os.makedirs(beh, exist_ok=True)
        tsv = os.path.join(beh, f"{stem}_physio.tsv.gz")
        df.to_csv(tsv, sep="\t", index=False, header=False, compression="gzip", na_rep="n/a")
        sidecar = {"SamplingFrequency": FS, "StartTime": 0.0, "Columns": COLUMNS,
                   "Description": "Simulated RA certification practice file -- not participant data.",
                   "MachineQC": machine_qc,
                   "Provenance": {"Practice": True, "PipelineCommit": "practice", "NumberOfSamples": len(df),
                                  "CTTiming": {"Pulse": "practice (simulated)"}}}
        for col, (units, description) in COLUMN_INFO.items():
            sidecar[col] = {"Units": units, "Description": description}
        with open(os.path.join(beh, f"{stem}_physio.json"), "w") as f:
            json.dump(sidecar, f, indent=2)
        key["runs"][run] = run_key
        written.append(tsv)
    with open(key_path_for(out_dir), "w", encoding="utf-8") as f:
        f.write(encode_key(key))
    if plain_key_copy:
        os.makedirs(os.path.dirname(os.path.abspath(plain_key_copy)), exist_ok=True)
        with open(plain_key_copy, "w") as f:
            json.dump(key, f, indent=1)
    for tsv in written:
        print(f"Practice recording: {tsv}")
    print(f"Answer key: {key_path_for(out_dir)} (encoded; PEBBL scores practice reviews with it)")
    return written, key_path_for(out_dir)


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def _times(samples, limit=8):
    shown = ", ".join(f"{s / FS:.1f}" for s in samples[:limit])
    return shown + (" s" if len(samples) <= limit else f" s, and {len(samples) - limit} more")


def _in_edge(sample, n_samples):
    """True in the unscored first/last seconds of a run (EDGE_SEC); never without n_samples."""
    return bool(n_samples) and (sample < EDGE_SEC[0] * FS or sample >= n_samples - EDGE_SEC[1] * FS)


def match_point_channel(truth, final_indices, tol, bad_stretches=(), n_samples=None):
    """
    Pairs marks with true beats. Returns (matches {beat index: mark}, missed
    beat tops, extra marks, excused beat tops). A beat matches the nearest
    unused mark within tol of any of its acceptable positions (PPG: any crest).
    With n_samples, the first/last EDGE_SEC seconds aren't scored: a beat
    there isn't required and a mark there isn't extra.
    """
    final = sorted(int(x) for x in final_indices)
    accept = truth.get("accept") or [[p] for p in truth["true_peaks"]]
    tops = truth["true_peaks"]
    used, matches, missed, excused = set(), {}, [], []
    for i, positions in enumerate(accept):
        candidates = [(min(abs(m - p) for p in positions), m) for m in final
                      if m not in used and min(abs(m - p) for p in positions) <= tol]
        if candidates:
            mark = min(candidates)[1]
            used.add(mark)
            matches[i] = mark
        elif _in_edge(tops[i], n_samples):
            continue
        elif any(a <= tops[i] < b for a, b in bad_stretches):
            excused.append(tops[i])
        else:
            missed.append(tops[i])
    extra = [m for m in final if m not in used and not any(a <= m < b for a, b in bad_stretches)
             and not _in_edge(m, n_samples)]
    return matches, missed, extra, excused


def score_point_channel(ch, truth, final_indices, criteria, bad_stretches=(), n_samples=None):
    tol = round(criteria["tolerance_ms"][ch] * FS / 1000)
    what = "heartbeat" if ch == "ecg" else "pulse"
    matches, missed, extra, excused = match_point_channel(truth, final_indices, tol, bad_stretches, n_samples)
    total = len(matches) + len(missed) + len(excused)
    lines = [f"  {len(matches)} of {total} {what}s marked"
             + (f"; {len(excused)} inside your bad stretches (fine)" if excused else "")]
    if missed:
        lines.append(f"  FIX  {len(missed)} {what}(s) with no mark within {criteria['tolerance_ms'][ch]} ms: "
                     f"{_times(missed)}")
    if extra:
        lines.append(f"  FIX  {len(extra)} extra mark(s) where there's no {what}: {_times(extra)}")
    marked_tops = {truth["true_peaks"][i] for i in matches}
    traps_ok = True
    for trap in truth.get("traps", []):
        kept = trap["sample"] in marked_tops
        traps_ok &= kept
        lines.append(f"  {'OK ' if kept else 'FIX'}  {trap['type']} at {trap['sample'] / FS:.1f} s"
                     f"{'' if kept else ': it has no mark'}")
    ok = not missed and not extra and traps_ok
    return ok, lines


def _spans_text(mask, limit=4):
    """'69.5-77.5 s, 160.8-166.0 s' for the stretches where mask is True (at most limit, then 'and N more')."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    runs = list(zip(edges[::2], edges[1::2]))
    parts = [f"{a / FS:.1f}-{b / FS:.1f} s" for a, b in runs[:limit]]
    if len(runs) > limit:
        parts.append(f"and {len(runs) - limit} more")
    return ", ".join(parts)


def score_segment_channel(ch, truth, bad_segments, criteria, n_samples):
    marked = np.zeros(n_samples, dtype=bool)
    for start, end in bad_segments:
        marked[max(0, int(start)):min(n_samples, int(end))] = True
    lines, ok = [], True
    allowed = np.zeros(n_samples, dtype=bool)
    for art in truth["artifacts"]:
        coverage = float(marked[art["start"]:art["end"]].mean()) if art["end"] > art["start"] else 1.0
        hit = coverage >= criteria["artifact_min_coverage"]
        required = art.get("required", True)  # urglab COR's single small pop: a miss, not a fail (HLU, 2026-11-08)
        ok &= hit or not required
        lines.append(f"  {'OK ' if hit else 'FIX' if required else 'MISS'}  {art['type']} at "
                     f"{art['start'] / FS:.1f}-{art['end'] / FS:.1f} s: {coverage:.0%} marked bad"
                     + ("" if hit or required else " (worth marking; it doesn't stop a pass)"))
        pad = int(art.get("leeway_sec", criteria["artifact_leeway_sec"]) * FS)  # the PPG dropout: 2 s
        allowed[max(0, art["start"] - pad):min(n_samples, art["end"] + pad)] = True
    for start, end in truth.get("neutral", []):  # neither required nor penalized (urglab: hidden or drifting)
        allowed[max(0, start):min(n_samples, end)] = True
    # A study may hold one channel's real events to a stricter limit (urglab COR: a frown more than 10% marked).
    trap_limit = criteria.get("trap_max_coverage_by_channel", {}).get(ch, criteria["trap_max_coverage"])
    for trap in truth.get("traps", []):
        coverage = float(marked[trap["start"]:trap["end"]].mean())
        clean = coverage <= trap_limit
        ok &= clean
        lines.append(f"  {'OK ' if clean else 'FIX'}  {trap['type']} at {trap['start'] / FS:.1f} s: "
                     f"{coverage:.0%} marked bad")
    for keep in truth.get("must_keep", []):  # machine stretches that count whatever the RA marks (urglab COR)
        coverage = float(marked[keep["start"]:keep["end"]].mean()) if keep["end"] > keep["start"] else 1.0
        kept = coverage >= 1.0
        ok &= kept
        lines.append(f"  {'OK ' if kept else 'FIX'}  the computer's mark on {keep['type']} at "
                     f"{keep['start'] / FS:.1f}-{keep['end'] / FS:.1f} s: "
                     + ("kept" if kept else f"only {coverage:.0%} left; leave the computer's marks as they are"))
        allowed[max(0, keep["start"]):min(n_samples, keep["end"])] = True
    false_flag = (truth.get("machine_qc") or {}).get("false_flag")
    if false_flag:
        coverage = float(marked[false_flag["start"]:false_flag["end"]].mean())
        removed = coverage <= criteria["trap_max_coverage"]
        ok &= removed
        lines.append(f"  {'OK ' if removed else 'FIX'}  the machine's mark on {false_flag['type']} at "
                     f"{false_flag['start'] / FS:.1f}-{false_flag['end'] / FS:.1f} s: {coverage:.0%} still marked")
    # A total, not a time in the run: HLU (2026-10-05) read "13.7 s marked bad" as a place, so the
    # stretches are listed too.
    outside = float((marked & ~allowed).sum()) / FS
    within = outside <= criteria["max_seconds_marked_outside"]
    ok &= within
    lines.append(f"  {'OK ' if within else 'FIX'}  {outside:.1f} s in all marked bad where the signal is fine "
                 f"(limit {criteria['max_seconds_marked_outside']:.1f} s)"
                 + (f", at {_spans_text(marked & ~allowed)}" if outside > 0 else ""))
    return ok, lines


CHANNEL_NAMES = {"ecg": "ECG", "bad_ecg": "ECG bad stretches", "ppg": "PPG", "bad_ppg": "PPG bad stretches",
                 "rsp": "RSP", "eda": "EDA", "sbp": "SBP", "dbp": "DBP", "emg_cor": "COR"}


def run_from_filename(path):
    match = re.search(r"ses-run(\d+)", os.path.basename(path))
    return match.group(1) if match else None


def subject_from_filename(path):
    match = re.match(r"sub-([A-Za-z0-9]+)_", os.path.basename(path))
    return match.group(1) if match else None


def key_study(key):
    """The study a key belongs to: an sdi key has no 'study' field."""
    return key.get("study", "sdi")


def key_subjects(key):
    """{practice participant: {"runs": {...}, and for urglab "ecg_inverted"}} for any key."""
    if "subjects" in key:
        return key["subjects"]
    return {str(key.get("subject", PRACTICE_SUBJECT)): {"runs": key.get("runs", {})}}


def run_key_for(key, subject, run):
    """One practice run's answers, or None."""
    return ((key_subjects(key).get(str(subject)) or {}).get("runs") or {}).get(run)


def _flip_line(entry, reviewed):
    """(ok, line) for 'Flip the ECG' on a participant whose key says how the ECG was recorded; else None."""
    if "ecg_inverted" not in entry:
        return None
    flipped = bool((reviewed.get("ecg") or {}).get("inverted"))
    if flipped == entry["ecg_inverted"]:
        return True, f"  OK   Flip the ECG: {'ticked' if flipped else 'not ticked'}"
    if entry["ecg_inverted"]:
        return False, ("  FIX  Flip the ECG: this ECG is upside down (its main spikes point down). Tick 'Flip the "
                       "ECG' and start the ECG over")
    return False, ("  FIX  Flip the ECG: this ECG is upright, with rS beats (a small upward r, then a deep "
                   "downward S). Untick 'Flip the ECG', start the ECG over, and mark the small r")


def score_run(key, submission, run, channels=None, subject=None):
    """(overall, {channel: passed}, report lines) for one run's saved review."""
    study = key_study(key)
    subjects = key_subjects(key)
    if subject is None:
        subject = next(iter(subjects)) if len(subjects) == 1 else PRACTICE_SUBJECT
    subject = str(subject)
    expected = KEY_VERSIONS.get(study)
    run_key = run_key_for(key, subject, run)
    if key.get("version") != expected or run_key is None:
        return False, {}, [f"This answer key (version {key.get('version')}) doesn't match this version of PEBBL "
                           f"(version {expected}) or has no run {run} for participant {subject}. Ask the lab staff "
                           f"to make the practice folder again."]
    reviewed = submission.get("channels", {})
    wanted = channels or [ch for ch in run_key["channels"] if ch in reviewed]
    criteria = key.get("criteria", PASS_CRITERIA)
    flip = _flip_line(subjects[subject], reviewed) if "ecg" in wanted and "ecg" in reviewed else None
    results, lines = {}, [f"Practice score: participant {subject}, run {run}, initials "
                          f"{submission.get('initials', '?')}"]
    for ch in wanted:
        truth = run_key["channels"].get(ch)
        name = CHANNEL_NAMES.get(ch, ch)
        if truth is None:
            # Asked for, but this practice has no answers for it (sdi's diastolic pressure, from key version 9).
            lines += ["", f"{name}: NOT SCORED (this practice has no answers for it)"]
            continue
        if ch not in reviewed:
            results[ch] = False
            lines += ["", f"{name}: NOT REVIEWED (nothing saved for it)"]
            continue
        if reviewed[ch].get("mode") and reviewed[ch]["mode"] != truth["mode"]:
            results[ch] = False
            lines += ["", f"{name}: CAN'T SCORE (this review is in an older format; ask the lab staff)"]
            continue
        if truth["mode"] == "point":
            bad = (reviewed.get(f"bad_{ch}") or {}).get("bad_segments", [])
            ok, ch_lines = score_point_channel(ch, truth, reviewed[ch].get("indices", []), criteria, bad,
                                               run_key.get("n_samples"))
        else:
            ok, ch_lines = score_segment_channel(ch, truth, reviewed[ch].get("bad_segments", []), criteria,
                                                 run_key["n_samples"])
        if ch == "ecg" and flip is not None:  # a wrong flip fails ECG whatever the marks
            ok = ok and flip[0]
            ch_lines = [flip[1]] + ch_lines
        results[ch] = ok
        lines += ["", f"{name}: {'PASS' if ok else 'NOT YET'}"] + ch_lines
    overall = bool(results) and all(results.values())
    lines += ["", f"OVERALL: {'PASS' if overall else 'NOT YET'} ({sum(results.values())} of {len(results)} "
                  f"passed)"]
    return overall, results, lines


def score(key_path, annotations_path, channels=None, run=None, subject=None):
    """Command-line scoring: prints the report and returns (overall, results)."""
    key = load_key(key_path)
    with open(annotations_path) as f:
        submission = json.load(f)
    run = run or run_from_filename(annotations_path) or "1"
    subject = subject or subject_from_filename(annotations_path)
    overall, results, lines = score_run(key, submission, run, channels, subject)
    print("\n".join(lines))
    return overall, results


def channels_to_score(reviewed_keys):
    """The key channels a session's reviewed channels are scored on (a peak channel brings its bad stretches)."""
    out = []
    for ch in reviewed_keys:
        out.append(ch)
        if ch in ("ecg", "ppg"):
            out.append(f"bad_{ch}")
    return out


def key_outputs(run_key, submission_channels, channels, criteria=PASS_CRITERIA):
    """
    The answer key as channel outputs, for showing next to the RA's marks.
    A beat the RA marked shows at the RA's mark (so it reads as agreed, even on
    the other PPG hump); a missed beat shows at its top.
    """
    out = {}
    for ch in channels:
        truth = run_key["channels"].get(ch)
        if truth is None:
            continue
        if truth["mode"] == "point":
            tol = round(criteria["tolerance_ms"][ch] * FS / 1000)
            reviewed = submission_channels.get(ch, {})
            bad = (submission_channels.get(f"bad_{ch}") or {}).get("bad_segments", [])
            matches, missed, _extra, _excused = match_point_channel(truth, reviewed.get("indices", []), tol, bad)
            out[ch] = {"mode": "point", "indices": sorted(list(matches.values()) + missed), "status": "complete"}
        else:
            out[ch] = {"mode": "segment", "status": "complete",
                       "bad_segments": [[a["start"], a["end"]] for a in truth["artifacts"]]}
    return out


def show_comparison(df, sfreq, run_key, submission_channels, channels, initials, sidecar=None):
    """
    Opens the viewer with the RA's marks next to the answer key (view only:
    nothing is saved). Labels: <label>_agree, <label>_only_<initials> (a mark
    the key doesn't have) and <label>_only_key (something the RA missed).
    """
    import numpy as np  # noqa: F811 (local import keeps the GUI deps out of make/score)
    from annotation_io import compute_scalings
    from channel_config import CHANNELS, with_companions
    from reconcile import build_reconciliation_raw

    configs = with_companions({ch: CHANNELS[ch] for ch in channels if ch in CHANNELS})
    ra = {ch: submission_channels[ch] for ch in configs if ch in submission_channels}
    key = key_outputs(run_key, submission_channels, list(configs))
    raw, summary = build_reconciliation_raw(df, configs, sfreq, ra, key, initials, "key", ppg_guide=True,
                                            sidecar=sidecar)
    print("\n" + "=" * 70)
    print(f"Your marks ({initials}) next to the answer key -- VIEW ONLY, nothing is saved.")
    print(f"  ..._agree: you and the key agree.  ..._only_{initials}: your mark, not in the key (delete it next "
          f"time).  ..._only_key: something you missed.")
    for ch, counts in summary.items():
        print(f"  {ch}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    print("Close the window when you're done looking.")
    print("=" * 70 + "\n")
    from annotation_io import combine_with_reference_channels
    full = combine_with_reference_channels(configs, df, ppg_guide=True, sidecar=sidecar)
    raw.plot(block=True, scalings=compute_scalings(df, full), duration=20, show=True,
             order=np.arange(len(raw.ch_names)), title=f"Your marks vs the answer key ({initials}) -- view only")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Make or score the RA certification practice participant.")
    sub = parser.add_subparsers(dest="command", required=True)
    make_p = sub.add_parser("make", help="Write sub-990 (runs 1 and 2) and the answer key into a practice folder.")
    make_p.add_argument("--out-dir", required=True,
                        help="The practice folder (on Box: a 'practice' folder next to 'derivatives').")
    make_p.add_argument("--seed", type=int, default=None, help="Random seed (default: a fresh random one).")
    make_p.add_argument("--key-copy", default=None, help="Also write a plain-JSON copy of the key here "
                                                         "(keep it outside the practice folder).")
    make_p.add_argument("--study-profile", default=None,
                        help="The study's pebbl_study.toml: urglab's makes urglab's practice participants (sub-990 "
                             "and sub-991, practice_urglab.py). Without it, sdi's sub-990.")
    score_p = sub.add_parser("score", help="Score an RA's saved annotations against the answer key.")
    score_p.add_argument("--key", required=True, help="practice_key.pebbl (or a plain-JSON copy).")
    score_p.add_argument("--annotations", required=True, help="The RA's *_annotations_<initials>.json.")
    score_p.add_argument("--run", default=None, help="1 or 2 (default: from the file name).")
    score_p.add_argument("--subject", default=None, help="The practice participant, e.g. 991 (default: from the "
                                                         "file name).")
    score_p.add_argument("--channels", default=None, help="Comma-separated channels to score (default: every "
                                                          "channel in the RA's file).")
    args = parser.parse_args(argv)
    if args.command == "make":
        task = "sdi"
        if args.study_profile:
            import study_profile
            task = study_profile.load(path=args.study_profile).task
        if task == "urglab":
            import practice_urglab
            practice_urglab.make(args.out_dir, args.seed, args.key_copy)
        elif task == "sdi":
            make(args.out_dir, args.seed, args.key_copy)
        else:
            raise SystemExit(f"PEBBL has no certification practice for the study with task '{task}'.")
        return 0
    channels = [c.strip() for c in args.channels.split(",")] if args.channels else None
    overall, _ = score(args.key, args.annotations, channels, args.run, args.subject)
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
