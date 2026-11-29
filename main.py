#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one case per file from MAKEFUN_INPUT_DIR (default /input):
each <id>.in is a UTF-8 JSON line with keys "timestamps" and "values"
(equal-length arrays, 4 to 30000 entries, times strictly increasing
elapsed days, values finite positive amplitudes). Writes the matching
<id>.out to MAKEFUN_OUTPUT_DIR (default /output): one UTF-8 JSON line
with keys "label" and "onset_time".

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data. For a change, onset_time is a finite number inside
the input time range; otherwise it is null.

Method (all in log space, standard library only, fully deterministic):
  1. Split off low inactive ("floor") readings by the largest gap in
     sorted log values, guarded so a genuine step, a spike baseline or
     recurring operating levels are never mistaken for floor.
  2. Remove isolated single-reading glitches with a median filter
     (their timestamps still count for the data rules).
  3. Apply the insufficient_data rules: fewer than 15 active readings,
     or an active span under 14 days.
  4. Scan for a departure: the forward level (next 3 days) clearly
     above the recent baseline (prior 21 days), with the candidate
     reading itself elevated. A spike (elevation then recovery) is
     checked first; other departures must be sustained (a rising
     7-day slope, or a late level matching the new level), which
     rejects restart transients and daily/weekly cycles.
  5. Onset is refined to the local-baseline crossing just before the
     candidate. Shape follows from the post-onset trajectory: a final
     level near the baseline after a peak is a spike; a level that
     keeps rising is sustained_rise; a flat new level is step_stable.
  6. A clear upward departure confined to the last 2-5 elevated
     readings is insufficient_data (rule C).
"""

import json
import math
import os
import statistics
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# A departure must clear the baseline by this much in log space.
DEPARTURE = 0.15
# A confirmed change needs this many readings / span on each side.
MIN_PRE_COUNT = 6
MIN_PRE_SPAN = 10.0
MIN_POST_COUNT = 7
MIN_POST_SPAN = 14.0


def median(xs):
    return statistics.median(xs)


def detect_floor(t, v):
    """Return (is_active, threshold). Low inactive readings are split off.

    The split is the largest gap in sorted log values. It is accepted
    only when the low group really looks like floor: its median is far
    below both the high group and the overall median, and either the
    two groups are interleaved in time (floor readings mixed with
    active ones, or an inactive block inside the series) or the jump
    between adjacent readings straddling the split is huge (an
    inactive block followed by the active regime). A genuine step, a
    spike sitting on its baseline, or recurring operating levels fail
    these guards and stay active.
    """
    n = len(v)
    lv = sorted(math.log(x) for x in v)
    best_gap = 0.0
    best_j = -1
    for j in range(n - 1):
        g = lv[j + 1] - lv[j]
        if g > best_gap:
            best_gap = g
            best_j = j
    if best_gap <= 0.4:
        return [True] * n, None
    thr = math.exp((lv[best_j] + lv[best_j + 1]) / 2.0)
    low = [x <= thr for x in v]
    # Refine downward while the low group itself splits cleanly: this
    # keeps a step's pre-change baseline out of the floor group when a
    # few stray floor readings sit below it.
    for _ in range(5):
        lowvals = sorted(x for x, islow in zip(v, low) if islow)
        if len(lowvals) < 2:
            break
        llv = [math.log(x) for x in lowvals]
        bg = 0.0
        bj = -1
        for k in range(len(llv) - 1):
            gg = llv[k + 1] - llv[k]
            if gg > bg:
                bg = gg
                bj = k
        if bg <= 0.7:
            break
        thr2 = math.exp((llv[bj] + llv[bj + 1]) / 2.0)
        others = [x for x in v if x > thr2]
        if not others:
            break
        if statistics.median(lowvals[:bj + 1]) < 0.35 * statistics.median(others):
            low = [x <= thr2 for x in v]
            thr = thr2
        else:
            break
    low_idx = [i for i, islow in enumerate(low) if islow]
    high_idx = [i for i, islow in enumerate(low) if not islow]
    if not low_idx or not high_idx:
        return [True] * n, None
    if len(high_idx) < 5:
        # The high side is a lone glitch or a brief transient, not an
        # active regime; the low side is the baseline, not floor.
        return [True] * n, None
    lmed = statistics.median([v[i] for i in low_idx])
    hmed = statistics.median([v[i] for i in high_idx])
    omed = statistics.median(v)
    if lmed >= 0.35 * hmed:
        return [True] * n, None
    lt = [t[i] for i in low_idx]
    ht = [t[i] for i in high_idx]
    interleave = (min(ht) < max(lt)) and (max(ht) > min(lt))
    max_jump = 0.0
    low_cv = 0.0
    if len(low_idx) > 1:
        low_cv = statistics.pstdev([v[i] for i in low_idx]) / statistics.mean(
            [v[i] for i in low_idx]
        )
    for i in range(n - 1):
        a, b = v[i], v[i + 1]
        if (a <= thr < b) or (b <= thr < a):
            ratio = max(a, b) / min(a, b)
            if ratio > max_jump:
                max_jump = ratio
    med_ratio = lmed / hmed if hmed > 0 else 1.0
    if lmed >= 0.35 * omed:
        # The low group holds the overall median: usually the baseline
        # itself (a spike) or a majority baseline. Accept only as a
        # majority floor: a huge jump to a far higher active level.
        if max_jump >= 8.0 and med_ratio < 0.12:
            return [not islow for islow in low], thr
        return [True] * n, None
    if interleave:
        return [not islow for islow in low], thr
    if max_jump >= 8.0 and med_ratio < 0.12:
        return [not islow for islow in low], thr
    if max_jump >= 8.0 and low_cv > 0.35 and med_ratio < 0.2:
        return [not islow for islow in low], thr
    return [True] * n, None


def remove_glitches(t, y):
    """Mark isolated single-reading glitches (values only).

    A reading is a glitch when it deviates from both neighbours by
    more than e^1.0 while the neighbours agree with each other.
    Returns (keep_flags, glitch_indices). Glitch timestamps are kept
    by the caller for the span/count rules.
    """
    n = len(y)
    keep = [True] * n
    bad = []
    for i in range(n):
        neigh = []
        if i - 1 >= 0:
            neigh.append(y[i - 1])
        if i + 1 < n:
            neigh.append(y[i + 1])
        if len(neigh) < 2:
            continue
        med = statistics.median(neigh)
        if abs(y[i] - med) > 1.0 and abs(neigh[0] - neigh[1]) < 0.5:
            keep[i] = False
            bad.append(i)
    return keep, bad


def lin_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def robust_fwd_slope(ct, cy, i, days=7.0):
    """Slope over the next `days`, from medians of the first/last 3.

    Using medians instead of a least-squares fit keeps one noisy
    reading from faking a rise.
    """
    w = [(ct[j], cy[j]) for j in range(i, len(ct)) if ct[j] <= ct[i] + days]
    if len(w) >= 6:
        first3 = w[:3]
        last3 = w[-3:]
        dt = median([x for x, _ in last3]) - median([x for x, _ in first3])
        if dt > 0:
            return (
                median([y for _, y in last3]) - median([y for _, y in first3])
            ) / dt
    if len(w) >= 2:
        return lin_slope([x for x, _ in w], [y for _, y in w])
    return 0.0


def thin_series(ct, cy, target=500):
    """Thin to ~`target` points, uniformly in time (no-op if small).

    Dense sampling adds no information for a multi-day trend, but
    count-based windows would span almost no time on it. The thinned
    series keeps real reading times, so onsets stay meaningful.
    """
    m = len(ct)
    if m <= target:
        return ct, cy
    span = ct[-1] - ct[0]
    if span <= 0:
        return ct[:target], cy[:target]
    step = span / target
    out_t = []
    out_y = []
    nxt = ct[0]
    for k in range(m):
        if ct[k] >= nxt:
            out_t.append(ct[k])
            out_y.append(cy[k])
            nxt = ct[k] + step
    if out_t[-1] != ct[-1]:
        out_t.append(ct[-1])
        out_y.append(cy[-1])
    return out_t, out_y


def rule_c_check(at, ct, cy):
    """Rule C: a clear upward departure only at the very end.

    Fires when the last 2-5 elevated active readings (glitches
    excluded) sit within 7 days of the midpoint between the last
    pre-departure active reading and the first elevated tail reading.
    A restart transient (decaying tail), a return to an earlier high
    regime, or a lone glitch does not trigger it.
    """
    m = len(cy)
    if m < 7:
        return False
    base = median(cy[:-8]) if m > 10 else median(cy[:max(1, m - 3)])
    for r in range(5, 1, -1):
        tail = cy[-r:]
        if not all(x > base + DEPARTURE for x in tail):
            continue
        prev = cy[-r - 1] if m > r else None
        if prev is not None and prev > base + DEPARTURE:
            continue
        if tail[-1] < tail[0] - DEPARTURE:
            return False
        tail_med = median(tail)
        earlier = cy[:-r]
        returned = False
        for s in range(0, max(0, len(earlier) - 4)):
            if median(earlier[s:s + 5]) > base + 0.5 * (tail_med - base):
                returned = True
                break
        if returned:
            return False
        t_first_tail = ct[-r]
        pre_times = [x for x in at if x < t_first_tail]
        if not pre_times:
            return False
        mid = (pre_times[-1] + t_first_tail) / 2.0
        if at[-1] - mid < 7.0:
            return True
    return False


def refine_onset(ct, cy, i):
    """Refine an onset to the local-baseline crossing near candidate i.

    Takes the median of the 5 readings before i as the local baseline,
    finds the first reading after i - 3 above baseline + 0.12, and
    returns the midpoint between it and the last reading before it
    that is still within baseline + 0.03. Falls back to the candidate
    midpoint when the crossing is not found nearby.
    """
    cand_mid = (ct[i - 1] + ct[i]) / 2.0 if i > 0 else ct[i]
    pre = cy[max(0, i - 5):i]
    if len(pre) < 3:
        return cand_mid
    bloc = median(pre)
    hi = bloc + 0.12
    lo = bloc + 0.03
    j = None
    for k in range(max(0, i - 3), len(ct)):
        if cy[k] > hi:
            j = k
            break
    if j is None:
        return cand_mid
    jp = None
    for k in range(j - 1, max(0, j - 11), -1):
        if cy[k] <= lo:
            jp = k
            break
    if jp is None:
        return cand_mid
    onset = (ct[jp] + ct[j]) / 2.0
    if onset < ct[i] - 7.0 or onset > ct[i] + 7.0:
        return cand_mid
    return onset


def window_med(ct, cy, i, back_days, fwd_days):
    """Baseline / forward levels around index i, in log space.

    Baseline: median of readings in the prior `back_days` (at least
    the last 5 readings). Forward: median of readings in the next
    `fwd_days` (at least the next 3 readings).
    """
    ti = ct[i]
    bvals = [cy[j] for j in range(max(0, i - 400), i) if ti - ct[j] <= back_days]
    if len(bvals) < 5:
        bvals = cy[max(0, i - 5):i]
    fvals = [cy[j] for j in range(i, min(len(ct), i + 400)) if ct[j] - ti <= fwd_days]
    if len(fvals) < 3:
        fvals = cy[i:i + 3]
    if not bvals or not fvals:
        return None, None
    return median(bvals), median(fvals)


def classify(timestamps, values):
    """Classify one case. Returns (label, onset_time or None)."""
    t = [float(x) for x in timestamps]
    v = [float(x) if float(x) > 0 else 1e-12 for x in values]
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    active, _thr = detect_floor(t, v)
    at = [t[i] for i in range(n) if active[i]]
    av = [v[i] for i in range(n) if active[i]]
    # Rule A: fewer than 15 active readings.
    if len(at) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    ay = [math.log(x) for x in av]
    keep, _bad = remove_glitches(at, ay)
    ct_full = [at[i] for i in range(len(at)) if keep[i]]
    cy_full = [ay[i] for i in range(len(at)) if keep[i]]
    ct, cy = thin_series(ct_full, cy_full, 500)
    m = len(ct)
    if m < 15:
        return "insufficient_data", None
    final_med = median(cy[-max(6, m // 7):])
    first_dep = None
    spike_armed = True
    for i in range(m):
        if i < MIN_PRE_COUNT or (m - i) < MIN_POST_COUNT:
            continue
        if ct[i - 1] - ct[0] < MIN_PRE_SPAN:
            continue
        if ct[-1] - ct[i] < MIN_POST_SPAN:
            continue
        base, fwd = window_med(ct, cy, i, 21.0, 3.0)
        if base is None or fwd is None:
            continue
        if fwd - base <= DEPARTURE:
            continue
        if cy[i] - base <= 0.10:
            continue
        if first_dep is None:
            first_dep = i
        # Spike first: a multi-reading, multi-day elevation that
        # recovers at least halfway toward the earlier baseline.
        if spike_armed:
            rs = None
            for k in range(i, min(m, i + 4)):
                if cy[k] > base + DEPARTURE:
                    rs = k
                    break
            if rs is not None:
                run = []
                k = rs
                while k < m and cy[k] > base + DEPARTURE:
                    run.append(k)
                    k += 1
                if k >= m:
                    # The elevation never ends: later candidates cannot
                    # be a spike start, so stop paying for the scan.
                    spike_armed = False
                if len(run) >= 3 and (ct[run[-1]] - ct[run[0]]) >= 1.5:
                    roll = [
                        median(cy[j:j + 3])
                        for j in range(run[0], min(run[-1], m - 2) + 1)
                    ]
                    peak = max(roll) if roll else max(cy[j] for j in run)
                    ipk = run[0] + roll.index(peak) if roll else run[0]
                    late = median(cy[-7:])
                    if (
                        peak - base > DEPARTURE
                        and (late - base) < 0.5 * (peak - base)
                        and (ct[-1] - ct[ipk]) >= 7.0
                    ):
                        onset = (ct[rs - 1] + ct[rs]) / 2.0 if rs > 0 else ct[rs]
                        return "spike_recovery", round(onset, 4)
        # A departure that does not last to the end is a transient or
        # a cycle, not a change.
        if final_med - base <= DEPARTURE:
            continue
        slope7 = robust_fwd_slope(ct, cy, i)
        t0, t1 = ct[i], ct[-1]
        span = t1 - t0
        late_vals = [cy[j] for j in range(i, m) if ct[j] >= t1 - 0.25 * span]
        late_med = median(late_vals) if late_vals else cy[-1]
        rise_ok = slope7 > 0.015
        step_ok = abs(late_med - fwd) <= DEPARTURE
        if not (rise_ok or step_ok):
            continue
        onset = refine_onset(ct, cy, i)
        mid_vals = [
            cy[j] for j in range(i, m) if t0 + 0.30 * span <= ct[j] <= t0 + 0.60 * span
        ]
        if not mid_vals:
            mid_vals = cy[i:i + 5]
        mid_med = median(mid_vals)
        lh = [j for j in range(i, m) if ct[j] >= t0 + span / 2.0]
        eslope = 0.0
        if len(lh) >= 4:
            eslope = lin_slope([ct[j] for j in lh], [cy[j] for j in lh])
        if (late_med - mid_med) > 0.12 or eslope * (span / 2.0) > 0.10:
            return "sustained_rise", round(onset, 4)
        return "step_stable", round(onset, 4)
    # No confirmed departure: a slow rise may still show up as a large
    # early-vs-late level difference.
    q = max(6, m // 4)
    early = median(cy[:q])
    late = median(cy[-q:])
    if late - early > 0.25:
        if first_dep is not None:
            onset = (ct[first_dep - 1] + ct[first_dep]) / 2.0
        else:
            onset = ct[m // 2]
        return "sustained_rise", round(onset, 4)
    # Rule C: a clear upward departure only at the very end.
    if rule_c_check(at, ct_full, cy_full):
        return "insufficient_data", None
    return "no_change", None


def process_case(text):
    """Parse one .in document and return the answer dict."""
    try:
        doc = json.loads(text)
        timestamps = doc["timestamps"]
        values = doc["values"]
        if len(timestamps) != len(values) or len(timestamps) == 0:
            raise ValueError("bad case")
        label, onset = classify(timestamps, values)
    except Exception:
        label, onset = "insufficient_data", None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = 0.0
        try:
            lo = float(timestamps[0])
            hi = float(timestamps[-1])
            onset = min(max(float(onset), lo), hi)
        except Exception:
            pass
        onset = round(float(onset), 4)
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                text = fh.read()
        except OSError:
            continue
        answer = process_case(text)
        line = json.dumps(answer, separators=(", ", ": "), sort_keys=False)
        with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
