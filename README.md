# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
[Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
($20, winner takes all).

## What it does

Given one vibration amplitude series, it infers the baseline trend and,
when there is a change, estimates when the baseline first departed.

- Input: `<id>.in` in `MAKEFUN_INPUT_DIR` (default `/input`) — one UTF-8
  JSON line with `timestamps` (strictly increasing elapsed days) and
  `values` (finite positive amplitudes), 4–30000 entries.
- Output: `<id>.out` in `MAKEFUN_OUTPUT_DIR` (default `/output`) — one
  UTF-8 JSON line with `label` and `onset_time` (a finite number inside
  the input time range for a change, otherwise `null`).

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

## Usage

```sh
python3 main.py
```

Python 3 standard library only, no third-party dependencies. One case
takes about 50 ms; output is deterministic (two runs are byte-identical).

## Method

All analysis is in log space, using medians so that a few noisy readings
cannot move the result.

1. **Floor split.** Low inactive readings are separated by the largest
   gap in sorted log values, guarded so a genuine step, a spike sitting
   on its baseline, or recurring operating levels are never mistaken
   for floor (median-ratio, overall-median, time-interleaving and
   jump-size checks).
2. **Glitch removal.** Isolated single readings far from both neighbours
   are dropped from level estimation; their timestamps still count for
   the data rules.
3. **Insufficient data.** Fewer than 15 active readings, or an active
   span under 14 days, is `insufficient_data` (rules A/B). A clear
   upward departure confined to the last 2–5 elevated readings is also
   `insufficient_data` (rule C).
4. **Departure scan.** The forward level (next 3 days) must clearly
   exceed the recent baseline (prior 21 days), with the candidate
   reading itself elevated. A spike (multi-reading, multi-day elevation
   that recovers at least halfway to baseline) is checked first; other
   departures must be sustained — a rising 7-day slope or a late level
   matching the new level — which rejects restart transients and
   daily/weekly cycles. Dense series are thinned uniformly in time
   (≤ 500 points) before this scan so the windows still span days.
5. **Onset.** Refined to the local-baseline crossing just before the
   accepted candidate (first reading above baseline + 0.12 log, back to
   the last reading still within baseline + 0.03).
6. **Shape.** From the post-onset trajectory: a final level near the
   baseline after a peak is `spike_recovery`; a level that keeps rising
   is `sustained_rise`; a flat new level is `step_stable`.

## Results

Local scorer on the 8 public examples: **8/8 passed, score 100**.

| case | label | onset_time |
| ---- | ----- | ---------- |
| dev-1 | sustained_rise | 39.085 |
| dev-2 | no_change | null |
| dev-3 | insufficient_data | null |
| dev-4 | step_stable | 74.088 |
| dev-5 | no_change | null |
| dev-6 | step_stable | 49.2 |
| dev-7 | spike_recovery | 38.7081 |
| dev-8 | no_change | null |

Also verified on synthetic cases (dense 30,000-reading step / rise /
weekly cycle / spike, rule-B and rule-C tails, a step across a long
gap, a slow linear rise, and edge cases: 4 readings, flat series,
restart transient only, a lone glitch): all pass, worst case ~0.13 s
against the 1.2 s cap.

## License

MIT — see `LICENSE`.
