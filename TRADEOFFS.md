# TRADEOFFS — does match-engine have an edge?

## Short answer

**No demonstrated edge after bookmaker margin.**

The model beats naive baselines on probability quality (log loss 0.98940 vs
1.07397 frequency baseline; Brier 0.58914 vs 0.65001; accuracy 52.71%) and is
reasonably calibrated overall (ECE 0.01438 over 16,111 out-of-sample matches).
That is not the same as making money. Fixed-stake betting at historical B365
odds lost under both policies and in every league:

- **All predictions (argmax every match):** 16,106 bets, 52.72% hit rate,
  average odds 1.9633, **ROI −4.16%** (profit −669.39 units); fair-odds ROI
  +0.94%; max drawdown 675.76 units, longest losing run 13.
- **Value bets (EV > θ = 0.05):** 10,142 bets, 31.27% hit rate, average odds
  3.8341, **ROI −10.19%** (profit −1,033.26 units); fair-odds ROI **−5.49%**;
  max drawdown 1,055.93 units, longest losing run 27.

The edge definition was fixed before the backtest ran: positive out-of-sample
EV per bet **after offered odds**, on a meaningful number of bets, consistent
across folds/leagues and robust near θ. The observed result fails every part
of that test. A negative result is the expected outcome for a first version and
is the main lesson of the project: accurate/calibrated probabilities, an LLM
signal, and a disciplined pipeline do not by themselves beat a market that
already prices public information and takes a margin.

Everything below can be reproduced with:

```bash
uv sync
uv run match-engine ingest      # 50 football-data.co.uk files, ~2m35s
uv run match-engine ratings     # Elo snapshots
uv run match-engine train       # 9-fold walk-forward train/calibrate/save
uv run match-engine evaluate    # saved Phase 3 metrics
uv run match-engine backtest    # full reports in reports/ (~12s)
uv run pytest                   # 382 offline tests
make check                      # ruff + mypy + pytest
```

The exact backtest tables behind this document are written to
`reports/backtest_summary.md`, the 12 `reports/backtest_*.csv` tables, and the
three `reports/backtest_*.png` charts. Numbers here come from the 2026-12-24
dataset snapshot (17,937 matches, 50 league-seasons). Re-ingesting from
football-data.co.uk reproduces the same source rows; model run ids/timestamps
vary, but config hash `70fe8d3023dbf358a98c82aa3a0d91016e092ebc1579626e3d80e9b526870a80`
and metrics are deterministic.

---

## 1. What data source did you use and what are its limitations?

**Source:** [football-data.co.uk](https://www.football-data.co.uk/data.php)
season CSVs, downloaded per league-season by `match-engine ingest` and cached
under `data/raw/`. The project uses **5 leagues × 10 completed seasons**
(2016/17–2025/26): English Premier League (E0), Spanish La Liga (SP1), Italian
Serie A (I1), German Bundesliga (D1), French Ligue 1 (F1) — **17,937 matches**
in total. Raw files are retained unchanged; parsed matches, bookmaker odds,
ingest audit rows, Elo snapshots, context cache, and predictions live in SQLite
(`data/match_engine.db`, schema v4).

**Columns used:** date, league/season, home/away teams, goals, shots and shots
on target for the features; decimal odds from one primary bookmaker **B365**
(home/draw/away) for backtesting. The market-average columns (`Avg*`) are kept
for reference but were **not** cherry-picked into the betting simulation; D-003
fixed B365 as the single primary price so returns are not inflated by taking
the best available book.

**Limitations:**

- **One bookmaker / one snapshot, no closing lines or timestamps.** B365
  historical prices are not closing lines and may not be the best or most
  liquid price at kickoff. Optimism is possible; returns could differ with a
  better price or be worse with a worse one. The model cannot claim to beat
  closing-line efficiency because we do not have closing lines.
- **5 matches lack complete primary B365 odds** (2 F1 2020/21, 2 I1 2020/21,
  1 I1 2021/22). They remain in probability evaluation and are counted and
  skipped in betting simulations; odds are never imputed.
- **Market-average odds are blank for 16 league-seasons** (2016/17–2018/19 for
  all five leagues, plus I1 2021/22); not used in the headline backtest.
- **No historical team-news archive.** The LLM research layer can only be used
  prospectively (current RSS feeds), not over the 2016–2026 backtest. Historical
  results/odds from this source do not include injuries, suspensions, lineups,
  or manager changes.
- **League/season scope and format drift.** Only five top European leagues and
  ten seasons; F1 2019/20 is COVID-shortened (279 matches), F1 moves from 380
  to 306 matches from 2023/24 (18 clubs), D1 is always 306. Team spelling is
  kept per source (e.g. `Man City`, `Ath Madrid`), with no cross-source alias
  resolution.
- **Outcome/odds only, no xG, lineups, weather, travel, referee, or schedule
  congestion beyond rest days.** Shots on target are the richest event data
  available here.
- **Data leakage was guarded explicitly** rather than assumed: features use
  only matches with date strictly before each fixture (same-day fixtures are
  isolated), Elo snapshots are chronological per league, walk-forward folds
  never put a season on both sides, and scalers/calibrators are fit only inside
  each training fold. Tests prove future matches cannot change earlier features.

---

## 2. What features did you include and why? What did you try that didn't work?

**Final selected model:** multinomial logistic regression with sigmoid
calibration, fit inside each fold. Final **8 features**:

| Feature | Why / definition |
|---|---|
| `elo_diff` | Home Elo − away Elo before kickoff (Phase 2 Elo from scratch: K=20, home bonus 60, 25% season regression, goal-margin multiplier). Strength prior; the core signal. |
| `home_advantage` | Constant 1.0 (schema-faithful home intercept proxy; after scaling the fitted intercept carries home advantage). |
| `home_rest_days`, `away_rest_days` | Days since each team's previous match, capped at 14 (default 14 for a first match); captures fatigue/congestion. |
| `home_sot_form_for5`, `home_sot_form_against5`, `away_sot_form_for5`, `away_sot_form_against5` | Rolling last-5 shots-on-target for/against; a richer short-term attack/defence proxy than goals alone. Missing shot values are skipped in means; goals still count. |

All features are point-in-time as of kickoff: form/shots use strictly earlier
dates; same-day matches update state only after every fixture on that date is
featurized; missing Elo snapshots raise an actionable error rather than
silently defaulting in training.

**Selection rules were fixed before the final feature run (D-004):** compare
model kind and calibration on walk-forward folds, then add feature groups in a
fixed order starting from Elo-only; keep a group only if pooled held-out log
loss improves by more than `1e-9` **and** more than half of the 9 folds improve.

| Candidate stage | Previous LL | Candidate LL | Δ LL | Folds improved | Decision |
|---|---:|---:|---:|---:|---|
| `recent_form` (home/away goals for/against last 5) | 0.99274 | 0.99244 | −0.00030 | 4/9 | **dropped** — pooled improved slightly but fewer than half of folds; looks like noise |
| `rest_days` | 0.99274 | 0.99260 | −0.00014 | 6/9 | **kept** — small but majority of folds improved |
| `shots_on_target_form` (4 features) | 0.99260 | 0.98940 | −0.00320 | 8/9 | **kept** — largest gain, 8/9 folds improved |

**What didn't work / was rejected:**

- **Recent goals form:** dropped by the pre-fixed majority-fold rule (4/9
  folds improved despite a tiny pooled gain).
- **One-vs-rest logistic regression:** raw pooled log loss `0.99320` vs
  multinomial `0.99319` — essentially a tie, and the predeclared tie-break
  selected multinomial. OVR also derives draw probability by subtraction and
  renormalization; multinomial models all three classes jointly.
- **Isotonic calibration:** overfit on limited fold data; pooled held-out log
  loss `1.02945` vs sigmoid `0.99238` and raw `0.99319` (baseline feature
  matrix); Brier `0.59245` vs sigmoid `0.59115`. Sigmoid was selected by lowest
  held-out Brier.
- **More complex features / heavy tuning:** not attempted because the pre-fixed
  protocol allowed only groups justified by walk-forward validation, and
  tuning Elo/config on the same evaluation seasons would be in-sample. No
  hyperparameter grid was searched; defaults were fixed (`lbfgs`, `max_iter=1000`,
  sklearn default L2, 3-fold internal calibration CV).

**Model quality (pooled 16,111 held-out matches, 9 folds):**

| Metric | Selected model | Frequency baseline | Elo-only baseline |
|---|---:|---:|---:|
| Log loss | **0.98940** | 1.07397 | 0.99274 |
| Brier score | **0.58914** | 0.65001 | 0.59135 |
| Accuracy | **52.71%** | 43.52% | 52.32% |

Every fold beats the frequency baseline on log loss and Brier. Accuracy is
modest because three-way football outcomes are genuinely uncertain; the point
of the model is probability quality, not raw accuracy.

---

## 3. What does your walk-forward backtest show, per league? Where does the model have edge and where doesn't it?

**Method (fixed in advance, D-004/D-008):** the backtest reconstructs the
Phase 3 fold models from saved metadata config/seed, fitting each fold only on
earlier seasons (never the refit-on-all-seasons artifact); it verifies its
fold/pooled metrics match the saved Phase 3 evaluation exactly. It uses fixed
1-unit stakes, offered B365 odds, and reports offered and margin-normalized
fair returns. Missing odds are skipped/counted. The LLM layer is excluded from
historical simulation (no historical news).

**Where is the edge?** **Nowhere after offered odds.** Every league and both
policies are negative on actual realized ROI; the value policy is negative even
after margin normalization (fair ROI), and only a small fair-odds positive
appears in four leagues under the all-predictions policy, which the margin
then consumes.

### Policy A — model vs results per league (all 16,111 matches)

| League | Matches | Log loss | Brier | Accuracy | Missing odds | Avg B365 margin |
|---|---:|---:|---:|---:|---:|---:|
| D1 (Bundesliga) | 2,754 | 0.99617 | 0.59403 | 51.53% | 0 | 5.42% |
| E0 (Premier League) | 3,420 | 0.97494 | 0.57904 | 54.04% | 0 | 4.87% |
| F1 (Ligue 1) | 3,097 | 1.00697 | 0.60146 | 51.44% | 2 | 5.40% |
| I1 (Serie A) | 3,420 | 0.98038 | 0.58286 | 53.74% | 3 | 5.44% |
| SP1 (La Liga) | 3,420 | 0.99150 | 0.59040 | 52.46% | 0 | 5.47% |
| **Pooled** | **16,111** | **0.98940** | **0.58914** | **52.71%** | **5** | **5.31%** |

E0 is the most predictable league on these features; F1 is the least. Missing
odds are tiny (0.03% of matches) and do not explain the result.

### Policy all — one 1-unit bet on the argmax outcome for every match with odds

| League | Bets | Hit rate | Avg odds | ROI (offered) | Fair-odds ROI | EV/bet (offered) | Max DD | Longest losing run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 | 2,754 | 51.53% | 1.9452 | **−7.47%** | −2.43% | +0.0006 | 218.03 | 11 |
| E0 | 3,420 | 54.04% | 1.9249 | **−3.91%** | +0.77% | +0.0078 | 148.72 | 8 |
| F1 | 3,095 | 51.47% | 1.9943 | **−4.02%** | +1.18% | +0.0214 | 142.84 | 11 |
| I1 | 3,417 | 53.76% | 1.9365 | **−4.04%** | +1.17% | +0.0243 | 145.77 | 13 |
| SP1 | 3,420 | 52.46% | 2.0152 | **−1.98%** | +3.37% | +0.0261 | 109.55 | 8 |
| **Pooled** | **16,106** | **52.72%** | **1.9633** | **−4.16%** | **+0.94%** | **+0.0166** | **675.76** | **13** |

The all-policy model-implied EV per bet is slightly positive (+0.0166), and
at fair odds four leagues show small positive returns (+0.77% to +3.37%), D1
stays negative. At the **actual offered odds**, the ~5.31% average margin turns
those into losses in every league. This is the clearest illustration that
beating the market after margin is a separate problem from probability
accuracy.

### Policy value — single best-EV side per match, placed only when EV > θ = 0.05

| League | Bets | Hit rate | Avg odds | ROI (offered) | Fair-odds ROI | EV/bet (model) | Fair EV/bet | Max DD | Longest losing run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 | 1,742 | 29.33% | 4.0437 | **−7.27%** | −2.29% | +0.2065 | +0.2714 | 157.67 | 15 |
| E0 | 2,214 | 31.21% | 4.1585 | **−4.06%** | +0.49% | +0.2174 | +0.2748 | 143.69 | 19 |
| F1 | 1,945 | 31.52% | 3.6716 | **−11.01%** | −6.24% | +0.2023 | +0.2667 | 232.63 | 17 |
| I1 | 2,023 | 32.23% | 3.4735 | **−18.82%** | −14.44% | +0.1942 | +0.2587 | 389.58 | 21 |
| SP1 | 2,218 | 31.74% | 3.8171 | **−10.00%** | −5.13% | +0.2134 | +0.2793 | 287.59 | 17 |
| **Pooled** | **10,142** | **31.27%** | **3.8341** | **−10.19%** | **−5.49%** | **+0.2071** | **+0.2704** | **1,055.93** | **27** |

Every league loses on offered odds under the value policy; only E0 is
marginally positive at fair odds (+0.49%) and it does not survive the real
margin. The model stated a large positive EV per selected bet (+0.2071), but
realized profit was −0.1019 per bet: the selected side tends to be the longer
odds side (average 3.83), where the model's probabilities are overconfident
rather than well calibrated. Negative value-bet ROI gets worse as θ rises
(θ = 0 → 13,801 bets, −9.22%; θ = 0.02 → 12,270, −9.56%; θ = 0.05 → 10,142,
−10.19%; θ = 0.10 → 7,349, −10.51%), so there is no threshold nearby that
rescues it. Higher hypothetical margins make it worse: 0% → −4.07% (14,085
bets), 2.5% → −8.03%, 5% → −10.67%, 7.5% → −11.29%, 10% → −13.08%, 15% →
−17.22% (4,916 bets). The value policy loses even at 0% margin, so it is not
just a margin problem.

### Breakdown by season and confidence tier

Value-bet ROI was negative in every evaluable season: 2017/18 −9.34%, 2018/19
−3.87%, 2019/20 −3.97%, 2020/21 −10.43%, 2021/22 −15.43%, 2022/23 −6.08%,
2023/24 −16.75%, 2024/25 −16.42%, 2025/26 −12.02%. There is no persistent fold
where it works and a few where it fails badly. By the fixed D-007 confidence
tier, higher tiers are better at predicting outcomes (accuracy HIGH 67.29%,
MEDIUM 49.93%, LOW 40.47%; log loss 0.84222 / 1.03668 / 1.08678), but value-bet
ROI is still negative in all tiers (−7.15% / −10.90% / −12.19%; fair ROI
−2.24% / −6.27% / −7.59%). Confidence describes decisiveness, not profitability.

Full tables: `reports/backtest_leagues.csv`, `reports/backtest_value_leagues.csv`,
`reports/backtest_all_leagues.csv`, `reports/backtest_value_seasons.csv`,
`reports/backtest_value_tiers.csv`, `reports/backtest_threshold_sensitivity.csv`,
`reports/backtest_margin_sensitivity.csv`, `reports/backtest_folds.csv`.
Charts: `reports/backtest_roi_by_league.png` (bet counts annotated),
`reports/backtest_cumulative_pnl.png`.

---

## 4. What does your calibration curve look like? Is the model overconfident?

Overall the model is **reasonably calibrated** on the walk-forward test set:
10-bin expected calibration error **0.01438** across 16,111 matches (24
populated one-vs-rest bins; see `reports/backtest_calibration.csv` and
`reports/backtest_reliability.png`). The largest draw bin, probabilities
0.2–0.3, contains 13,256 matches with mean predicted 0.2559 vs observed 0.2687.
Home probabilities 0.4–0.5 predict 0.4502 vs observed 0.4223; away 0.4–0.5
predict 0.4471 vs observed 0.4640.

**Yes, it is somewhat overconfident in the high-confidence bins, and that
matters for value betting.** Examples from the reliability table:

- Home 0.6–0.7: predicted 0.6475 vs observed 0.6092 (1,942 matches);
  home 0.8–0.9: 0.8392 vs 0.8045 (619 matches).
- Away 0.7–0.8: 0.7422 vs 0.6959 (342 matches); away 0.8–0.9: 0.8291 vs
  0.7590 (83 matches).
- At the low end the model is under-confident: home 0–0.1 predicts 0.0723 vs
  observed 0.1229 (350 matches); away 0–0.1 predicts 0.0634 vs observed 0.0892
  (1,861 matches).

The overall ECE is small partly because large central bins and draw frequently
cancel small tail overpredictions. Calibration also does not mean every
selected bet is equally well calibrated: the value policy selects long-odds
sides where predicted probability exceeds the market's implied probability,
and the realized −10.19% ROI vs stated +0.2071 EV/bet shows that selection
systematically concentrated on overconfident tail probabilities. The tier
Brier scores (HIGH 0.48405 vs LOW 0.65837) confirm the model separates easier
from harder matches, but not that it prices them better than the bookmaker.

---

## 5. How does the LLM layer affect predictions? Can you measure its contribution?

**What it does:** for an upcoming fixture, `match-engine context` (and
`match-engine predict`) fetches recent Google News RSS items per team, asks a
swappable LLM provider (Gemini by default; `MATCH_ENGINE_LLM_PROVIDER=none`
selects a keyless null scorer) for strict schema-validated JSON with
`home_score`/`away_score` in −3…+3 and one-sentence reasoning. Invalid output
retries once; any provider error/missing key/no news becomes neutral `(0,0)`
with `reasoning="llm_unavailable"` and a warning, and fallback/null signals are
never cached. Valid signals are cached by SHA-256 of fixture + ordered news, so
a repeat fixture with identical news skips the LLM call.

**Bounded influence:** with `s = home_score − away_score`,
`shift = clip(0.08·s, −0.30, +0.30)` in log-odds, applied as
`p'_home ∝ p_home·exp(+shift/2)`, `p'_away ∝ p_away·exp(−shift/2)`,
`p'_draw = p_draw`, then renormalized. A neutral signal leaves base
probabilities exactly unchanged. Even an extreme signal of ±3 vs ∓3 tilts the
home:away odds ratio by at most `e^0.30 ≈ 1.35`; it cannot override the
statistical model. The prediction sheet stores base and final probabilities,
context scores/source/model/created_at/content_hash/cache-hit, log-odds shift,
and a "what would change this" note so a human can inspect what happened.

**Can we measure its contribution?** **Not historically in this project.** A
proper historical ablation requires historical news as it was available before
each fixture; football-data.co.uk has no news archive, and reconstructing old
news from current RSS search would be hindsight and leakage. The Phase 6
backtest therefore explicitly excludes the LLM and evaluates base model
probabilities only.

What we did verify:

- Offline recorded fixtures cover valid, out-of-range, malformed, extra-key,
  no-news, contradictory-news, foreign-language, timeout, and retry cases; all
  fallback/null paths produce sealed neutral signals without caching.
- Live provider checks produced valid cached signals on repeated calls
  (first `cache=miss`, second `cache=hit` with no second LLM call); force-error
  and keyless runs produced neutral signals that were not cached.
- On the two live prediction fixtures (Arsenal vs Chelsea, Liverpool vs Everton
  on 2026-12-26/27), Gemini returned neutral `(0,0)` context because the news
  contained no fixture-altering injury/availability information, so final
  probabilities equaled base probabilities (Arsenal 0.726/0.186/0.088 HIGH;
  Liverpool 0.538/0.264/0.197 MEDIUM). The LLM changed nothing on those calls.
- Prospective measurement is set up: `match-engine predict` appends every
  prediction to the schema v4 `predictions` table with base and final
  probabilities plus full context provenance. As outcomes arrive, base-only vs
  context-adjusted scoring can be compared without retraining. Those two
  fixtures had not been played at the time of writing, so no contribution can
  be claimed yet.

If asked "does the LLM add value?", the honest answer today is: **unproven**;
the safe engineering properties (schema validation, fallback, cache, bounded
shift) are demonstrated, but the predictive contribution is not measurable
without historical news or enough future shadow predictions.

---

## 6. After bookmaker margin, what's your model's expected value per bet? Is it positive?

**No — realized expected value after offered odds is negative under both
policies, in every league, at every tested θ and every tested margin.**

Margin accounting per match with complete odds: overround
`M = Σ (1/o_i)`, bookmaker margin `m = M − 1`, fair implied probabilities
`p_fair,i = (1/o_i)/M`; fair decimal odds `o_i·M`. The headline ROI uses the
actual offered B365 odds (margin already included), so it is net of margin.
Fair ROI is a hypothetical comparison only (it assumes you could bet at
margin-free prices).

- **Average observed B365 margin:** 5.31% (range by league 4.87% E0 to 5.47%
  SP1).
- **All-predictions policy:** realized profit −669.39 units on 16,106 staked,
  **ROI −4.16%**; realized EV per bet −0.0416 units (profit / bets). Fair-odds
  ROI +0.94%; model-implied EV per bet +0.0166 (offered) / +0.0704 (fair).
- **Value policy θ=0.05:** realized profit −1,033.26 on 10,142 staked,
  **ROI −10.19%**; realized EV per bet −0.1019 units. Fair-odds ROI −5.49%
  (fair profit −556.42). The model's stated EV per selected bet was +0.2071
  offered (fair +0.2704), so the model's expected-value estimate was
  overconfident by roughly 0.31 units/bet relative to realized returns.
- **Margins across levels:** Policy value at fixed hypothetical margins is
  negative at 0% (−4.07%, still negative!), 2.5% (−8.03%), 5% (−10.67%), 7.5%
  (−11.29%), 10% (−13.08%), 15% (−17.22%); the number of qualifying bets falls
  from 14,085 to 4,916, so margin does not merely trim bad bets: ROI worsens.
- **Threshold grid:** θ=0/0.02/0.05/0.10 gives ROI −9.22%/−9.56%/−10.19%/
  −10.51%; requiring more edge reduces volume without finding profitable bets.
- **League survival:** Policy all offered ROI is negative in all five leagues
  (best SP1 −1.98%, worst D1 −7.47%); Policy value negative in all five (best
  E0 −4.06%, worst I1 −18.82%). At fair odds only E0 value is positive
  (+0.49%) and it is not enough to survive the offered margin. No league
  survives after margin.

Why is the model-implied EV positive while realized ROI is negative? Expected
value is computed from the model's own probabilities; if the model is
overconfident on the selected longshot side, EV looks large before outcomes
arrive. The realized returns are the ground truth. The bookmaker's margin is
an additional drag that hurts every bet; it is not the only reason value bets
fail (they lose even at fair odds), but it turns the small apparent fair edge
in the all-predictions policy into a loss in every league.

---

## 7. What would you build next if this were a production system?

In priority order, with decision gates rather than assumptions:

1. **Better odds data first:** timestamped closing-line odds from multiple
   bookmakers, ideally with best-execution and line-movement history. Until we
   know the price was actually available at kickoff, backtest ROI has an
   optimism/uncertainty problem. Evaluate whether predictions beat the
   **closing line** (a much harder market benchmark) before any betting claim.
2. **Historical news archive for a real LLM ablation:** archive timestamped
   pre-match news with the exact retrieval time for each fixture, then run
   Phase 5's cached bounded shift in walk-forward mode and compare base vs
   context log loss/Brier/ROI. Also continue collecting live shadow predictions
   (already persisted in `predictions` with base/final/context provenance) and
   score them once results land. Gate: keep the LLM layer only if it adds
   out-of-sample calibration/value without overfitting news availability.
3. **Fix tail overconfidence and probability modeling:** the current logistic
   model is calibrated on average but overconfident at high probabilities and
   loses on longshots where value bets concentrate. Try hierarchical/Bayesian
   team-strength models, draw-specific modeling, better regularization, and
   per-league calibration or partial pooling; evaluate with the same fixed
   walk-forward protocol and check calibration slices (league, tier, odds
   bucket), not just pooled ECE. Do not tune on the backtest seasons and call
   it edge; use a held-out/new prospective period.
4. **Compare against a market baseline:** treat bookmaker fair probabilities as
   a baseline alongside frequency/Elo-only. A model only has a plausible edge if
   it adds information beyond the market; blending market and model, or
   predicting residuals from the market, is a stronger framing than predicting
   outcomes from scratch.
5. **Production pipeline/engineering:** scheduled ingestion and Elo/train jobs,
   automated freshness checks and alerts for missing odds/news, immutable
   model/data version registry, drift monitoring (prediction distribution vs
   outcomes, calibration over time), reproducible containers/lockfile, and a
   small read-only API/dashboard if humans need the sheet. Never auto-bet; keep
   human-in-the-loop and logging.
6. **Staking/bankroll only after demonstrated edge:** flat stakes are right for
   measuring; if a future strategy passes the edge gate on a sufficient sample,
   then evaluate fractional Kelly/risk limits with drawdown controls and
   transaction/limits modeling. The current drawdowns (675.76 and 1,055.93
   units; longest losing runs 13 and 27) show why staking discipline and sample
   size matter even before profitability.
7. **Expand data scope:** more leagues/seasons, xG/lineups/referee/travel/schedule
   data, and proper team-alias mapping; add pre-registered prospective periods
   so the next evaluation is truly out-of-sample in time.

The most important next experiment is not a more complex model; it is better
market data and a prospective evaluation protocol. The current system shows how
easy it is for a mathematically sound, calibrated model to lose after margin,
and how the surrounding pipeline — caching, validation, leakage guards,
walk-forward reproduction, honest reporting — is what makes that negative
result trustworthy and useful.
