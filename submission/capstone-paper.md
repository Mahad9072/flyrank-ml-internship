# Refresh / Content Opportunity Scoring: Ranking Existing Pages for Editorial Review

- **Author:** Mahad Imran
- **Lane:** Refresh / Content Opportunity Scoring
- **Repo:** https://github.com/Mahad9072/flyrank-ml-internship
- **Date:** 24 December 2026
- **Status:** DRAFT — warehouse run added 24 Dec 2026; see remaining TODO markers. Not yet deployed or submitted.

## 0. Abstract

Editors cannot manually review every existing page, so this work asks which pages should be inspected first for a possible content refresh. I used the anonymized FlyRank starter slice of 30,000 pages × 44 columns, of which 54.2% carry a declining label. I compared transparent stale-and-visible rules and readable trees against a random-forest pipeline evaluated on a client holdout, deliberately excluding every label-derived trend and window field. On that holdout the random forest reached Precision@50 = 0.680 against 0.240 for the pipeline rule baseline, while a stricter stale-and-visible rule was precise in-sample (Precision@50 = 0.660) but covered only 17 pages. A follow-up run on the gated FlyRank warehouse release (notebook 03, Colab, 24 Dec 2026) modelled 102,203 pages at a 63.3% declining base rate; a random forest reached 0.653 accuracy on a stratified random split — only modestly above the base rate, and that split is not time-aware or future-window sealed (Section 5). The output is a ranked review queue for a human editor — decision support for where to look first, not an automatic publishing decision and not a causal claim about why a page declined.

## 1. Problem framing

**Decision supported:** given a large inventory of existing content, which pages should an editor inspect first when deciding whether a refresh is worth doing?

- **Unit of analysis:** one existing content page (one row, keyed by `content_id`).
- **Output:** a ranked score/queue of pages, highest refresh-review priority first.
- **Human action:** an editor opens the top of the queue, checks the page against editorial context, and decides whether to refresh, monitor, or leave it alone.
- **Cost of a wrong call:** a false positive wastes scarce editorial time on a healthy page; a false negative leaves a visible, declining page unreviewed while it keeps losing traffic. Because review capacity is the bottleneck, ranking quality at the top of the queue (Precision@K) matters more than overall accuracy.
- **Why ML helps:** no single threshold separates declining from non-declining pages. In ML-03's freshness × visibility table the declining rate moved with the *interaction* of staleness and visibility, not with either alone, and simple intuitions failed — search volume was essentially uncorrelated with impressions (r = 0.001). A model can combine weak signals (age, visibility, position, engagement) into one defensible ordering, provided it is compared honestly against a transparent rule.

This framing is consistent with my own background building practical AI products — a Roman Urdu emotion-aware customer-intelligence final-year project at SZABIST University Hyderabad and co-founding MALSHI, a D2C brand where deciding which content to fix first is a real, recurring decision.

I chose this lane because it is the same decision I face outside the internship. As a co-founder of MALSHI — currently Instagram-based, with no website yet — our content is posts and reels rather than web pages, but the question is identical: with limited time, which existing content do we revisit first, and which do we leave alone? My final-year project at SZABIST Hyderabad, an emotion-aware system for Roman Urdu customer text for D2C brands, taught me the other half of the lesson: a score is only useful if a human can act on it. I would use this queue the way I want a brand to use my FYP output — as a short, ranked list for a person to review, not as an automatic decision. *(Reflection drafted for Mahad's approval.)*

## 2. Data safety

**Data used:** the bundled anonymized starter slice, 30,000 rows × 44 columns, 32 clients, declining rate 0.542 (16,262 / 30,000). No titles, URLs, client names, domains, or keywords were used as features, and nothing client-identifying appears in this paper or in `work/`. Pseudonymous IDs (`content_id`, `client_id`) were used only for grain checks and grouped splitting, never as features.

**Deliberately excluded (leakage):**

- `trend_direction` and `trend_pct` — label-derived fields. A depth-limited tree allowed to use `trend_pct` reached Precision@50 = 1.000 by splitting at `trend_pct <= -20.05` (ML-01, notebook 02). That perfect score is the leakage warning, not a result.
- Last-30-day / previous-30-day window fields. In ML-04 I recomputed `trend_pct` from those windows and matched the shipped values within 0.05, which proves those windows *define* the label; using them as features would be circular. They are excluded everywhere, and the exclusion is asserted in code in ML-07.
- Product-flag / trend-derived columns generally, for the same reason.

**Data-contract findings that shaped modelling (ML-04, verified by queries):**

- Grain is unique: 30,000 distinct `content_id`, 0 duplicates. Pages per client are extremely skewed (min 3, median 567, max 7,008), which is why evaluation groups by client instead of splitting rows.
- Missingness is systematic, not random: `word_count` is missing for 28.3% of keyword articles and 0% of other content types; `provider_used` is missing on 21,438 rows. Missingness therefore carries content-type information and must be handled explicitly rather than dropped blindly.
- `avg_position = 0` is a sentinel, present on 1,205 rows, not a real position.
- 26.6% of pages have fewer than 100 impressions and `ai_sessions > 0` on only 6.4% of pages, so several signals are sparse.
- The starter CSV has no date columns, so a true time-aware split is not possible on this slice.

**Warehouse release (notebook 03, run in Colab 24 Dec 2026).** Access to the gated FlyRank warehouse dataset was granted to Hugging Face account Mahad9072, and the run used a READ token supplied only via the notebook secret prompt (never committed). Table row counts printed by the notebook: `dim_clients` 104; `dim_content` 519,606; `fact_daily` 78,835,655; `fact_daily_sample` 11,694,072; `fact_query_90d` 2,414,248. `fact_daily` spans 2025-01-27 to 2026-06-30, and 4 clients have 12+ months of GSC data. The modelling frame built in that run: features (111,247 × 6), joined (111,247 × 13), and after dropping rows with missing values, `model_data` (102,203 × 13). The declining label rate was 0.643 in the joined frame and 0.633 in `model_data` (class 0: 37,557; class 1: 64,646). No client-identifying details from the warehouse appear in this paper, and no warehouse data extracts were committed.

## 3. Baseline

Two transparent baselines were built, and they must not be confused, because they were measured differently:

**Baseline A — pipeline rule baseline (client holdout).** The reference pipeline's rule score, evaluated on the same client-holdout test set as the models: Precision@20 = 0.150, Precision@50 = 0.240, ROC AUC = 0.627, average precision = 0.468. This is the fair, like-for-like comparator for the model in Section 5.

**Baseline B — stale × visible hand rule (in-sample, ML-01 notebook 02 / ML-07).** Rank pages that are both stale (≥180 days since update) and visible (≥500 impressions) first. In-sample it reached Precision@20 = 0.950 and Precision@50 = 0.660, reproduced exactly in ML-07. But the stale-and-visible pool contains only **17 pages**, 94.1% of them declining — precise, with near-zero coverage. In the ML-07 queue, ranks 18–20 are zero-score pages ordered by impressions, which is why queue-order Precision@20 = 0.900 rather than 0.950 (zero-score tie-breaking, stated openly in the notebook). Of the top 50, 20 are false positives. Baseline B shows the intuition "stale + visible ⇒ declining" is real but far too narrow to run an editorial queue on its own.

Both baselines are fair comparisons in different ways: A shares the model's split and metric; B is the rule a human would actually write first, and its coverage failure is itself a finding.

## 4. Model / analysis

**Target, in one sentence:** predict `is_declining_label` — whether a page is labelled declining — from non-leaky page, visibility, position, and engagement signals, in order to rank pages for refresh review.

**Readable model first (ML-01, notebook 02).** A depth-2 decision tree split first on `impressions_90d <= 5.5`, then on average position / `content_age_days <= 312.5`, reaching in-sample Precision@20 = 0.650 and Precision@50 = 0.640 — slightly *behind* Baseline B in-sample (0.660), because tied leaf scores blur the top of the ranking. Deeper trees improved in-sample Precision@50 to 0.660 (depth 3) and 0.720 (depth 4), which is expected in-sample and not evidence of generalisation. On a held-out 20% row split the ordering flipped (hand rule 0.480 vs tree 0.680), but a row split leaks client identity across train/test, so that comparison is directional only. Swapping `impressions_90d` out for `engagement_rate` gave Precision@50 = 0.660 with splits on `avg_position <= 0.55` then `content_age_days <= 287.5`.

**Pipeline model (client holdout).** Logistic regression, a decision tree, and a random forest were trained on 27,675 rows and tested on 2,325 rows from held-out clients. The random forest was selected by Precision@50. Its exact feature set (52 features after encoding) was:

- Numeric: `search_volume`, `competition`, `cpc`, `word_count`, `char_count`, `log_impressions_90d`, `log_clicks_90d`, `log_sessions_90d`, `log_ai_sessions_90d`, `days_with_impressions`, `days_with_sessions`, `content_age_days`, `days_since_last_update`, `ctr`, `avg_position`, `engagement_rate`, `scroll_rate`, `ai_traffic_pct`.
- Categorical: `competition_level`, `content_type`, `main_intent`, `age_tier`, `freshness_tier`, `word_count_tier`, `impression_tier`, `position_tier`.

Left out on purpose: all `trend_*` fields, last/previous-30-day window fields, product flags, and every identifier or text field, per Section 2. A random forest fits this lane because the signal is interaction-heavy (freshness × visibility), thresholds are non-linear, and several inputs are sparse or sentinel-coded; the readable tree is retained alongside it so the logic can be explained, not just scored.

**Warehouse model (notebook 03).** A random forest was trained on the warehouse `model_data` frame (102,203 rows, 63.3% declining) to predict `is_declining`. Honestly stated: this run did **not** use a future-window label, so it does not yet show the model predicting decline *after* the feature window; results remain associational. A future-window, time-aware version is still the right next step before any stronger claim.

## 5. Evaluation

**Split:** client holdout — whole clients assigned to train or test (27,675 train / 2,325 test rows), seed 42. Grouping by client is essential because pages-per-client ranges from 3 to 7,008; a row split would let the model memorise a client's pages and inflate every metric. A time-aware split would be preferable still, but the starter slice has no date columns.

**Base rate first:** 54.2% of pages are declining, so a Precision@50 of 0.54 is achievable by ranking at random. Every number below should be read against that.

**Model vs baseline, same split, same metric (client holdout):**

| Model | ROC AUC | Avg precision | Precision@20 | Precision@50 | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Rule baseline (A) | 0.627 | 0.468 | 0.150 | 0.240 | 0.189 | 0.274 |
| Logistic regression | 0.700 | 0.522 | 0.350 | 0.400 | 0.567 | 0.566 |
| Decision tree | 0.742 | 0.575 | 0.650 | 0.660 | 0.716 | 0.634 |
| Random forest | 0.747 | 0.610 | 0.700 | 0.680 | 0.741 | 0.638 |

The random forest's Precision@50 = 0.680 is about 2.8× the rule baseline's 0.240 on the same holdout, and its ROC AUC (0.747 vs 0.627) shows the lift is discrimination, not just base rate. Honestly stated limits: Precision@50 = 0.680 still means roughly 16 of the top 50 queued pages are not labelled declining, and average precision of 0.610 against a 0.542 base rate is a modest, not dramatic, ranking improvement.

**Error analysis.** The clearest errors are structural. Baseline B's top ranks are excellent until its 17-page pool runs out, after which zero-score tie-breaking fills the queue — a coverage error, not a scoring error. In ML-07's top 50, 20 pages are false positives, consistent with the holdout Precision@50. Sparse-signal pages are the other weak spot: 26.6% of pages have under 100 impressions, so position and CTR estimates for them are noisy, and the `avg_position = 0` sentinel (1,205 rows) can mislead any model that treats it as a real position. Discovery checks also warn against single-signal stories: median word count barely differs between declining (2,909) and rising (2,848) pages, and median content age is *lower* for declining pages (216 days) than stable ones (300 days) — age alone does not mean decline.

**Warehouse evaluation (notebook 03, 24 Dec 2026).** Split: 25% stratified random split, seed 42 — 76,652 train / 25,551 test rows. This split is **not** time-aware and **not** future-window sealed, so no "evaluated blind" claim is made; pages from the same client and period can appear on both sides, which can flatter the metrics. Base rate first: 63.3% of `model_data` pages are declining, so predicting "declining" for everything already scores 0.633 accuracy. Against that, the random forest reached accuracy **0.653** — only modestly above the base rate.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| 0 (not declining) | 0.545 | 0.334 | 0.414 |
| 1 (declining) | 0.684 | 0.838 | 0.753 |
| Macro average | — | — | 0.584 |

Read plainly: the model catches most declining pages (recall 0.838) largely by predicting decline often, while it misses two-thirds of non-declining pages (class-0 recall 0.334). No Precision@K, ROC AUC, or average precision was produced by this warehouse run, so none is claimed for it, and these accuracy figures are not comparable with the starter-slice Precision@K ranking numbers above. A sealed, time-aware warehouse evaluation — with its builder and metrics file committed — is still needed before any blind-evaluation claim.

## 6. Interpretation

What the model actually found, in plain words: **sustained visibility matters more than any single snapshot.** The random forest's top features were `days_with_impressions` (importance 0.161), `log_impressions_90d` (0.128), `avg_position` (0.108), and `content_age_days` (0.095), followed by content-length features (`word_count` 0.041, `char_count` 0.040) and `ctr` (0.033). The readable tree told the same story from the other direction: its first split was on impressions, separating barely-visible pages from the rest before age entered at all.

Surprises and negative results, which are results too:

- **Search volume does not predict impressions here** (r = 0.001; every page in the slice has impressions > 0, so filtering does not change it). Keyword demand and realised visibility are different things in this data.
- **Position and CTR move together as expected but weakly** (r = −0.239 for pages with ≥100 impressions), and mean CTR falls monotonically by position tier, from 0.3548% (page 1) to 0.0554% (deep). Directional, not causal.
- **Longer is not safer:** median word count is nearly identical for declining and rising pages (2,909 vs 2,848).
- **Older is not automatically declining:** median content age is lower for declining pages (216 days) than for stable (300) or rising (292) pages. Staleness only bites in combination with visibility — exactly the interaction Baseline B exploits and exactly why its pool is so small.
- **The perfect score was leakage:** `trend_pct` alone gives Precision@50 = 1.000. Any future version of this work that reports a near-perfect number should be assumed leaky until proven otherwise.

No causal claims are made: nothing here shows that refreshing a page *causes* recovery, and nothing here "predicts Google's algorithm." These are observed/measured associations used for decision support.

Two findings surprised me most. The first was the perfect score: a tree allowed to use `trend_pct` reached Precision@50 = 1.000, and my first instinct was excitement before I understood it was leakage — the field already contained the answer. That changed how I read every result since, including in my FYP: a number that looks too good is a reason to check the data contract, not to celebrate. The second was how small the obvious rule's world is: stale-and-visible pages were 94.1% declining, exactly as intuition says, but there were only 17 of them in 30,000 pages. For MALSHI, that is a useful warning against building a content routine around one obvious signal — the precise rule covers almost nothing, and the honest model (holdout Precision@50 = 0.680 against the rule baseline's 0.240) earns its place by ranking the other 99.9% of pages defensibly. *(Reflection drafted for Mahad's approval.)*

## 7. Recommendation

**How an editor uses this tomorrow:** work the ranked queue from the top. The pipeline's queue labelled 3,576 pages high-confidence, 11,424 medium, and 15,000 low, with action mixes led by `monitor` (13,069), `refresh` (8,207), and `refresh_and_review_ctr` (6,655). In practice: inspect high-confidence, high-visibility pages first; treat `refresh_and_review_ctr` items as "visible but under-clicked — check title/snippet and intent match before rewriting"; leave `monitor` items alone until the next scoring run. Baseline B's 17 stale-and-visible pages are the safest first manual checks of all, precisely because the pool is tiny and 94.1% declining.

**Confidence and limits, explicitly:** confidence is moderate for *ranking* (holdout AUC 0.747, Precision@50 0.680 vs 0.542 base rate) and low for any individual page — about a third of the top 50 will not be declining. The label is contemporaneous, not future-window; the slice is 32 clients with very uneven sizes; there are no dates, so seasonality and recency effects are unmeasured; and no refresh outcome data exists here, so the queue prioritises *review*, and cannot promise recovery. A human editor's judgement remains the decision; the score only orders the work.

The warehouse run does not change this recommendation yet: with accuracy only modestly above its 63.3% base rate and a non-time-aware split, it is supporting evidence that the signal exists at warehouse scale, not a basis for automated action. Validating the queue against a future window (did top-ranked pages actually decline next period?) and, ideally, against recorded refresh outcomes remains the required next step.

## 8. Reproducibility

From a fresh clone of https://github.com/Mahad9072/flyrank-ml-internship:

```bash
pip install -r requirements.txt   # pandas, numpy, scikit-learn, matplotlib, reportlab, duckdb, huggingface_hub
python scripts/run_all.py         # prepare -> baseline -> train -> evaluate -> PDF
```

- Random seed: `RANDOM_STATE = 42` throughout training and splitting; client holdout shuffles clients with a seeded generator.
- Assignment notebooks: `notebooks/01_first_look_and_discovery.ipynb`, `notebooks/02_your_first_readable_model.ipynb` (ML-01), and `work/notebooks/w01_research_question.ipynb` (ML-02), `w02_ml_task_framing.ipynb` (ML-03), `w03_data_contract.ipynb` (ML-04), `w04_baseline_score.ipynb` (ML-07) — each executed top-to-bottom with outputs embedded, 0 errors.
- Environment used for the executed runs: pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, matplotlib 3.11.2, reportlab 5.2.0.
- Generated queue CSVs are gitignored and must not be committed; notebooks and scripts regenerate them.
- No sealed/blind holdout is claimed in this draft, so no sealed-frame artefacts are asserted. If one is added, its builder and metrics file must be committed with it.

> **TODO (Mahad):** re-run `python scripts/run_all.py` and the six notebooks from a fresh clone yourself, confirm the numbers in Sections 3–6 match, then deploy this paper and put its URL in `submission/paper_url.txt` (currently a placeholder) before submitting ML-CAP-01 with the repo URL.

## 9. Acknowledgments & data credit

Built on the FlyRank ML Internship dataset — https://flyrank.ai. Thanks to the FlyRank team for the starter slice, lane guides, and review rubric that shaped this work.

I also want to thank my teachers at SZABIST University Hyderabad, whose coursework in machine learning and data mining gave me the foundation this internship built on, and the friends I co-founded MALSHI with, who keep reminding me that a model only matters when someone has to act on it. *(Acknowledgments drafted for Mahad's approval — add or remove names as he wishes.)*

---

### Claims checklist (delete before deploying)

- Language used: observed / measured / directional / decision-support only; no causal claims; no "predicted Google's algorithm"; no client-identifying details.
- Base rate (54.2%) reported next to every Precision@K; AUC/lift over baseline given as the honest discrimination numbers.
- In-sample numbers (Baseline B, readable tree) are labelled in-sample and never compared directly with holdout numbers.
- Starter-slice figures trace to executed notebooks/pipeline outputs from 23 Dec 2026; warehouse figures trace to the notebook 03 Colab run of 24 Dec 2026 (stratified random split, not time-aware/future-window sealed; no warehouse Precision@K claimed). Re-verify on a fresh re-run before submission.
- Remaining TODOs: Mahad fresh-clone re-run, deploy paper and set `submission/paper_url.txt`, Mahad approval of drafted reflections/acknowledgments.
