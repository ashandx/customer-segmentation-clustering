# customer-segmentation-clustering

`pandas` · `numpy` · `scikit-learn` (`KMeans`, `PCA`, `StandardScaler`, `silhouette_score`)
· `matplotlib` · `seaborn` · RFM feature engineering · unsupervised clustering ·
k selection via elbow and silhouette

Segmenting the customers of a UK online retailer by purchasing behaviour, so a marketing
team can target campaigns instead of treating the base as one group. Given a transaction
log, build a per-customer RFM profile (Recency, Frequency, Monetary), cluster it with
K-Means, and translate each cluster into a named segment a campaign can act on: keep the
high-value regulars, grow the mid-value ones, and decide how much to spend on the lapsed.
This is the unsupervised counterpart to `london-airbnb-regression` (regression) and
`telco-churn-classification` (classification): no target variable, so the work is in
feature construction, choosing the number of clusters, and defending what each cluster
means.

## Key findings

- **Spend is heavily concentrated.** One segment, 16.1% of customers (946), holds 70.1% of
  net spend. Their median customer bought 15 times, most recently 18 days before the
  snapshot.
- **Half the customer base is worth very little.** The two low-value segments are 51.7% of
  customers and 8.3% of spend. They look almost the same on frequency and spend (1 to 2
  orders, £322 vs £365 median) and differ mainly on recency (71 vs 463 days).
- **Four segments, chosen on interpretability, not on a clear winner.** Silhouette is
  highest at k = 2 (0.414) and flat between k = 4 and 5 (0.356 vs 0.357), and the elbow is
  gradual. k = 4 splits the base into segments a campaign can act on, while k = 5 would add
  a lapsed former regulars group at no gain in separation.
- **The segments are stable.** Refitting with five other seeds gives an adjusted Rand index
  of 0.92 to 1.00 against the final model.
- **The clusters are bands, not separate groups.** In a 2D PCA view (93.7% of variance)
  the clusters touch with no clear gaps: K-Means is dividing one continuous spread of
  customers by value and recency.

## Data

`data/online_retail_II.xlsx` is the [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii):
transactions for a UK-based online gift retailer, roughly 1 million rows across two sheets
(2009-2010 and 2010-2011), fields Invoice, StockCode, Description, Quantity, InvoiceDate,
Price, Customer ID, Country. The file is committed to the repo as-is (45.6 MB, under
GitHub's 50 MB warning threshold), matching Projects 1 and 2, so there is nothing to
download. See the UCI page above for the source and licence terms.

## Approach

1. **Cleaning** (`eda.ipynb`). The two sheets overlap for 2010-12-01 to 2010-12-09, so the
   2010-2011 sheet is only taken after the last 2009-2010 timestamp. Rows without a
   Customer ID (22.5% of rows) and rows with Price <= 0 are dropped. Cancellations are kept
   so returns count against net spend. This leaves 809,491 rows and 5,939 customers.
2. **RFM** (`eda.ipynb`). Recency is days since the last non-cancelled invoice (snapshot the
   day after the last invoice). Frequency is distinct non-cancelled invoices. Monetary is net
   spend, returns included. The 61 customers with only cancellations have no purchase to
   score and are dropped, leaving **5,878 customers**.
3. **Preprocessing** (`clustering.ipynb`). Frequency (skew 12.6) and Monetary (skew 26.7)
   are log1p-transformed. The 35 customers with Monetary <= 0 are clipped to zero first,
   because log1p is undefined at or below -1. Recency (skew 0.89) is left as is. All three
   are then standardised with `StandardScaler`. Extreme customers are kept, not dropped or
   capped: the top 1% hold 30.9% of net spend.
4. **Choosing k.** K-Means (`n_init = 10`, `random_state = 42`) for k = 2 to 10, compared on
   inertia (elbow) and silhouette, then on cluster sizes and cross-tabs between k = 3, 4
   and 5.
5. **Stability.** The final k = 4 model is refitted with five other seeds and compared by
   adjusted Rand index.
6. **PCA** to two components, only to plot the clusters. K-Means runs on all three scaled
   features.
7. **Profiling** in original units, medians first because R/F/M are skewed, then a named
   persona and suggested action per segment.

## Results

![Elbow and silhouette for k = 2 to 10](images/choosing_k.png)

| Persona | Customers | Median Recency / Frequency / Monetary | Share of spend | Suggested action |
|---|---|---|---|---|
| Champions | 946 (16.1%) | 18 days / 15 / £6,017 | 70.1% | Retain without discounting: early access and volume pricing; flag as a churn risk past 54 days |
| Loyal Mid-Value | 1,891 (32.2%) | 57 days / 5 / £1,526 | 21.6% | Grow basket size with cross-sell, bundles and a free-delivery threshold |
| Recent Occasional | 1,399 (23.8%) | 71 days / 2 / £365 | 3.6% | Nudge a third order with a time-limited email offer while still recent |
| Lapsed One-Timers | 1,642 (27.9%) | 463 days / 1 / £322 | 4.7% | One reactivation email, then leave out of paid campaigns; pick out former regulars for win-back |

![K-Means clusters projected onto two principal components](images/pca_clusters.png)

PC1 (73.6% of variance) is a value axis: Frequency and Monetary load positive and Recency
negative, so the segments run Champions → Loyal Mid-Value → Recent Occasional → Lapsed
One-Timers from right to left. PC2 (20.1%) is mostly Recency and separates the two
low-value segments. The thin line on the far left is near-zero spenders, most of them
one-time buyers.

## Setup

```bash
conda create -n customer-segmentation-clustering python=3.11
conda activate customer-segmentation-clustering
pip install -r requirements.txt
```

## Run

```bash
jupyter notebook notebooks/
```

Two notebooks, run top to bottom: `eda.ipynb` (cleaning, EDA, RFM feature engineering)
then `clustering.ipynb` (re-runs the RFM build at the top since notebooks do not share
kernel state, then scaling, K-Means, PCA, profiling).

## Known limitations

- **Clipping.** 35 customers (0.6%) with zero or negative net spend were clipped to zero
  before the log transform, so a customer at -£10,954 is treated the same as one at £0.
  Their combined net spend is -£31,600.
- **Soft boundaries.** The clusters are bands in one continuous spread, not separate
  groups. Customers near a boundary move between neighbouring clusters from seed to seed.
- **k = 4 merges a win-back group.** At k = 5, 909 lapsed former regulars (median 392
  days, 3 orders, £847) form their own segment. At k = 4, 600 of them sit in Lapsed
  One-Timers, so a win-back campaign has to pick them out first.
- **RFM only.** The segments use no product, country or channel data, so they describe how
  customers buy, not what or why. There is no first-purchase date, so Recent Occasional
  can't be split into new and occasional customers.
- **Identified customers only.** Rows without a Customer ID (22.5% of rows, 13.6% of net
  value) are excluded, so guest buyers are not segmented.
- **Within-sheet duplicate lines are kept.** There is no line-number column to tell a
  logging error from a repeat item. If they are errors, Monetary is overstated by roughly
  0.2 to 0.35%.
- **The suggested actions are hypotheses** from the profiles and have not been tested.
- **Repeated code.** The load, clean and RFM steps are copied into the top of
  `clustering.ipynb` instead of living in a shared, tested module.
