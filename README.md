# CSR-to-Financial Database Linkage

Fuzzy-matches corporate sustainability report data to the CRSP/Compustat Merged (CCM) financial panel using a three-pass entity resolution strategy, enabling researchers to attach stock-return and accounting controls to ESG disclosure measures.

---

## Business or policy problem

Quantitative research on the financial effects of ESG disclosure — and regulatory analysis connecting sustainability reporting to firm valuation or investor behavior — requires linking sustainability report data to financial databases. In practice this linkage is never clean. CSR report filenames follow informal naming conventions, Compustat tickers change over time, companies have multiple share classes (BRK.A vs. BRK.B), and legal name suffixes (Inc., Corp., Holdings) vary unpredictably between sources.

Manual linkage does not scale to thousands of firm-years. A naive exact-match on tickers misses any company whose CSR filename ticker differs from Compustat's current ticker. A pure fuzzy-name match produces too many false positives without a confidence threshold.

This pipeline implements a graded three-pass strategy that prioritizes structural identifiers (tickers) before falling back to text similarity, outputs matches in three confidence tiers, and uses cosine similarity on character n-grams — rather than word tokens — to handle abbreviated, suffix-heavy company names reliably.

For a Big 4 sustainability advisory team building a cross-company database, or an academic researcher assembling a CSR-Compustat panel, this pipeline turns an error-prone manual task into a documented, reproducible process with explicit quality tiers.

---

## Methodology

The pipeline uses three sequential matching passes:

**Pass 1 — Exact ticker + year**

CSR report filenames follow the convention `EXCHANGE_TICKER_YEAR.pdf`. The pipeline parses each filename to extract the ticker symbol and fiscal year, then performs an exact inner join to the CCM panel on `(ticker, fyear)`. A name-similarity check is applied to all ticker matches as a guard against ticker reuse across different companies over time (a real issue in CRSP data): matches where the cleaned company names have cosine similarity below 0.50 are demoted to the review bucket.

**Pass 1b — Share-class-stripped base ticker**

Many CSR reports carry only the primary ticker (GOOG) even when Compustat lists a share-class variant (GOOG.A, GOOG.C). This pass strips the share-class suffix and retries the join, recovering these cases without the cost of fuzzy matching.

**Pass 2 — TF-IDF character 3-gram fuzzy name match**

Residual unmatched CSR firms are matched against CCM within each fiscal year using TF-IDF cosine similarity on character 3-grams. The vectorizer is fit jointly on the CCM name list and the CSR name list so that IDF weights reflect the full distribution of names in the candidate pool. Matches below 0.80 cosine similarity are discarded; matches between 0.80 and 0.92 go to a review CSV; matches at or above 0.92 are auto-accepted.

Before any matching, company names are normalized by lower-casing, removing legal-entity suffixes (Inc., Corp., LLC, Holdings, Group, etc.), stripping punctuation, and collapsing whitespace.

**Output tiers**

- `matched_clean.csv` — high-confidence matches safe to use directly
- `matched_review.csv` — medium-confidence matches requiring spot-checking
- `unmatched.csv` — CSR firms with no viable CCM counterpart (useful for identifying coverage gaps)

---

## Data

- **Input 1 — CSR results CSV:** One row per CSR report with at minimum a `Filename` column (`EXCHANGE_TICKER_YEAR.pdf`) and a `Company` column. Typically produced by an upstream extraction pipeline (e.g., the ESG Action Extractor in this portfolio).
- **Input 2 — CCM yearly panel CSV:** CRSP/Compustat Merged extract with `tic`, `conm`, `fyear`, and optionally `gvkey`, `lpermno`, `cusip`, `fic`, `loc`, `sic`, `naics`. Available via WRDS.
- **Limitations:** The ticker-based passes rely on the CSR filename encoding the correct ticker. The fuzzy name pass is calibrated on English-language names; non-English names or heavy use of abbreviations may require threshold adjustment.

---

## Key outputs

Three CSVs: `matched_clean.csv` (high-confidence matches with gvkey, permno, SIC, CUSIP, and match score), `matched_review.csv` (medium-confidence matches), `unmatched.csv` (unlinked CSR observations). Match rates are printed to stdout on completion.

---

## Skills demonstrated

Multi-pass entity resolution, TF-IDF character n-gram cosine similarity, regex, pandas, scikit-learn, CRSP/Compustat financial database identifiers

---

## How to run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Update paths in the script**
At the top of `main.py`, set `CSR_PATH`, `CCM_PATH`, and `OUTDIR` to your local file locations. The CCM extract should be in standard WRDS CSV format.

**3. Run**
```bash
python main.py
```

The script prints match counts at each pass and a final summary table to stdout. Output CSVs are written to `OUTDIR`.

**4. Review outputs**
- Use `matched_clean.csv` for automated downstream analysis.
- Spot-check a sample of `matched_review.csv` and promote confirmed matches to the clean set manually.
- Examine `unmatched.csv` to understand coverage limitations.
