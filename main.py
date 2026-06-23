# -*- coding: utf-8 -*-
"""
CSR-to-Financial Database Linkage Pipeline
===========================================
Fuzzy-matches corporate sustainability report (CSR) data to CRSP/Compustat
Merged (CCM) yearly panel data using a three-pass strategy:
  Pass 1  -- Exact ticker + year match, name similarity verified
  Pass 1b -- Share-class-stripped base ticker match (e.g., GOOG.A -> GOOG)
  Pass 2  -- TF-IDF character 3-gram cosine similarity on company names

Outputs three CSVs: matched_clean.csv, matched_review.csv, unmatched.csv
"""

import os
import re
import sys
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================ CONFIGURATION ==================================
# Paths — update these to point at your local data files before running.
CSR_PATH = "/home/nermine/Desktop/Paper 1/1.data/1.raw/summary_results_optimized.csv"
CCM_PATH = "/home/nermine/Desktop/Paper 1/1.data/1.raw/ccm_yearly.csv"
OUTDIR   = "/home/nermine/Desktop/Paper 1/1.data/1.raw/match_output"

# CCM column names (lowercase after load).  Adjust if your extract differs.
CCM_GVKEY  = "gvkey"
CCM_PERMNO = "lpermno"
CCM_TIC    = "tic"
CCM_NAME   = "conm"
CCM_YEAR   = "fyear"
CCM_CUSIP  = "cusip"
CCM_FIC    = "fic"   # Foreign Incorporation Code — primary US filter
CCM_LOC    = "loc"   # Headquarters location — fallback US filter

REQUIRED_COLS = [CCM_TIC, CCM_NAME, CCM_YEAR]
OPTIONAL_COLS = [CCM_GVKEY, CCM_PERMNO, CCM_CUSIP, CCM_FIC, CCM_LOC,
                 "sic", "naics"]

# Matching thresholds (cosine similarity, 0–1 scale).
#   HIGH_CONF         — fuzzy name matches at or above this are auto-accepted.
#   REVIEW_FLOOR      — fuzzy name matches below this are discarded entirely.
#   TICKER_NAME_FLOOR — even when tickers agree, names must still overlap here
#                       to guard against ticker reuse across different companies.
HIGH_CONF         = 0.92
REVIEW_FLOOR      = 0.80
TICKER_NAME_FLOOR = 0.50
# =============================================================================


# ----------------------------- NAME CLEANING ---------------------------------
# Pre-compile the suffix pattern once; re-use on every call to clean_name().
_SUFFIX_RE = re.compile(
    r"\b("
    r"incorporated|corporation|corp|inc|"
    r"ltd|limited|llc|lp|llp|plc|"
    r"co|company|companies|cos|"
    r"group|grp|holdings|holding|hldg|hldgs|"
    r"ag|sa|nv|se|spa|gmbh|ab|asa|oyj|"
    r"the|"
    r"class\s+[abc]|cl\s+[abc]|"
    r"old|new|spn|redh"
    r")\b\.?",
    flags=re.IGNORECASE,
)


def clean_name(name: str) -> str:
    """
    Normalise a company name for fuzzy matching.

    Strips legal-entity suffixes (Inc, Corp, LLC, Holdings, etc.), punctuation,
    and share-class labels so that "Apple Inc." and "APPLE INCORPORATED" both
    reduce to "apple".  This normalisation is applied uniformly to CSR names
    and CCM names before any similarity computation.

    Parameters
    ----------
    name : str
        Raw company name string (may be NaN).

    Returns
    -------
    str
        Lowercase, suffix-stripped, whitespace-normalised name, or "" if input
        is null/empty.
    """
    if pd.isna(name):
        return ""
    s = str(name).lower()
    s = re.sub(r"&", " and ", s)        # ampersand -> "and"
    s = re.sub(r"[^a-z0-9\s]", " ", s)  # drop non-alphanumeric
    s = _SUFFIX_RE.sub(" ", s)           # strip legal suffixes
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ----------------------------- FILENAME PARSING ------------------------------
# CSR files follow the convention:  EXCHANGE_TICKER_YEAR.pdf
# e.g. NYSE_AAPL_2019.pdf  or  NASDAQ_GOOG.A_2021.pdf
_FN_RE = re.compile(r"^([A-Z]+)_([A-Z0-9\.\-]+)_(\d{4})\.pdf$", re.IGNORECASE)


def parse_filename(fn: str) -> dict:
    """
    Extract exchange, ticker, and fiscal year from a CSR report filename.

    The naming convention EXCHANGE_TICKER_YEAR.pdf encodes three fields that
    anchor the linkage to CCM.  If the filename does not match the pattern
    (e.g., a manually renamed file), all three fields are returned as None and
    the row falls through to the fuzzy-name pass.

    Parameters
    ----------
    fn : str
        Bare filename string, e.g. "NYSE_IBM_2020.pdf".

    Returns
    -------
    dict
        Keys: "exchange", "ticker", "year_fn".  Values are None on parse
        failure.
    """
    m = _FN_RE.match(str(fn))
    if not m:
        return {"exchange": None, "ticker": None, "year_fn": None}
    return {
        "exchange": m.group(1).upper(),
        "ticker":   m.group(2).upper(),
        "year_fn":  int(m.group(3)),
    }


# -------------------------------- LOAD DATA ----------------------------------
def load_csr(path: str) -> pd.DataFrame:
    """
    Load the CSR summary results CSV and attach parsed filename metadata.

    The input CSV contains one row per CSR report with at minimum a "Filename"
    column (EXCHANGE_TICKER_YEAR.pdf) and a "Company" column.  The function
    parses the filename into exchange/ticker/year fields and cleans the company
    name for downstream matching.

    Parameters
    ----------
    path : str
        Absolute path to the CSR summary CSV.

    Returns
    -------
    pd.DataFrame
        CSR data with additional columns: exchange, ticker, year_fn,
        company_clean, csr_id.
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    parsed = df["Filename"].apply(parse_filename).apply(pd.Series)
    df = pd.concat([df, parsed], axis=1)

    df["company_clean"] = df["Company"].apply(clean_name)
    df = df.reset_index(drop=True).rename(columns={"Year": "year"})
    df["csr_id"] = df.index   # stable row ID used for joining across passes
    return df


def load_ccm(path: str) -> pd.DataFrame:
    """
    Load the CRSP/Compustat Merged (CCM) yearly panel and filter to US firms.

    CCM is the industry-standard financial database linking CRSP equity data
    (stock returns, permno) to Compustat accounting data (gvkey, income
    statement, balance sheet).  Restricting to fic=="USA" (incorporation
    country) or loc=="USA" (headquarters) drops foreign private issuers and
    ADRs that would otherwise produce spurious name matches.

    The function also derives a 'tic_base' column by stripping the share-class
    suffix from tickers (e.g., "BRK.B" -> "BRK"), enabling Pass 1b matching.

    Parameters
    ----------
    path : str
        Absolute path to the CCM yearly CSV extract.

    Returns
    -------
    pd.DataFrame
        Filtered, deduplicated CCM panel with cleaned name column and tic_base.

    Raises
    ------
    KeyError
        If any of the required columns (tic, conm, fyear) are missing.
    """
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.lower().str.strip()

    missing_required = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_required:
        raise KeyError(f"CCM file is missing required column(s): {missing_required}")

    # Filter to US firms only.
    # 'fic' (country of incorporation) is the preferred field; 'loc'
    # (headquarters country) is the fallback when fic is absent.
    if CCM_FIC in df.columns:
        df = df[df[CCM_FIC] == "USA"].copy()
        print("  (Filtered CCM to FIC == 'USA')")
    elif CCM_LOC in df.columns:
        df = df[df[CCM_LOC] == "USA"].copy()
        print("  (Filtered CCM to LOC == 'USA')")
    else:
        print("  (Warning: neither 'fic' nor 'loc' found — could not filter for US firms.)")

    present_optional = [c for c in OPTIONAL_COLS if c in df.columns]
    keep = REQUIRED_COLS + present_optional
    df = df[keep].dropna(subset=[CCM_TIC, CCM_YEAR]).copy()

    df[CCM_TIC]  = df[CCM_TIC].astype(str).str.upper().str.strip()
    df[CCM_YEAR] = df[CCM_YEAR].astype(int)

    # tic_base strips share-class suffixes so GOOG.A and GOOG both become GOOG.
    df["tic_base"] = df[CCM_TIC].str.split(r"[.\-]", n=1).str[0]

    if CCM_CUSIP in df.columns:
        df[CCM_CUSIP] = (
            df[CCM_CUSIP].astype(str).str.zfill(9).replace("000000nan", np.nan)
        )

    df["name_clean"] = df[CCM_NAME].apply(clean_name)
    # Keep only the first CCM record per ticker-year to avoid one-to-many joins.
    df = df.drop_duplicates(subset=[CCM_TIC, CCM_YEAR], keep="first")
    return df


# --------------------- SIMILARITY SCORING & MATCHING ------------------------
def _char_ngrams(s: str, n: int = 3) -> list:
    """
    Return overlapping character n-grams from string s, padded with spaces.

    Character n-grams capture partial name overlaps ("apple" ≈ "apple inc")
    better than word tokens when names are short or contain abbreviations.
    Padding with a leading/trailing space gives boundary n-grams additional
    discriminating power.

    Parameters
    ----------
    s : str
        Input string.
    n : int
        N-gram length (default 3).

    Returns
    -------
    list of str
        List of n-gram strings.
    """
    s = f" {s} "
    return [s[i:i + n] for i in range(len(s) - n + 1)]


def append_similarity_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a 'match_score' column to ticker-matched rows using name cosine similarity.

    For rows matched by ticker, this function verifies the match quality by
    computing TF-IDF cosine similarity between the cleaned CSR company name and
    the cleaned CCM company name.

    The vectoriser is fitted on BOTH name lists together (CSR + CCM) so that
    the resulting vocabulary — and the IDF weights assigned to each character
    n-gram — reflect the full distribution of names in this specific match set.
    Fitting on only one side would assign artificially high IDF to n-grams that
    happen to be rare in that half but common overall, distorting the similarity
    scores.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns 'company_clean' (CSR side) and 'name_clean'
        (CCM side), one row per candidate pair.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with 'match_score' column appended (NaN if df is empty).
    """
    if df.empty:
        df["match_score"] = np.nan
        return df

    vec = TfidfVectorizer(analyzer=lambda x: _char_ngrams(x, 3), min_df=1)
    # Fit on the union of both name lists to build a shared vocabulary and
    # consistent IDF weights — this is the correct approach for pairwise
    # similarity because IDF should reflect name frequency across the entire
    # candidate pool, not just one side of the join.
    vec.fit(df["company_clean"].tolist() + df["name_clean"].tolist())

    csr_tf = vec.transform(df["company_clean"])
    ccm_tf = vec.transform(df["name_clean"])

    # Row-wise dot product of L2-normalised TF-IDF vectors equals cosine similarity.
    scores = np.asarray(csr_tf.multiply(ccm_tf).sum(axis=1)).flatten()
    df = df.copy()
    df["match_score"] = scores
    return df


def match_by_ticker(csr: pd.DataFrame, ccm: pd.DataFrame) -> pd.DataFrame:
    """
    Pass 1: merge CSR rows to CCM on exact ticker symbol + fiscal year.

    Tickers are the most precise linkage key when available.  A left-join
    preserves all CSR rows; rows with no CCM match carry match_method=None and
    flow through to later passes.

    Parameters
    ----------
    csr : pd.DataFrame
        Loaded CSR data with 'ticker' and 'year' columns.
    ccm : pd.DataFrame
        Loaded CCM panel with CCM_TIC and CCM_YEAR columns.

    Returns
    -------
    pd.DataFrame
        CSR × CCM merged frame with 'match_method' column
        ("ticker_exact" or None).
    """
    out = csr.merge(
        ccm,
        left_on=["ticker", "year"],
        right_on=[CCM_TIC, CCM_YEAR],
        how="left",
        indicator=True,
    )
    out["match_method"] = np.where(out["_merge"] == "both", "ticker_exact", None)
    return out.drop(columns=["_merge"])


def match_by_name(
    unmatched: pd.DataFrame,
    ccm: pd.DataFrame,
    floor: float = REVIEW_FLOOR,
) -> pd.DataFrame:
    """
    Pass 2: TF-IDF character 3-gram fuzzy name match within each fiscal year.

    For firms that cannot be linked by ticker, this pass builds a TF-IDF matrix
    of character 3-grams over all CCM company names within each year, then finds
    the highest-cosine-similarity CCM row for each unmatched CSR firm.  Matches
    below `floor` are discarded rather than carried to the review bucket.

    The vectoriser is fitted jointly on CCM names AND CSR names for the year so
    that IDF weights reflect the shared vocabulary — the same rationale as in
    append_similarity_score().

    Matching is performed year-by-year to prevent a firm in year t from being
    erroneously linked to a same-name firm that was listed only in year t±k.

    Parameters
    ----------
    unmatched : pd.DataFrame
        CSR rows with no ticker match, carrying 'company_clean' and 'year'.
    ccm : pd.DataFrame
        Full CCM panel.
    floor : float
        Minimum cosine similarity to consider a fuzzy match (default 0.80).

    Returns
    -------
    pd.DataFrame
        One row per accepted fuzzy match with CCM fields and 'match_score'.
    """
    carry_cols = [c for c in OPTIONAL_COLS if c in ccm.columns]
    output_cols = [CCM_TIC, CCM_NAME, CCM_YEAR] + carry_cols

    rows = []
    for yr, sub in unmatched.groupby("year"):
        sub = sub[sub["company_clean"].str.len() > 0]
        ccm_yr = ccm[ccm[CCM_YEAR] == yr]
        if sub.empty or ccm_yr.empty:
            continue

        ccm_names = ccm_yr["name_clean"].tolist()
        csr_names = sub["company_clean"].tolist()

        vec = TfidfVectorizer(analyzer=lambda x: _char_ngrams(x, 3), min_df=1)
        # Fit on the union of CCM and CSR names so character n-grams that appear
        # in only one list still receive meaningful IDF weights from context.
        tfidf  = vec.fit_transform(ccm_names + csr_names)
        ccm_tf = tfidf[:len(ccm_names)]
        csr_tf = tfidf[len(ccm_names):]

        sims       = cosine_similarity(csr_tf, ccm_tf)
        best_idx   = sims.argmax(axis=1)
        best_score = sims.max(axis=1)

        for i, (_, row) in enumerate(sub.iterrows()):
            score = float(best_score[i])
            if score < floor:
                continue
            ccm_row = ccm_yr.iloc[best_idx[i]]
            rec = {"csr_id": row["csr_id"]}
            for c in output_cols:
                rec[c] = ccm_row[c]
            rec["match_score"]  = score
            rec["match_method"] = "name_tfidf"
            rows.append(rec)

    return pd.DataFrame(rows)


# ------------------------------- OUTPUT --------------------------------------
def write_outputs(
    matched_clean: pd.DataFrame,
    matched_review: pd.DataFrame,
    unmatched: pd.DataFrame,
    outdir: str,
) -> None:
    """
    Write the three result CSVs to disk.

    Three output buckets allow downstream researchers to decide how much manual
    verification they want to invest: use only matched_clean.csv for a
    conservative sample, extend with matched_review.csv after spot-checking, or
    investigate unmatched.csv to improve coverage.

    Parameters
    ----------
    matched_clean : pd.DataFrame
        High-confidence matches (score >= thresholds defined above).
    matched_review : pd.DataFrame
        Medium-confidence matches needing manual review.
    unmatched : pd.DataFrame
        CSR rows with no viable CCM match.
    outdir : str
        Directory path where CSVs are written.
    """
    os.makedirs(outdir, exist_ok=True)
    matched_clean.to_csv(os.path.join(outdir, "matched_clean.csv"),   index=False)
    matched_review.to_csv(os.path.join(outdir, "matched_review.csv"), index=False)
    unmatched.to_csv(os.path.join(outdir, "unmatched.csv"),           index=False)


def print_summary(
    csr: pd.DataFrame,
    matched_clean: pd.DataFrame,
    matched_review: pd.DataFrame,
    unmatched: pd.DataFrame,
    outdir: str,
) -> None:
    """
    Print a concise match-rate summary to stdout.

    Parameters
    ----------
    csr : pd.DataFrame
        Full CSR input (used for total count).
    matched_clean, matched_review, unmatched : pd.DataFrame
        The three output buckets.
    outdir : str
        Output directory (printed for reference).
    """
    n = len(csr)
    print("\n=========================== SUMMARY ===========================")
    print(f"  Total CSR observations    : {n:,}")
    print(f"  High-confidence matches   : {len(matched_clean):,}  ({len(matched_clean)/n:.1%})")
    print(f"  Need manual review        : {len(matched_review):,}  ({len(matched_review)/n:.1%})")
    print(f"  Unmatched                 : {len(unmatched):,}  ({len(unmatched)/n:.1%})")
    print("===============================================================")
    print(f"\nFiles written to {outdir}/")


# --------------------------------- MAIN --------------------------------------
def main() -> None:
    """
    Orchestrate the three-pass CSR-to-CCM linkage pipeline.

    Execution order
    ---------------
    1. Load CSR results and CCM panel from disk.
    2. Pass 1  — exact ticker + year merge; verify with name similarity.
    3. Pass 1b — retry residual rows using share-class-stripped base ticker.
    4. Pass 2  — TF-IDF fuzzy name match for remaining unmatched firms.
    5. Combine all passes; split by confidence into clean / review / unmatched.
    6. Write three CSVs and print match-rate summary.
    """
    # ------------------------------------------------------------------ Load
    print("Loading CSR sample ...")
    csr = load_csr(CSR_PATH)
    print(f"  {len(csr):,} CSR firm-year observations.")

    print("Loading CCM ...")
    ccm = load_ccm(CCM_PATH)
    print(f"  {len(ccm):,} CCM firm-year observations (US only).")

    # ---------------------------------------------------- Pass 1: exact ticker
    print("\nPass 1: ticker + year exact match ...")
    p1 = match_by_ticker(csr, ccm)
    matched_p1   = p1[p1["match_method"] == "ticker_exact"].copy()
    matched_p1   = append_similarity_score(matched_p1)   # verify name overlap
    unmatched_p1 = p1[p1["match_method"].isna()][csr.columns].copy()
    print(f"  matched: {len(matched_p1):,}  unmatched: {len(unmatched_p1):,}")

    # ----------------------------------------- Pass 1b: base ticker (no class)
    # Many CSR reports carry only the primary ticker (e.g. GOOG) even when
    # Compustat lists a share-class variant (e.g. GOOG.A / GOOG.C).  Stripping
    # the class suffix and retrying recovers these without needing fuzzy matching.
    print("\nPass 1b: share-class-stripped ticker + year ...")
    ccm_base = ccm.drop_duplicates(subset=["tic_base", CCM_YEAR], keep="first")
    p1b = unmatched_p1.merge(
        ccm_base,
        left_on=["ticker", "year"],
        right_on=["tic_base", CCM_YEAR],
        how="left",
        indicator=True,
    )
    matched_p1b   = p1b[p1b["_merge"] == "both"].copy()
    matched_p1b["match_method"] = "ticker_base"
    matched_p1b   = append_similarity_score(matched_p1b)
    matched_p1b   = matched_p1b.drop(columns=["_merge"])
    unmatched_p1b = p1b[p1b["_merge"] == "left_only"][csr.columns].copy()
    print(f"  recovered: {len(matched_p1b):,}  still unmatched: {len(unmatched_p1b):,}")

    # ----------------------------------------------- Pass 2: fuzzy name match
    # Smaller firms often appear in CSR data with no ticker in the filename.
    # TF-IDF character n-gram similarity within each fiscal year is the most
    # robust fallback when no structured identifier is available.
    print("\nPass 2: TF-IDF fuzzy name match on residual ...")
    p2 = match_by_name(unmatched_p1b, ccm, floor=REVIEW_FLOOR)
    print(f"  candidate matches at score >= {REVIEW_FLOOR}: {len(p2):,}")

    # Re-attach CSR row data to the slim p2 result frame.
    if not p2.empty:
        matched_p2 = unmatched_p1b.merge(p2, on="csr_id", how="inner")
    else:
        matched_p2 = pd.DataFrame()

    # ---------------------------------- Assign confidence tiers and split
    # Pass 1 & 1b: ticker provides strong structural evidence; the name check
    # catches ticker-reuse edge cases (same ticker, different company across years).
    matched_p1["confidence"] = np.where(
        matched_p1["match_score"] >= TICKER_NAME_FLOOR, "high", "review"
    )
    if not matched_p1b.empty:
        matched_p1b["confidence"] = np.where(
            matched_p1b["match_score"] >= TICKER_NAME_FLOOR, "high", "review"
        )

    # Pass 2: no structural identifier — the name similarity score alone drives
    # confidence.  HIGH_CONF (0.92) is set conservatively because fuzzy matching
    # is more error-prone than ticker linkage.
    if not matched_p2.empty:
        matched_p2["confidence"] = np.where(
            matched_p2["match_score"] >= HIGH_CONF, "high", "review"
        )

    matched_all    = pd.concat([matched_p1, matched_p1b, matched_p2], ignore_index=True)
    matched_clean  = matched_all[matched_all["confidence"] == "high"].copy()
    matched_review = matched_all[matched_all["confidence"] == "review"].copy()

    matched_ids = set(matched_all["csr_id"])
    unmatched   = csr[~csr["csr_id"].isin(matched_ids)].copy()

    # --------------------------------------------------------- Write & summarise
    write_outputs(matched_clean, matched_review, unmatched, OUTDIR)
    print_summary(csr, matched_clean, matched_review, unmatched, OUTDIR)


if __name__ == "__main__":
    main()
