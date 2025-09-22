# -*- coding: utf-8 -*-
"""
Anti-Corruption Detection Toolkit
---------------------------------
Unsupervised anomaly detection + rule-based risk scoring to flag potential
corruption-prone contexts from three inputs:

  1) Corruption Risk Forecast.csv
  2) Transparency Index.csv
  3) Public Integrity Index.csv

The script attempts to merge on Country/Year (case-insensitive, tolerant to variants),
engineers features, and applies IsolationForest to flag anomalies. It also creates
a composite Anti-Corruption Effectiveness Score (ACES).
"""

import argparse
import sys
import os
from typing import List, Optional, Dict, Tuple

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

def _norm_colnames(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    return df

def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        lc = cand.lower()
        if lc in cols_lower:
            return cols_lower[lc]
    for c in df.columns:
        lc = c.lower()
        for cand in candidates:
            if cand.lower() in lc:
                return c
    return None

def _coerce_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def load_and_prepare(risk_path: str, transparency_path: str, integrity_path: str) -> Tuple[pd.DataFrame, Dict[str, str]]:
    risk = _norm_colnames(pd.read_csv(risk_path))
    trans = _norm_colnames(pd.read_csv(transparency_path))
    integ = _norm_colnames(pd.read_csv(integrity_path))

    country_candidates = ["Country", "Nation", "State", "Country Name", "Entity"]
    year_candidates = ["Year", "Date", "Fiscal Year", "FY", "Period"]

    risk_country = _find_col(risk, country_candidates) or "Country"
    risk_year = _find_col(risk, year_candidates) or "Year"
    trans_country = _find_col(trans, country_candidates) or "Country"
    trans_year = _find_col(trans, year_candidates) or "Year"
    integ_country = _find_col(integ, country_candidates) or "Country"
    integ_year = _find_col(integ, year_candidates) or "Year"

    risk_val = _find_col(risk, ["Corruption Risk", "Risk", "Forecast", "Corruption Index"])
    trans_val = _find_col(trans, ["Transparency", "Transparency Index", "Openness"])
    integ_val = _find_col(integ, ["Integrity", "Integrity Index", "Public Integrity"])

    risk_small = risk[[risk_country, risk_year, risk_val]].rename(columns={
        risk_country: "Country", risk_year: "Year", risk_val: "CorruptionRisk"})
    trans_small = trans[[trans_country, trans_year, trans_val]].rename(columns={
        trans_country: "Country", trans_year: "Year", trans_val: "TransparencyIndex"})
    integ_small = integ[[integ_country, integ_year, integ_val]].rename(columns={
        integ_country: "Country", integ_year: "Year", integ_val: "PublicIntegrityIndex"})

    risk_small = _coerce_numeric(risk_small, ["Year", "CorruptionRisk"])
    trans_small = _coerce_numeric(trans_small, ["Year", "TransparencyIndex"])
    integ_small = _coerce_numeric(integ_small, ["Year", "PublicIntegrityIndex"])

    df = risk_small.merge(trans_small, on=["Country", "Year"], how="outer") \
                   .merge(integ_small, on=["Country", "Year"], how="outer")

    df = df.dropna(subset=["CorruptionRisk", "TransparencyIndex", "PublicIntegrityIndex"], how="all")
    df["Country"] = df["Country"].astype(str).str.strip()
    return df, {"risk_col": risk_val, "trans_col": trans_val, "integ_col": integ_val}

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    def minmax(s: pd.Series) -> pd.Series:
        if s.notna().sum() < 2:
            return pd.Series(np.nan, index=s.index)
        lo, hi = s.min(), s.max()
        if hi == lo:
            return pd.Series(np.nan, index=s.index)
        return (s - lo) / (hi - lo)
    df["RiskNorm"] = minmax(df["CorruptionRisk"])
    df["TranspNorm"] = minmax(df["TransparencyIndex"])
    df["IntegrityNorm"] = minmax(df["PublicIntegrityIndex"])
    df["ACES"] = (0.4 * df["TranspNorm"].fillna(df["TranspNorm"].median())) + \
                 (0.4 * df["IntegrityNorm"].fillna(df["IntegrityNorm"].median())) + \
                 (0.2 * (1 - df["RiskNorm"].fillna(df["RiskNorm"].median())))
    def categorize(row):
        if pd.isna(row["ACES"]): return "Unknown"
        if row["ACES"] >= 0.7: return "Low Corruption Risk"
        if row["ACES"] >= 0.45: return "Moderate Risk"
        return "High Corruption Risk"
    df["RuleCategory"] = df.apply(categorize, axis=1)
    return df

def isolation_forest_flags(df: pd.DataFrame, contamination: float = 0.1) -> pd.DataFrame:
    features = df[["RiskNorm", "TranspNorm", "IntegrityNorm"]].fillna(0)
    scaler = StandardScaler()
    X = scaler.fit_transform(features.values)
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=42)
    iso.fit(X)
    df["AnomalyScore"] = iso.decision_function(X)
    df["AnomalyFlag"] = np.where(iso.predict(X) == -1, 1, 0)
    return df

def make_recommendations(row: pd.Series) -> str:
    if row.get("AnomalyFlag", 0) == 1 or (row.get("ACES", 1.0) < 0.45):
        return "Prioritize anti-corruption controls, audits, and transparency."
    elif row.get("ACES", 0) >= 0.7:
        return "Maintain strong programs; share best practices."
    else:
        return "Improve reporting, training, and due diligence."

def run_pipeline(risk_path, transparency_path, integrity_path, out_path):
    df, meta = load_and_prepare(risk_path, transparency_path, integrity_path)
    df = engineer_features(df)
    df = isolation_forest_flags(df)
    df["Recommendation"] = df.apply(make_recommendations, axis=1)
    df.to_csv(out_path, index=False)
    return df

if __name__ == "__main__":
    out = "/mnt/data/anti_corruption_flags.csv"
    df = run_pipeline("/mnt/data/Corruption Risk Forecast.csv",
                      "/mnt/data/Transparency Index.csv",
                      "/mnt/data/Public Integrity Index.csv",
                      out)
    print(f"Results saved to {out}")
    print(df.head())
