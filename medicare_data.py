"""
Build a provider fraud dataset from two US government sources.

Billing: CMS "Medicare Physician & Other Practitioners - by Provider", one file
a year (https://data.cms.gov).
Labels: the OIG List of Excluded Individuals/Entities, LEIE (https://oig.hhs.gov).

FRAUD_TYPE is 1 when a provider who billed in year Y was excluded in the five
years after Y for one of these reasons:
    1128a1  conviction for a crime related to a federal or state health program
    1128a3  felony conviction for health care fraud
    1128b7  fraud, kickbacks and other prohibited activities
Providers on the list for any other reason, or excluded at any other time, are
left out, because neither label would be right for them.

Everyone else is 0, which means "not excluded", not "proven honest".
"""

import argparse

import numpy as np
import pandas as pd

FRAUD_EXCLUSIONS = {"1128a1", "1128a3", "1128b7"}
LABEL_YEARS = 5
# CMS blanks patient counts from 1 to 10 for privacy; 5 is a middle value.
SUPPRESSED_COUNT = 5


def label_providers(npi: pd.Series, leie: pd.DataFrame, year: int) -> pd.Series:
    """Return 1 (fraud), 0 (not on the list) or NaN (leave out) for each provider."""
    listed = leie[leie["NPI"].isin(npi)]
    after = listed["EXCLDATE"].between(f"{year + 1}0101", f"{year + LABEL_YEARS}1231")
    fraud = listed[after & listed["EXCLTYPE"].str.strip().isin(FRAUD_EXCLUSIONS)]["NPI"]
    labels = pd.Series(0.0, index=npi.index)
    labels[npi.isin(listed["NPI"])] = np.nan
    labels[npi.isin(fraud)] = 1.0
    return labels


def build_features(cms: pd.DataFrame) -> pd.DataFrame:
    """Billing features only: no names, addresses or patient race counts."""
    patients = cms["Tot_Benes"]

    def share(column: str) -> pd.Series:
        return (cms[column].fillna(SUPPRESSED_COUNT) / patients).clip(0, 1)

    def log(values: pd.Series) -> pd.Series:
        return np.log1p(values.clip(lower=0))

    features = pd.DataFrame({
        "NPI": cms["Rndrng_NPI"],
        "PROVIDER_TYPE": cms["Rndrng_Prvdr_Type"].fillna("Unknown"),
        "STATE": cms["Rndrng_Prvdr_State_Abrvtn"].fillna("Unknown"),
        "ENTITY": cms["Rndrng_Prvdr_Ent_Cd"].fillna("Unknown"),
        "LOG_PROCEDURE_CODES": log(cms["Tot_HCPCS_Cds"]),
        "LOG_PATIENTS": log(patients),
        "LOG_SERVICES": log(cms["Tot_Srvcs"]),
        "LOG_CHARGED": log(cms["Tot_Sbmtd_Chrg"]),
        "LOG_PAID": log(cms["Tot_Mdcr_Pymt_Amt"]),
        "LOG_SERVICES_PER_PATIENT": log(cms["Tot_Srvcs"] / patients),
        "LOG_PAID_PER_PATIENT": log(cms["Tot_Mdcr_Pymt_Amt"] / patients),
        "LOG_CHARGE_TO_ALLOWED": log(cms["Tot_Sbmtd_Chrg"] / cms["Tot_Mdcr_Alowd_Amt"].replace(0, np.nan)),
        "DRUG_SHARE": (cms["Drug_Mdcr_Pymt_Amt"] / cms["Tot_Mdcr_Pymt_Amt"].replace(0, np.nan)).clip(0, 1),
        "PATIENT_AGE": cms["Bene_Avg_Age"],
        "PATIENT_RISK": cms["Bene_Avg_Risk_Scre"],
        "UNDER_65_SHARE": share("Bene_Age_LT_65_Cnt"),
        "MEDICAID_SHARE": share("Bene_Dual_Cnt"),
    })
    numbers = features.select_dtypes("number").columns
    features[numbers] = features[numbers].fillna(0).round(2)
    return features


def build_year(cms: pd.DataFrame, leie: pd.DataFrame, year: int) -> pd.DataFrame:
    data = build_features(cms)
    data["FRAUD_TYPE"] = label_providers(data["NPI"], leie, year)
    data = data.dropna(subset=["FRAUD_TYPE"]).reset_index(drop=True)
    data["FRAUD_TYPE"] = data["FRAUD_TYPE"].astype(int)
    return data


def sample_honest(data: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Keep every fraud case and *n* random other providers, in shuffled order."""
    fraud = data["FRAUD_TYPE"] == 1
    kept = pd.concat([data[fraud], data[~fraud].sample(min(n, (~fraud).sum()), random_state=seed)])
    return kept.sample(frac=1, random_state=seed).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cms_csv")
    parser.add_argument("leie_csv")
    parser.add_argument("year", type=int, help="year of the billing file")
    parser.add_argument("output_csv")
    parser.add_argument("--sample", type=int, help="keep only this many non-fraud providers")
    args = parser.parse_args()

    cms = pd.read_csv(args.cms_csv, dtype={"Rndrng_NPI": str}, encoding="latin-1", low_memory=False)
    leie = pd.read_csv(args.leie_csv, dtype=str, encoding="latin-1")
    data = build_year(cms, leie, args.year)
    if args.sample:
        data = sample_honest(data, args.sample)
    data.to_csv(args.output_csv, index=False)
    print(f"{args.year}: {len(data):,} providers, {data['FRAUD_TYPE'].sum()} later excluded for fraud")


if __name__ == "__main__":
    main()
