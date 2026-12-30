import pandas as pd
import pytest

from evaluate_model import claim_groups, cross_validation_splits, date_split
from make_sample_data import make_claims
from restore_amounts import restore_amounts
from TabNet_Model import FeatureEncoder


def test_each_claim_is_tested_once_and_duplicates_stay_together():
    claims = make_claims(400, fraud_rate=0.1)
    claims = pd.concat([claims, claims.iloc[:50]], ignore_index=True)
    tested = pd.Series(0, index=claims.index)
    for _, split in cross_validation_splits(claims, folds=4, repeats=1):
        tested += (split["Set"] == "test").astype(int)
        assert split.groupby(claim_groups(claims))["Set"].nunique().max() == 1
        assert set(split["Set"]) == {"train", "valid", "test"}
    assert (tested == 1).all()


def test_date_split_tests_on_later_claims():
    split = date_split(make_claims(400, fraud_rate=0.1))
    dates = pd.to_datetime(split["DATE OF ENCOUNTER"])
    assert dates[split["Set"] != "test"].max() < dates[split["Set"] == "test"].min()


def test_encoder_learns_from_training_rows_only():
    df = pd.DataFrame({
        "DIAGNOSIS": ["A", "B", "C"], "Amount Billed": [10.0, 20.0, None],
        "DATE OF ENCOUNTER": ["2024-01-02", "2024-01-03", "2024-01-01"], "FRAUD_TYPE": [0, 1, 0],
    })
    encoder = FeatureEncoder("FRAUD_TYPE", [])
    out = encoder.fit_transform(df, pd.Index([0, 1]))
    assert out["DIAGNOSIS"].tolist() == [1, 2, 0]
    assert encoder.categorical_dims == {"DIAGNOSIS": 3}
    assert out["Amount Billed"].tolist() == [10, 20, 15]
    assert out["DATE OF ENCOUNTER"].tolist() == [0, 1, -1]


def test_restore_amounts():
    cleaned = pd.DataFrame({"Amount Billed": [5.0, 0.0, 660.0]})
    raw = pd.DataFrame({" AMOUNT  ": [" 9,100.00 ", " 660.00 "]})
    assert restore_amounts(cleaned, raw)["Amount Billed"].tolist() == [5, 9100, 660]
    with pytest.raises(ValueError, match="line up"):
        restore_amounts(cleaned, pd.DataFrame({"AMOUNT": ["1", "2"]}))
