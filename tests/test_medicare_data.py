import pandas as pd

from evaluate_model import later_split
from make_sample_data import make_claims
from medicare_data import label_providers


def test_labels_use_reason_and_time_of_exclusion():
    npi = pd.Series(["1", "2", "3", "4", "5"])
    leie = pd.DataFrame({
        "NPI": ["1", "2", "3", "4"],
        "EXCLTYPE": ["1128a1", "1128b4 ", "1128a3", "1128b7"],
        "EXCLDATE": ["20170101", "20180101", "20160601", "20220101"],
    })
    labels = label_providers(npi, leie, 2016)
    assert labels[0] == 1 and labels[4] == 0
    assert labels[1:4].isna().all()  # licence action, too early, too late


def test_later_split_drops_providers_seen_in_training():
    first = make_claims(300, fraud_rate=0.1)
    later = make_claims(400, fraud_rate=0.1, seed=1)
    split = later_split(first, later)
    assert (split["Set"] == "test").sum() == 100
    assert not split.loc[split["Set"] == "test", "Patient ID"].isin(first["Patient ID"]).any()
