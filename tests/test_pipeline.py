import json

import numpy as np
import pandas as pd
import pytest

from Fruad_Detection_Pipeline import BlockchainFraudPipeline
from make_sample_data import make_claims
from Simualated_Blockchain import FraudBlockchain
from TabDDPM_Synthetic_Data_Generator import SyntheticGenerator
from TabNet_Model import DataSplitter, FraudPipeline, clean_claims

FAST = {"epochs": 3, "n_layers": 1, "hidden_units": 16}


@pytest.fixture(scope="module")
def claims_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "claims.csv"
    make_claims(600).to_csv(path, index=False)
    return str(path)


@pytest.fixture(scope="module")
def finished(claims_csv):
    pipeline = BlockchainFraudPipeline(claims_csv, generator_params=FAST)
    pipeline.run(n_explain=3)
    return pipeline


def test_pipeline_logs_explained_predictions(finished):
    assert len(finished.chain) == 3
    assert finished.chain.is_chain_valid()
    assert 0 <= finished.test_auc <= 1
    for i in range(3):
        block = finished.chain.get_block(i)
        assert block.shap.available and block.lime.available
        assert "Patient ID" not in block.prediction.input_values


def test_chain_survives_reload_and_detects_edits(finished, tmp_path):
    path = tmp_path / "chain.json"
    finished.chain.save(str(path))
    assert FraudBlockchain.load(str(path)).is_chain_valid()

    data = json.loads(path.read_text())
    data["chain"][1]["prediction"]["predicted_label"] = "edited"
    path.write_text(json.dumps(data))
    assert not FraudBlockchain.load(str(path)).is_chain_valid()


def test_synthetic_rows_only_enter_training(claims_csv):
    df = clean_claims(pd.read_csv(claims_csv), "FRAUD_TYPE")
    df = DataSplitter("FRAUD_TYPE").split(df)
    out = BlockchainFraudPipeline(claims_csv, generator_params=FAST)._augment_training_split(df)

    pd.testing.assert_frame_equal(out.iloc[: len(df)], df, check_dtype=False)
    added = out.iloc[len(df):]
    assert (added["Set"] == "train").all() and (added["FRAUD_TYPE"] == 1).all()
    assert out.loc[out["Set"] == "train", "FRAUD_TYPE"].mean() == 0.5


def test_generator_uses_its_settings_and_matches_real_precision():
    claims = make_claims(300)
    generator = SyntheticGenerator(lr=0.005, weight_decay=0.01, batch_size=64, **FAST).fit(claims)
    assert generator._model.lr == 0.005
    assert generator._model.weight_decay == 0.01
    assert generator._model.batch_size == 64
    assert generator._model.model_params["n_units_hidden"] == 16

    first, second = generator.generate(40), generator.generate(40)
    assert not first.equals(second)
    assert (first[["AGE", "Amount Billed"]] % 1 == 0).all().all()


def test_text_labels_become_binary():
    raw = pd.DataFrame({"FRAUD_TYPE": ["No Fraud", "Phantom Billing", None], "GENDER": ["f", "MF", "M"]})
    cleaned = clean_claims(raw, "FRAUD_TYPE")
    assert cleaned["FRAUD_TYPE"].tolist() == [0, 1]
    assert cleaned["GENDER"].tolist() == ["F", "Unknown"]


def test_standalone_model_script_runs(claims_csv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    FraudPipeline(claims_csv).run()


def test_generator_keeps_exact_real_values():
    claims = make_claims(200)
    claims["AGE"] = 45.22848664688427
    synthetic = SyntheticGenerator(**FAST).fit(claims).generate(20)
    assert (synthetic["AGE"] == 45.22848664688427).all()


def test_sampling_stays_in_range_with_many_categories():
    # 250 diagnoses used to push almost every number to the lowest or highest value
    claims = make_claims(300)
    generator = SyntheticGenerator(epochs=300, n_layers=2, hidden_units=64).fit(claims)
    ages = generator.generate(300)["AGE"]
    assert ages.isin([claims["AGE"].min(), claims["AGE"].max()]).mean() < 0.2
