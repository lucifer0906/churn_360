import numpy as np
import pandas as pd
from src.train.study import capacity, policy
from src.train.train import build_preprocessor


def test_review_capacity_and_cost():
    y = np.array([1] * 100 + [0] * 300)
    result = capacity(y, y.astype(float))
    assert result[2]["hits"] == 100
    assert result[2]["lift"] == 4
    assert policy(y, 1 - y, 0.5)["illustrative_cost"] == 600


def test_only_training_rows_set_imputation():
    train = pd.DataFrame({"TotalCharges": [20.0, 40.0, np.nan]})
    prep = build_preprocessor(train).fit(train)
    assert prep.named_transformers_["numeric"].named_steps["imputer"].statistics_[0] == 30
    a = prep.transform(pd.DataFrame({"TotalCharges": [np.nan]}))
    b = prep.transform(pd.DataFrame({"TotalCharges": [np.nan, 10000.0]}))
    np.testing.assert_allclose(a[0], b[0])
