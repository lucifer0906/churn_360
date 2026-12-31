"""Independent model study. Keep the serving registry unchanged."""

import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.api.explain import create_probability_explainer
from src.config import PROJECT_ROOT
from src.data.load_and_clean import load_clean_featured_data, split_features_target
from src.train.train import build_models, build_preprocessor

DEST = PROJECT_ROOT / "reports" / "study"
SEED = 731
CAPACITIES = (25, 50, 100, 200, 400)


def scores(y, p):
    return {
        "roc_auc": roc_auc_score(y, p),
        "average_precision": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "mean_score": p.mean(),
    }


def capacity(y, p):
    order = np.argsort(-p, kind="stable")
    rows = []
    for k in CAPACITIES:
        hits = int(y[order[:k]].sum())
        rows.append(
            dict(
                reviews=k,
                hits=hits,
                precision=hits / k,
                recall=hits / y.sum(),
                random_expected=k * y.mean(),
                lift=hits / k / y.mean(),
            )
        )
    return rows


def policy(y, p, t):
    flag = p >= t
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    return dict(
        threshold=t,
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        f1=f1_score(y, flag),
        precision=precision_score(y, flag, zero_division=0),
        recall=recall_score(y, flag),
        illustrative_cost=int(fp + 3 * fn),
    )


def save(name, rows):
    pd.DataFrame(rows).to_csv(DEST / f"{name}.csv", index=False, float_format="%.8g")


def global_explanation(model, train, test):
    explainer = create_probability_explainer(model, train.sample(50, random_state=SEED))
    values = []
    for i in test.sample(80, random_state=SEED).index:
        _, items = explainer.explain(test.loc[[i]])
        values.append({item.feature: abs(item.shap_value) for item in items})
    return (
        pd.DataFrame(values)
        .mean()
        .sort_values(ascending=False)
        .rename("mean_absolute_contribution")
        .rename_axis("feature")
        .reset_index()
    )


def clusters(x, y):
    cols = ["tenure", "MonthlyCharges"]
    z = StandardScaler().fit_transform(x[cols])
    models = [KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(z) for k in range(2, 6)]
    diagnostics = [
        {
            "k": m.n_clusters,
            "silhouette": silhouette_score(z, m.labels_, sample_size=1500, random_state=SEED),
        }
        for m in models
    ]
    save("cluster_selection", diagnostics)
    labels = models[np.argmax([r["silhouette"] for r in diagnostics])].labels_
    save(
        "clusters",
        x[cols]
        .assign(cluster=labels, churned=y)
        .groupby("cluster")
        .agg(
            customers=("churned", "size"),
            months=("tenure", "mean"),
            bill=("MonthlyCharges", "mean"),
            churn_share=("churned", "mean"),
        )
        .reset_index(),
    )


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    x, y = split_features_target(load_clean_featured_data())
    X, T, Y, H = train_test_split(x, y, test_size=0.2, stratify=y, random_state=SEED)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, Y))
    pipe = Pipeline(
        [("preprocessor", build_preprocessor(X)), ("model", build_models()["Logistic Regression"])]
    )
    candidates = {"balanced": pipe}
    for c in (0.01, 0.1, 1, 10):
        candidates[f"unweighted C={c}"] = clone(pipe).set_params(
            model__class_weight=None, model__C=c
        )
    candidates["sigmoid"] = CalibratedClassifierCV(clone(pipe), method="sigmoid", cv=3)
    rows = []
    predictions = {}

    def oof(model, features):
        p = np.empty(len(Y))
        for i, j in folds:
            p[j] = (
                clone(model).fit(features.iloc[i], Y.iloc[i]).predict_proba(features.iloc[j])[:, 1]
            )
        return p

    for name, model in candidates.items():
        p = oof(model, X)
        predictions[name] = p
        rows.append({"variant": name, **scores(Y, p)})
    save("validation", rows)
    # Constrain deployment candidates to native pipelines compatible with local SHAP.
    choice = min((row for row in rows if row["variant"] != "sigmoid"), key=lambda r: r["brier"])[
        "variant"
    ]
    reduced = X.drop(columns=["MonthlyChargesPerTenure", "TenureGroup"])
    no_derived = clone(candidates[choice]).set_params(preprocessor=build_preprocessor(reduced))
    save(
        "ablation",
        [
            {"features": "original 19", **scores(Y, oof(no_derived, reduced))},
            {"features": "with derived", **scores(Y, predictions[choice])},
        ],
    )
    thresholds = [policy(Y.to_numpy(), predictions[choice], n / 100) for n in range(5, 96)]
    save("thresholds", thresholds)
    threshold = min(thresholds, key=lambda row: row["illustrative_cost"])["threshold"]
    best = clone(candidates[choice]).fit(X, Y)
    p = best.predict_proba(T)[:, 1]
    actual = H.to_numpy()
    rng = np.random.default_rng(SEED)
    auc = []
    for idx in rng.integers(0, len(actual), (500, len(actual))):
        auc.append(roc_auc_score(actual[idx], p[idx]))
    subset = H[T.Contract.eq("Month-to-month") & T.tenure.le(12)]
    result = dict(
        variant=choice,
        split_seed=SEED,
        training=len(Y),
        test=len(H),
        churners=int(H.sum()),
        **scores(actual, p),
        auc_interval=np.quantile(auc, [0.025, 0.975]).tolist(),
        rule_pool=len(subset),
        rule_precision=subset.mean(),
        **policy(actual, p, threshold),
    )
    (DEST / "evaluation.json").write_text(json.dumps(result, indent=2))
    save("capacity", capacity(actual, p))
    bins = pd.cut(p, np.linspace(0, 1, 11), include_lowest=True)
    save(
        "calibration",
        pd.DataFrame({"bin": bins, "predicted": p, "observed": actual})
        .groupby("bin", observed=True)
        .agg(
            customers=("predicted", "size"), score=("predicted", "mean"), rate=("observed", "mean")
        )
        .reset_index(),
    )
    slices = []
    for key in ("gender", "SeniorCitizen"):
        for group, idx in T.groupby(key).indices.items():
            stats = policy(actual[idx], p[idx], threshold)
            slices.append(
                dict(
                    attribute=key,
                    group=group,
                    n=len(idx),
                    false_positive_rate=stats["fp"] / (stats["fp"] + stats["tn"]),
                    **stats,
                )
            )
    save("subgroups", slices)
    clusters(x, y)
    save("global_shap", global_explanation(best, X, T))
    print(result)


if __name__ == "__main__":
    main()
