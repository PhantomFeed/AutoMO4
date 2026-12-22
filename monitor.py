import argparse
import json
import os
from exporter import MonitorServer, TARGET
from pathlib import Path
from dashboard import render
from sklearn.datasets import fetch_openml

os.environ.setdefault("DO_NOT_TRACK", "1")

import pandas as pd
from catboost import CatBoostClassifier
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.core.metric_types import SingleValueCalculation, SingleValueMetric
from evidently.metrics import F1Score, ValueDrift
from evidently.tests import gte, lt
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "data" / "credit-g.csv"
OUTPUT = ROOT / "artifacts"
SEED = 42
NUM = "duration credit_amount installment_commitment residence_since age existing_credits num_dependents".split()
CAT = ("checking_status credit_history purpose savings_status employment other_parties "
       "property_magnitude other_payment_plans housing job own_telephone foreign_worker").split()
FEATURES = NUM + CAT
PREDICTION = "prediction"
GROUPS = ["female", "male"]
DRIFT_P = 0.05
MAX_PARITY_GAP = 0.25


def selection_rates(frame):
    return frame.groupby("sex")[PREDICTION].mean().reindex(GROUPS)


class DemographicParityGap(SingleValueMetric):
    pass


class DemographicParityGapCalculation(SingleValueCalculation[DemographicParityGap]):
    def display_name(self):
        return "Demographic parity gap by sex"

    def calculate(self, context, current_data, reference_data):
        def measure(dataset):
            rates = selection_rates(dataset.as_dataframe())
            if rates.isna().any():
                raise ValueError("Both sex groups must be present in each monitoring batch")
            return self.result(float(abs(rates["male"] - rates["female"])))

        reference = measure(reference_data) if reference_data is not None else None
        return measure(current_data), reference


def load_data():
    if not DATASET.exists():
        DATASET.parent.mkdir(exist_ok=True)
        source = fetch_openml("credit-g", version=1, as_frame=True)
        source.frame.to_csv(DATASET, index=False)
    data = pd.read_csv(DATASET)
    data["sex"] = data["personal_status"].str.split().str[0]
    data[TARGET] = data[TARGET].map({"good": 1, "bad": 0})
    if len(data) != 1000 or not data.sex.isin(GROUPS).all() or data[TARGET].isna().any():
        raise ValueError("Unexpected credit-g data")
    return data[FEATURES + ["sex", TARGET]]


def predict(model, frame):
    return frame.assign(prediction=model.predict(frame[FEATURES]).astype(int))


def prepare_batches():
    data = load_data()
    train, holdout = train_test_split(
        data, test_size=0.5, stratify=data[TARGET], random_state=SEED
    )
    reference, current = train_test_split(
        holdout, test_size=0.5, stratify=holdout[TARGET], random_state=SEED
    )
    model = CatBoostClassifier(
        iterations=250, depth=4, learning_rate=0.06, random_seed=SEED,
        auto_class_weights="Balanced", cat_features=CAT,
        thread_count=2, verbose=False, allow_writing_files=False,
    )
    model.fit(train[FEATURES], train[TARGET])

    shifted = current.copy()
    shifted["age"] += 5
    # Subsample good cases without changing ground truth or duplicating rows.
    classes = pd.concat([
        current.loc[current[TARGET].eq(0)],
        current.loc[current[TARGET].eq(1)].sample(frac=0.2, random_state=SEED),
    ])
    combined = predict(model, shifted.loc[classes.index])
    incident = combined.copy()
    # Synthetic post-processing fault, used only to test monitoring.
    incident.loc[incident["sex"].eq("female"), PREDICTION] = 0
    return predict(model, reference), {
        "normal": predict(model, current), "age_shift": predict(model, shifted),
        "class_shift": predict(model, classes), "combined": combined, "incident": incident,
    }


def evaluate(reference, batches):
    OUTPUT.mkdir(exist_ok=True)
    definition = DataDefinition(
        numerical_columns=NUM,
        categorical_columns=CAT + ["sex", TARGET, PREDICTION],
        classification=[BinaryClassification(
            target=TARGET, prediction_labels=PREDICTION, pos_label=1
        )],
    )
    age = ValueDrift(column="age", method="ks", threshold=DRIFT_P, tests=[gte(DRIFT_P)])
    target = ValueDrift(column=TARGET, method="chisquare", threshold=DRIFT_P, tests=[gte(DRIFT_P)])
    parity = DemographicParityGap(tests=[lt(MAX_PARITY_GAP)])
    f1 = F1Score()
    reference_dataset = Dataset.from_pandas(reference.reset_index(drop=True), data_definition=definition)
    summary = {}
    for name, batch in batches.items():
        current = Dataset.from_pandas(batch.reset_index(drop=True), data_definition=definition)
        snapshot = Report([age, target, parity, f1]).run(current, reference_dataset, name=name)
        snapshot.save_html(str(OUTPUT / f"{name}.html"))
        snapshot.save_json(str(OUTPUT / f"{name}.json"))
        summary[name] = {
            "rows": len(batch),
            "mean_age": float(batch.age.mean()),
            "positive_target_share": float(batch[TARGET].mean()),
            "age_ks_p": snapshot.context.get_metric_result(age).value,
            "target_chi_square_p": snapshot.context.get_metric_result(target).value,
            "selection_rate": selection_rates(batch).to_dict(),
            "group_sizes": batch["sex"].value_counts().to_dict(),
            "demographic_parity_gap": snapshot.context.get_metric_result(parity).value,
            "f1": snapshot.context.get_metric_result(f1).value,
        }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    render(OUTPUT, summary)
    return summary




def main():
    parser = argparse.ArgumentParser(description="Evidently and Prometheus monitoring demo")
    parser.add_argument("--reports-only", action="store_true")
    args = parser.parse_args()
    summary = evaluate(*prepare_batches())
    print(json.dumps(summary, indent=2), flush=True)
    if not args.reports_only:
        with MonitorServer(("127.0.0.1", 8001), summary) as server:
            print("Metrics available at http://127.0.0.1:8001/metrics", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
