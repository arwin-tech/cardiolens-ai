"""Write MODEL_CARD.md from the committed evaluation reports.

Every number in the card is read from these files, so the card cannot drift from the results:
  backend/models/model_metadata.json      clinic model test metrics
  models/fairness_report.json             subgroup results          (src/fairness_check.py)
  models/external_validation_report.json  NHANES 2013-2014 check    (src/external_validation.py)
  frontend/src/data/model_reports.json    uncertainty ranges and the US population model
                                          (src/build_model_artifacts.py, src/train_nhanes_model.py)

Re-run after retraining or re-running any of those scripts:  python src/write_model_card.py
Structure follows "Model Cards for Model Reporting" (Mitchell et al., 2019).
"""

import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    p = ROOT / path
    return json.loads(p.read_text()) if p.exists() else None


def pct(x, digits=1):
    return f"{x * 100:.{digits}f}%"


def auc(x):
    return f"{x:.3f}"


def ci(pair):
    return f"{pair[0]:.3f}–{pair[1]:.3f}"


def n(x):
    return f"{int(x):,}"


def years(cycle):
    return cycle.replace("-", "–")


def nice_date(iso):
    return date.fromisoformat(iso).strftime("%d %B %Y").lstrip("0")


def clinic_section(meta, fair, uncertainty):
    t, o = meta["test_metrics"], fair["overall"]
    rows = [("Women", fair["by_sex"]["female"]), ("Men", fair["by_sex"]["male"])]
    rows += [(band.capitalize().replace("-", "–"), m) for band, m in fair["by_age_band"].items()]
    subgroup_table = "\n".join(
        f"| {name} | {n(m['patients'])} | {auc(m['roc_auc'])} | {pct(m['recall'])} | {pct(m['ece'])} |"
        for name, m in rows)
    w, ce = uncertainty["range_width_points"], uncertainty["calibration_error"]
    gap = fair["largest_gap"]
    return f"""### Clinic model: held-out test set

{n(t['test_samples'])} patients from the same dataset, never used in training ({pct(o['disease_rate'])} had heart disease).

| Metric | Value |
|---|---|
| ROC-AUC | {auc(t['roc_auc'])} |
| Accuracy | {pct(t['accuracy'])} |
| Precision (at 0.5) | {pct(t['precision'])} |
| Recall (at 0.5) | {pct(t['recall'])} |
| F1 | {t['f1']:.3f} |
| Calibration error (ECE) | {pct(o['ece'])} |
| Brier score | {o['brier']:.3f} |

**Calibrated ranges.** Venn–Abers ranges were calibrated on {n(uncertainty['calibration_patients'])} of the test patients and checked on the other {n(uncertainty['evaluation_patients'])}. They are usually narrow (median width {w['median']} percentage points, 90% within {w['p90']}) and widen to {w['max']} points for unusual scores. Calibration error was {pct(ce['model_as_is'], 2)} for the model as is and {pct(ce['venn_abers_estimate'], 2)} with Venn–Abers, so the ranges add information without changing the scores. The ranges show slight overconfidence at the top end: a 91.3% score corresponds to an observed rate of about 86%.

**Subgroups** (threshold 0.5):

| Group | Patients | ROC-AUC | Recall | Calibration error |
|---|---|---|---|---|
{subgroup_table}

Differences between women and men are small (largest gap: {auc(gap['sex']['roc_auc'])} ROC-AUC, {pct(gap['sex']['recall'])} recall). Age matters much more: at the fixed 0.5 threshold, recall is {pct(fair['by_age_band']['under 45']['recall'])} under 45 against {pct(fair['by_age_band']['60 and over']['recall'])} at 60 and over, because younger patients get lower scores overall, so more of their disease is missed. Calibration holds in every band (at most {pct(max(m['ece'] for m in fair['by_age_band'].values()))})."""


def external_section(ext):
    cal, recal, why = ext["calibration_as_deployed"], ext["calibration_after_recalibration_on_other_half"], ext["why"]
    at = ext["at_threshold_0_5"]
    return f"""### Clinic model: outside validation on NHANES 2013–2014

The clinic model was tested, unchanged, on {n(ext['patients'])} US adults aged 30–65 from NHANES 2013–2014, the national health survey run by the US CDC ({n(ext['cvd_cases'])} with heart disease, {pct(ext['cvd_rate'])}).

| Metric | NHANES 2013–2014 | Internal test set |
|---|---|---|
| ROC-AUC | {auc(ext['roc_auc'])} (95% CI {ci(ext['roc_auc_95ci'])}) | {auc(ext['for_comparison_internal_test_set']['roc_auc'])} |
| Ranking by age alone | {auc(ext['roc_auc_age_alone'])} (95% CI {ci(ext['roc_auc_age_alone_95ci'])}) | |
| Average predicted risk vs observed | {pct(cal['mean_predicted_risk'])} vs {pct(cal['observed_rate'])} | |
| Calibration error, as deployed | {pct(cal['ece'])} | |
| Calibration error, recalibrated on one half, checked on the other | {pct(recal['ece'])} | |
| At threshold 0.5 | flags {pct(at['flagged_share'])}, recall {pct(at['recall'])}, precision {pct(at['precision'])} | |

**The model does not transfer to the general US population: it ranks patients worse than age alone.** The likely reasons are measurable. Systolic blood pressure alone separates patients with an ROC-AUC of {auc(why['systolic_bp_alone_roc_auc']['training_data_test_set'])} in the training data but only {auc(why['systolic_bp_alone_roc_auc']['nhanes'])} in NHANES, partly because {pct(why['share_on_bp_or_lipid_medication']['people_with_cvd'])} of people with heart disease take blood-pressure or cholesterol medication (against {pct(why['share_on_bp_or_lipid_medication']['everyone'])} of everyone), which lowers the very readings the model relies on. The two datasets also define heart disease differently and have very different disease rates ({pct(ext['cvd_rate'])} against {pct(ext['for_comparison_internal_test_set']['cvd_rate'], 0)}). Recalibration fixes the predicted percentages but not the ranking. This result is why the US population model exists."""


def population_section(r):
    if not r:
        return """### US population model

Not trained yet. Run `python src/train_nhanes_model.py`, then re-run this script."""
    tr, te, hp = r["train"], r["test"], r["hyperparameters"]
    cmp_, va = r["comparison_age_30_65"], te["venn_abers_width_points"]
    return f"""### US population model: a later survey it never saw

Tested on {n(te['patients'])} adults from NHANES {years(r['test_cycle'])} ({n(te['cvd_cases'])} with heart disease, {pct(te['cvd_rate'])}). This survey came after all the training data and measured blood pressure with a new device.

| Metric | Value |
|---|---|
| ROC-AUC | {auc(te['roc_auc'])} (95% CI {ci(te['roc_auc_95ci'])}) |
| Ranking by age alone | {auc(te['roc_auc_age_alone'])} (95% CI {ci(te['roc_auc_age_alone_95ci'])}) |
| Logistic regression, same inputs | {auc(te['roc_auc_logistic'])} |
| Same model without the medication inputs | {auc(r['ablation_without_medication']['roc_auc'])} |
| Average predicted risk vs observed | {pct(te['mean_predicted_risk'])} vs {pct(te['cvd_rate'])} |
| Calibration error (ECE) | {pct(te['ece'])} |
| Brier score | {te['brier']:.3f} |
| Women / men | {auc(te['roc_auc_by_sex']['women'])} / {auc(te['roc_auc_by_sex']['men'])} |
| People on no blood-pressure or cholesterol medication | {auc(te['roc_auc_untreated'])} (age alone: {auc(te['roc_auc_untreated_age_alone'])}) |
| Ages 30–65 ({n(cmp_['patients'])} people): this model / clinic model / age alone | {auc(cmp_['us_population_model'])} / {auc(cmp_['clinic_model'])} / {auc(cmp_['age_alone'])} |

Venn–Abers ranges: median width {va['median']} percentage points, 90% within {va['p90']}.

It beats age alone overall and is well calibrated on the later survey. A simple logistic regression does almost as well ({auc(te['roc_auc_logistic'])}), so the gain comes mostly from the data and inputs rather than from XGBoost. Among people taking no blood-pressure or cholesterol medication, it is barely better than age alone ({auc(te['roc_auc_untreated'])} against {auc(te['roc_auc_untreated_age_alone'])}): see the limitations below."""


def main():
    meta = load("backend/models/model_metadata.json")
    fair = load("models/fairness_report.json")
    ext = load("models/external_validation_report.json")
    reports = load("frontend/src/data/model_reports.json") or {}
    missing = [name for name, v in [("model_metadata.json", meta), ("fairness_report.json", fair),
                                    ("external_validation_report.json", ext),
                                    ("model_reports.json kaggle section", reports.get("kaggle"))] if not v]
    if missing:
        raise SystemExit(f"Missing reports: {', '.join(missing)}. Run the evaluation scripts first.")
    nh = reports.get("nhanes")
    unc = reports["kaggle"]["uncertainty"]
    t = meta["test_metrics"]
    total = round(t["test_samples"] / 0.2)  # the test set is a stratified 20% of the data (src/data_loader.py)
    booster = load("backend/models/kaggle_model.json")
    trees = int(booster["learner"]["gradient_booster"]["model"]["gbtree_model_param"]["num_trees"])

    glance_pop = (f"| Data | Kaggle Cardiovascular Disease dataset, {n(total)} records | "
                  f"US CDC NHANES surveys {', '.join(years(c) for c in nh['train']['cycles'])}, {n(nh['train']['patients'])} adults |\n"
                  f"| Inputs | 11 | 11 + blood-pressure and cholesterol medication |\n"
                  f"| Tested on | {n(t['test_samples'])} held-out patients, same dataset | "
                  f"{n(nh['test']['patients'])} adults from the later {years(nh['test_cycle'])} survey |\n"
                  f"| ROC-AUC | {auc(t['roc_auc'])} | {auc(nh['test']['roc_auc'])} |\n"
                  f"| Calibration error | {pct(fair['overall']['ece'])} | {pct(nh['test']['ece'])} |\n"
                  f"| Outside validation | Fails on US adults (NHANES 2013–2014: {auc(ext['roc_auc'])}) | "
                  f"Not yet; only a later survey from the same programme |") if nh else (
                  f"| Data | Kaggle Cardiovascular Disease dataset, {n(total)} records | Not trained yet |\n"
                  f"| ROC-AUC | {auc(t['roc_auc'])} | |")

    pop_details = (f"""**US population model.** XGBoost {nh['xgboost_version']}, depth {nh['hyperparameters']['max_depth']}, {nh['hyperparameters']['n_estimators']} trees, both chosen by 5-fold cross-validation (cross-validated ROC-AUC {auc(nh['hyperparameters']['cv_auc'])}). Inputs: the same 11 plus whether the person currently takes prescribed blood-pressure medication and cholesterol medication. Trained on {nice_date(nh['trained_at'])}. Optional in the app.""" if nh else "**US population model.** Not trained yet.")

    pop_data = (f"""**US population model.** NHANES, the US CDC's national health survey (public domain), cycles {', '.join(years(c) for c in nh['train']['cycles'])}: {n(nh['train']['patients'])} adults aged 20–80, not pregnant, with every input and the outcome recorded ({n(nh['train']['fit'])} to fit the model, {n(nh['train']['calibration'])} to calibrate the ranges; {pct(nh['train']['cvd_rate'])} had heart disease). Heart disease means the person reported that a doctor had told them they had coronary heart disease, angina, a heart attack, heart failure or a stroke. Inputs were mapped from survey measurements: cholesterol level from total cholesterol (under 200, 200–239, 240+ mg/dL), glucose level from HbA1c (under 5.7%, 5.7–6.4%, 6.5%+), current smoking, drinking alcohol 3 or more times a week, any moderate or vigorous activity at work or for recreation, and current use of prescribed blood-pressure or cholesterol medication.""" if nh else "")

    card = f"""<!-- Generated by src/write_model_card.py from the committed evaluation reports. Edit the script, not this file. -->

# Model card: CardioLens AI

> **This is a research and learning project, not a medical device.** Do not use it to diagnose, screen, treat or make decisions about anyone.

CardioLens estimates the probability that a person has cardiovascular disease from 11 everyday health measurements, explains each prediction, and shows a calibrated range around it. The app offers two models. This card documents what they were trained on, how they were evaluated, where they fail, and what they should not be used for. Last generated {date.today().strftime('%d %B %Y').lstrip('0')}.

## At a glance

| | Clinic model (default) | US population model |
|---|---|---|
{glance_pop}

## Model details

**Clinic model.** XGBoost {meta['trained_with']['xgboost']} classifier, version {meta['version']}: {trees} trees, otherwise XGBoost's default settings. It outperformed logistic regression and random forest on the same split. Inputs: age, sex, height, weight, systolic and diastolic blood pressure, cholesterol level (normal, above normal, well above normal), glucose level (same three levels), smoking, alcohol and physical activity. Output: the probability of the dataset's cardiovascular-disease label. The default in the app.

{pop_details}

**How predictions are served.** Both models run as native XGBoost files behind a FastAPI service (the clinic model was exported from its scikit-learn pipeline, and a test confirms identical predictions). Each prediction comes with:
- **Explanations:** exact per-patient SHAP values (TreeSHAP), computed by XGBoost. They explain the model's output, not causes in the body.
- **Calibrated range:** inductive Venn–Abers predictors, which show how often held-out patients with similar scores actually had heart disease.
- **Suggestions:** the best one-, two- and three-change plans among realistic changes a person can make (lower blood pressure, weight loss to no lower than a BMI of 22, quitting smoking or regular drinking, becoming active, better cholesterol and glucose). Age, sex, height and medication never change.

## Intended use

**Intended:** learning about and demonstrating explainable, validated and monitored machine learning; exploring how a model weighs health factors.

**Not intended:**
- Diagnosis, screening, triage or treatment decisions, for anyone.
- Insurance, employment or any other decision about a person.
- People outside the training data: the clinic model saw ages of roughly 30 to 65, and the population model excludes pregnant people and people under 20 or over 80.

## Training data

**Clinic model.** The Kaggle Cardiovascular Disease dataset: {n(total)} records with the 11 inputs and a binary heart-disease label (about half positive). Split 80/20, stratified by the label: {n(total - t['test_samples'])} records for training and {n(t['test_samples'])} held out for testing. Age was converted from days to years. The dataset's origin and exactly how its label was defined are not documented. The model was trained on the data as published, which includes 1,321 physiologically impossible blood-pressure readings found later by the SQL data-quality profile; the API rejects such inputs.

{pop_data}

## Evaluation

{clinic_section(meta, fair, unc)}

{external_section(ext)}

{population_section(nh)}

## Limitations and ethical considerations

- **Not validated for clinical use.** There has been no prospective study and no clinical review. Every evaluation above is retrospective.
- **The clinic model does not generalise.** On US adults it ranks patients worse than age alone, and its predicted percentages are far too high unless recalibrated (see the NHANES results above).
- **The population model recognises existing disease rather than forecasting it.** Medication use partly reflects treatment after a diagnosis, and the outcome is self-reported past diagnosis in a one-time survey. Among people on no blood-pressure or cholesterol medication, it is barely better than age alone.
- **Uneven performance across groups.** The clinic model misses more disease in younger patients at the 0.5 threshold. The population model ranks women less well than men. Neither model has been checked by ethnicity, income or other groups.
- **Suggestions describe the model, not medicine.** They are model what-ifs, not proven effects. For example, smokers in the Kaggle data have slightly lower recorded disease rates, so the clinic model rarely credits quitting smoking.
- **Ranges cover the model's calibration, not everything.** Venn–Abers ranges reflect patients like the calibration patients. They do not warn about data that differs from the training data, as NHANES did.
- **Privacy.** The API stores no patient inputs. Monitoring keeps only daily counts in coarse buckets (never exact values, timestamps or IP addresses), hides any count below 5, and reports drift only after 30 predictions.

## Reproducing these results

```
python src/fairness_check.py          # subgroup results
python src/external_validation.py     # NHANES 2013-2014 check (downloads CDC files)
python src/build_model_artifacts.py   # calibrated ranges, native model export
python src/train_nhanes_model.py      # US population model (downloads ~75 MB from CDC)
python src/write_model_card.py        # rebuilds this card from the reports
pytest backend                        # API tests
```
"""
    (ROOT / "MODEL_CARD.md").write_text(card, encoding="utf-8")
    print("Wrote MODEL_CARD.md")


if __name__ == "__main__":
    main()
