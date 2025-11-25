"""
COMPAS fairness audit using IBM AI Fairness 360 (AIF360)

Prereqs:
pip install aif360==0.5.0 pandas scikit-learn matplotlib numpy
(Version pinning helpful; adapt if needed.)

Usage:
python compas_audit_aif360.py --data_path path/to/compas-scores-two-years.csv
This script outputs PNG plots and a small CSV with fairness metrics.
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing
from aif360.algorithms.postprocessing import EqOddsPostprocessing
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

def load_compas(path):
    df = pd.read_csv(path)
    # minimal preprocessing similar to common COMPAS pipelines:
    # keep 'race', 'sex', 'age', 'priors_count', 'c_charge_degree', 'decile_score', 'two_year_recid'
    df = df.rename(columns={c: c.strip() for c in df.columns})
    # ensure required columns exist
    required = ['race','sex','age','priors_count','c_charge_degree','decile_score','two_year_recid']
    for r in required:
        if r not in df.columns:
            raise ValueError(f"Missing column: {r} in dataset")
    # create binary label: 1 = recidivated within 2 years
    df['label'] = df['two_year_recid'].astype(int)
    # convert categorical
    df['c_charge_degree'] = df['c_charge_degree'].fillna('O').astype(str)
    # basic feature set
    X = pd.get_dummies(df[['age','priors_count','c_charge_degree']], drop_first=True)
    X['decile_score'] = df['decile_score']
    y = df['label']
    protected_attr = df['race']
    return df, X, y, protected_attr

def make_bld(df, features_df, labels, protected_series, privileged_groups=['Caucasian']):
    # AIF360 BinaryLabelDataset expects numpy arrays and group maps
    df_for_bld = pd.DataFrame(features_df).copy()
    df_for_bld['label'] = labels.values
    df_for_bld['race'] = protected_series.values
    # create binary protected attribute: privileged = Caucasian => 1, others 0
    df_for_bld['race_priv'] = (df_for_bld['race'] == privileged_groups[0]).astype(int)
    feature_names = list(features_df.columns)
    return BinaryLabelDataset(df=df_for_bld, label_names=['label'],
                              protected_attribute_names=['race_priv'],
                              favorable_label=0, unfavorable_label=1,
                              privileged_protected_attributes=[[1]],
                              protected_attribute_names_orig=['race'])

def plot_group_hist(df, score_col, protected_col, outpath):
    groups = df[protected_col].unique()
    plt.figure(figsize=(8,4))
    for g in groups:
        subset = df[df[protected_col] == g]
        plt.hist(subset[score_col], bins=10, alpha=0.6, label=str(g))
    plt.xlabel('Risk score')
    plt.ylabel('Count')
    plt.legend()
    plt.title('Risk score distribution by race')
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def main(args):
    df, X, y, prot = load_compas(args.data_path)
    # keep a 'score' copy from decile_score for visualization
    df['score'] = df['decile_score']

    # Build AIF360 BinaryLabelDataset
    bld = make_bld(df, X, y, prot, privileged_groups=['Caucasian'])
    # compute dataset-level metrics
    metric = BinaryLabelDatasetMetric(bld, unprivileged_groups=[{'race_priv':0}],
                                     privileged_groups=[{'race_priv':1}])
    print("Statistical parity difference:", metric.statistical_parity_difference())
    print("Disparate impact:", metric.disparate_impact())

    # train/test split (use sklearn); keep protected attribute for eval
    X_train, X_test, y_train, y_test, prot_train, prot_test, df_train, df_test = train_test_split(
        X, y, prot, df, test_size=0.3, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    # create prediction dataset for AIF360 metrics: clone test into BinaryLabelDataset-like structure
    df_pred = pd.DataFrame(X_test).copy()
    df_pred['label'] = y_test.values
    df_pred['y_pred'] = y_pred
    df_pred['race_priv'] = (prot_test == 'Caucasian').astype(int).values

    # plot score distributions (decile_score)
    plot_group_hist(df_test, 'score', 'race', 'score_distribution_by_race.png')

    # compute confusion matrices by group and global metrics
    for group_val, group_name in [(1,'Privileged (Caucasian)'), (0,'Unprivileged (Non-Caucasian)')]:
        mask = df_pred['race_priv'] == group_val
        cm = confusion_matrix(df_pred.loc[mask,'label'], df_pred.loc[mask,'y_pred'], labels=[0,1])
        tn, fp, fn, tp = cm.ravel() if cm.size==4 else (0,0,0,0)
        fpr = fp / (fp + tn) if (fp + tn)>0 else np.nan
        fnr = fn / (fn + tp) if (fn + tp)>0 else np.nan
        print(f"{group_name} -> FPR: {fpr:.4f}, FNR: {fnr:.4f}, TP: {tp}, FP: {fp}")

    # compute AIF360 classification metric properly
    # Build BinaryLabelDataset objects for y_pred
    bld_test = BinaryLabelDataset(df=pd.DataFrame(X_test).assign(label=y_test.values, race_priv=(prot_test=='Caucasian').astype(int)),
                                  label_names=['label'],
                                  protected_attribute_names=['race_priv'],
                                  favorable_label=0, unfavorable_label=1,
                                  privileged_protected_attributes=[[1]])
    bld_pred = bld_test.copy()
    bld_pred.labels = y_pred.reshape(-1,1)
    # classification metric
    clf_metric = ClassificationMetric(bld_test, bld_pred,
                                      unprivileged_groups=[{'race_priv':0}],
                                      privileged_groups=[{'race_priv':1}])
    fpr_diff = clf_metric.false_positive_rate_difference()
    fnr_diff = clf_metric.false_negative_rate_difference()
    print("AIF360 FPR difference (unpriv - priv):", fpr_diff)
    print("AIF360 FNR difference (unpriv - priv):", fnr_diff)

    # Save numerical metrics CSV
    results = {
        'stat_parity_diff': metric.statistical_parity_difference(),
        'disparate_impact': metric.disparate_impact(),
        'fpr_diff': fpr_diff,
        'fnr_diff': fnr_diff
    }
    pd.DataFrame([results]).to_csv('fairness_metrics_summary.csv', index=False)
    print("Saved fairness_metrics_summary.csv and score_distribution_by_race.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True, help="Path to COMPAS CSV")
    args = parser.parse_args()
    main(args)
