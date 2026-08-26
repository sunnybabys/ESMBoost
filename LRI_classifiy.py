import os
import random
import warnings

import numpy as np
import pandas as pd
import torch
from py_boost import SketchBoost
from sklearn.metrics import accuracy_score, auc, f1_score, precision_recall_curve, precision_score, recall_score, roc_curve
from sklearn.model_selection import train_test_split

from CV import kfold

warnings.filterwarnings("ignore")

time = 20
k = 5


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_features(path):
    df = pd.read_csv(path, sep=",", header=0, index_col=0)
    if "sequence_length" in df.columns:
        df = df.drop(columns=["sequence_length"])
    return df.values.astype(np.float32)


def run_sketchboost(X_fit, y_fit, X_val, y_val, X_te, y_te, dataset_name, cv, round_idx, fold_idx):
    print("Begin SketchBoost Training:")
    model = SketchBoost(
        "crossentropy",
        ntrees=2500,
        lr=0.01,
        verbose=100,
        es=200,
        lambda_l2=1,
        gd_steps=1,
        subsample=1,
        colsample=1,
        min_data_in_leaf=15,
        max_bin=256,
        max_depth=8,
    )
    model.fit(X_fit, y_fit, eval_sets=[{"X": X_val, "y": y_val}])
    score = model.predict(X_te)[:, 1]
    pre_label = (score > 0.5).astype(np.int32)

    fpr, tpr, _ = roc_curve(y_te, score)
    pre_curve, rec_curve, _ = precision_recall_curve(y_te, score)
    acc = accuracy_score(y_te, pre_label)
    rec = recall_score(y_te, pre_label, zero_division=0)
    f1 = f1_score(y_te, pre_label, zero_division=0)
    pre = precision_score(y_te, pre_label, zero_division=0)
    au = auc(fpr, tpr)
    apr = auc(rec_curve, pre_curve)

    os.makedirs("./co_s", exist_ok=True)
    pd.DataFrame(np.vstack([fpr, tpr]).T).to_csv(
        f"./co_s/{dataset_name}_c{cv}_r{round_idx}_f{fold_idx}_roc.csv",
        header=None,
        index=None,
    )
    pd.DataFrame(np.vstack([rec_curve, pre_curve]).T).to_csv(
        f"./co_s/{dataset_name}_c{cv}_r{round_idx}_f{fold_idx}_pr.csv",
        header=None,
        index=None,
    )

    print(f"[SketchBoost] Precision is :{pre}")
    print(f"[SketchBoost] Recall is :{rec}")
    print(f"[SketchBoost] ACC is: {acc}")
    print(f"[SketchBoost] F1 is: {f1}")
    print(f"[SketchBoost] AUC is: {au}")
    print(f"[SketchBoost] AUPR is :{apr}")
    return pre, acc, rec, au, apr, f1


def summarize_metrics(metrics):
    arr = {k: np.array(v, dtype=np.float32) for k, v in metrics.items()}
    summary = {k: (float(v.mean()), float(v.std())) for k, v in arr.items()}
    return summary, arr


for mm in range(1, 5):
    dataset_name = "Dataset " + str(mm)
    if not os.path.exists("./" + dataset_name + "/ligand-receptor interaction.csv"):
        continue

    for cv in range(3, 4):
        label = pd.read_csv("./" + dataset_name + "/ligand-receptor interaction.csv", sep=",", header=0, index_col=0).values
        lig_llm_file = "./" + dataset_name + "/ligand_features_cls_esm2_t33_650M_UR50D.csv"
        rec_llm_file = "./" + dataset_name + "/receptor_features_cls_esm2_t33_650M_UR50D.csv"

        if os.path.exists(lig_llm_file) and os.path.exists(rec_llm_file):
            lig_llm = pd.read_csv(lig_llm_file, sep=",", header=0, index_col=0).values[:, 4:]
            rec_llm = pd.read_csv(rec_llm_file, sep=",", header=0, index_col=0).values[:, 4:]
        else:
            raise FileNotFoundError("Missing feature files")

        f_r = lig_llm
        f_d = rec_llm
        row, col = label.shape

        a = np.array([(i, j) for i in range(row) for j in range(col) if label[i][j]])
        neg_pool = np.array([(i, j) for i in range(row) for j in range(col) if label[i][j] == 0])

        metrics = {"precision": [], "recall": [], "acc": [], "f1": [], "auc": [], "aupr": []}

        for j in range(time):
            set_seed(2026 + j)
            neg_idx = np.random.choice(len(neg_pool), size=len(a), replace=False)
            b = neg_pool[neg_idx]

            if cv == 4:
                c = np.array([(i, j) for i in range(row) for j in range(col)])
                c_tr, c_te = kfold(c, k=k, row=row, col=col, cv=cv)
            elif cv == 3:
                a_tr, a_te = kfold(a, k=k, row=row, col=col, cv=cv)
                b_tr, b_te = kfold(b, k=k, row=row, col=col, cv=cv)
            else:
                c = np.vstack([a, b])
                c_tr, c_te = kfold(c, k=k, row=row, col=col, cv=cv)

            for i in range(k):
                if cv == 4:
                    b_tr_fold, a_tr_fold = [], []
                    for ep in c_tr[i]:
                        if label[c[ep][0]][c[ep][1]]:
                            b_tr_fold.append(c[ep])
                        else:
                            a_tr_fold.append(c[ep])
                    b_te_fold, a_te_fold = [], []
                    for ep in c_te[i]:
                        if label[c[ep][0]][c[ep][1]]:
                            b_te_fold.append(c[ep])
                        else:
                            a_te_fold.append(c[ep])
                    b_tr_fold = np.array(b_tr_fold)
                    a_tr_fold = np.array(a_tr_fold)
                    b_te_fold = np.array(b_te_fold)
                    a_te_fold = np.array(a_te_fold)
                    np.random.shuffle(b_tr_fold)
                    np.random.shuffle(a_tr_fold)
                    np.random.shuffle(b_te_fold)
                    np.random.shuffle(a_te_fold)
                    a_tr_fold = a_tr_fold[: len(b_tr_fold)]
                    a_te_fold = a_te_fold[: len(b_te_fold)]
                    train_sample = np.vstack([a_tr_fold, b_tr_fold])
                    test_sample = np.vstack([a_te_fold, b_te_fold])
                elif cv == 3:
                    train_sample = np.vstack([np.array(a[a_tr[i]]), np.array(b[b_tr[i]])])
                    test_sample = np.vstack([np.array(a[a_te[i]]), np.array(b[b_te[i]])])
                else:
                    train_sample = np.array(c[c_tr[i]])
                    test_sample = np.array(c[c_te[i]])

                X_tr = np.hstack([f_r[train_sample[:, 0]], f_d[train_sample[:, 1]]]).astype(np.float32)
                y_tr = label[train_sample[:, 0], train_sample[:, 1]].astype(np.int32)
                X_te = np.hstack([f_r[test_sample[:, 0]], f_d[test_sample[:, 1]]]).astype(np.float32)
                y_te = label[test_sample[:, 0], test_sample[:, 1]].astype(np.int32)

                X_fit, X_val, y_fit, y_val = train_test_split(
                    X_tr,
                    y_tr,
                    test_size=0.05,
                    random_state=j * 100 + i,
                    stratify=y_tr if len(np.unique(y_tr)) > 1 else None,
                )

                pre, acc, rec, au, apr, f1 = run_sketchboost(
                    X_fit, y_fit, X_val, y_val, X_te, y_te, dataset_name, cv, j + 1, i + 1
                )
                metrics["precision"].append(pre)
                metrics["acc"].append(acc)
                metrics["recall"].append(rec)
                metrics["auc"].append(au)
                metrics["aupr"].append(apr)
                metrics["f1"].append(f1)

            print("One time 5-Folds computed.")

        summary, arr = summarize_metrics(metrics)
        os.makedirs("res_data", exist_ok=True)
        pd.DataFrame(np.vstack([arr["auc"], arr["aupr"]])).to_csv(
            f"res_data/cv{cv}_{dataset_name}.csv", header=None, index=None
        )

        print("\n")
        print(f"[SketchBoost] PRE is:{round(summary['precision'][0], 4)}±{round(summary['precision'][1], 4)}")
        print(f"[SketchBoost] REC is:{round(summary['recall'][0], 4)}±{round(summary['recall'][1], 4)}")
        print(f"[SketchBoost] ACC is:{round(summary['acc'][0], 4)}±{round(summary['acc'][1], 4)}")
        print(f"[SketchBoost] F1 is:{round(summary['f1'][0], 4)}±{round(summary['f1'][1], 4)}")
        print(f"[SketchBoost] AUC is:{round(summary['auc'][0], 4)}±{round(summary['auc'][1], 4)}")
        print(f"[SketchBoost] AUPR is:{round(summary['aupr'][0], 4)}±{round(summary['aupr'][1], 4)}")

        with open("./co_s/res_cv.txt", "a", encoding="utf-8") as f_1:
            f_1.write(dataset_name + "cv" + str(cv) + ":\n")
            f_1.write("[SketchBoost]\t")
            f_1.write(f"{round(summary['precision'][0], 4)}±{round(summary['precision'][1], 4)}\t")
            f_1.write(f"{round(summary['recall'][0], 4)}±{round(summary['recall'][1], 4)}\t")
            f_1.write(f"{round(summary['acc'][0], 4)}±{round(summary['acc'][1], 4)}\t")
            f_1.write(f"{round(summary['f1'][0], 4)}±{round(summary['f1'][1], 4)}\t")
            f_1.write(f"{round(summary['auc'][0], 4)}±{round(summary['auc'][1], 4)}\t")
            f_1.write(f"{round(summary['aupr'][0], 4)}±{round(summary['aupr'][1], 4)}\n\n")

        print("\nwrite\n")
