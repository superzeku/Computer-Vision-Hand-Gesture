import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

data = pd.read_csv("processed_hand_data.csv")

X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

print("Dataset shape:", X.shape)

# =============================
# ENCODE LABEL
# =============================
le = LabelEncoder()
y = le.fit_transform(y)

print("Classes:", le.classes_)

# =============================
# SPLIT (stratify để cân bằng class)
# =============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =============================
# MODEL CONFIG
# =============================
model = XGBClassifier(
    objective="multi:softprob",
    num_class=len(np.unique(y)),
    n_estimators=1000,
    max_depth=7,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1,
    reg_alpha=0.5,
    eval_metric="mlogloss",
    use_label_encoder=False
)

# =============================
# TRAIN
# =============================
model.fit(
    X_train,
    y_train,
    eval_set=[(X_test, y_test)],
    verbose=True
)

# =============================
# EVALUATE
# =============================
y_pred = model.predict(X_test)

print("\nAccuracy:", model.score(X_test, y_test))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =============================
# SAVE MODEL
# =============================
joblib.dump(model, "hand_model.pkl")
joblib.dump(le, "label_encoder.pkl")

print("\nModel saved successfully.")