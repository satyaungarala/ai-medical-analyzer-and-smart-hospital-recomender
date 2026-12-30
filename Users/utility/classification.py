import pandas as pd
import numpy as np
import os
import joblib
import warnings
from django.conf import settings
from django.shortcuts import render

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score, accuracy_score

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

warnings.filterwarnings("ignore")


# ================= GPU CHECK =================
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    print("GPU detected:", physical_devices)
    tf.config.experimental.set_memory_growth(physical_devices[0], True)
else:
    print("Running on CPU")


# ================= LOAD DATA =================
def load_data(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    return pd.read_csv(file_path)


# ================= PREPROCESS =================
def preprocess_data(df):

    df['selected'] = df['procured'].astype(bool).astype(int)

    drop_cols = [
        'OPO', 'PatientID', 'HospitalID',
        'time_asystole', 'time_brain_death', 'time_referred', 'time_approached',
        'time_authorized', 'time_procured',
        'outcome_heart', 'outcome_liver', 'outcome_kidney_left', 'outcome_kidney_right',
        'outcome_lung_left', 'outcome_lung_right', 'outcome_intestine', 'outcome_pancreas',
        'procured', 'transplanted', 'authorized'
    ]

    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')

    # ---------- fill numeric ----------
    for col in df.select_dtypes(include=np.number):
        df[col] = df[col].fillna(df[col].median())

    # ---------- fill categorical ----------
    for col in df.select_dtypes(include=['object','bool']):
        df[col] = df[col].fillna(df[col].mode()[0])

    # ---------- new feature ----------
    df['referral_to_approach'] = np.where(df.get('approached', False)==True,
                                          'within_24h',
                                          'not_approached')

    # ---------- encode ----------
    df = pd.get_dummies(df, drop_first=True)

    # ---------- selected features ----------
    selected_features = [
        'Age','Referral_Year','Procured_Year','brain_death_True',
        'Mechanism_of_Death_ICH/Stroke','ABO_BloodType_A1','ABO_BloodType_O',
        'approached_True','Eye_Referral_True',
        'referral_to_approach_within_24h','selected'
    ]

    for col in selected_features:
        if col not in df.columns:
            df[col] = 0

    df = df[selected_features]

    # FINAL SAFETY CHECK
    df = df.fillna(0)

    print("Final dataset shape:", df.shape)
    return df


# ================= PREPARE DATA =================
def prepare_data(df, target='selected'):

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    X_train = pipeline.fit_transform(X_train)
    X_test = pipeline.transform(X_test)

    return X_train, X_test, y_train, y_test, pipeline


# ================= MODELS =================
def initialize_models(input_shape):
    return {
        "KNN": KNeighborsClassifier(),
        "LR": LogisticRegression(max_iter=1000),
        "RF": RandomForestClassifier(random_state=42),
        "NB": GaussianNB(),
        "XGB": XGBClassifier(
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            tree_method="hist"
        ),
        "ANN": Sequential([
            Dense(64, activation="relu", input_shape=(input_shape,)),
            Dense(32, activation="relu"),
            Dense(1, activation="sigmoid")
        ])
    }


# ================= TRAIN =================
def train_and_evaluate_model(name, model, X_train, y_train, X_test, y_test):

    print("Training", name)

    if name == "ANN":
        model.compile(optimizer="adam",
                      loss="binary_crossentropy",
                      metrics=["accuracy"])

        model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

        y_pred = (model.predict(X_test) > 0.5).astype(int).flatten()
        y_prob = model.predict(X_test).flatten()

    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        y_prob = model.predict_proba(X_test)[:,1] if hasattr(model,"predict_proba") else y_pred

    return {
        "Model": name,
        "Recall": recall_score(y_test,y_pred),
        "Precision": precision_score(y_test,y_pred,zero_division=0),
        "F1": f1_score(y_test,y_pred,zero_division=0),
        "Accuracy": accuracy_score(y_test,y_pred),
        "AUC": roc_auc_score(y_test,y_prob)
    }, model, recall_score(y_test,y_pred)


# ================= SAVE MODEL =================
def save_model(name, model):
    os.makedirs("models",exist_ok=True)

    if name=="ANN":
        model.save(f"models/{name}.h5")
    else:
        joblib.dump(model,f"models/{name}.pkl")


# ================= DJANGO VIEW =================
def classification_View():

    file_path = os.path.join(settings.MEDIA_ROOT,"referrals.csv")

    data = load_data(file_path)
    data = preprocess_data(data)

    X_train,X_test,y_train,y_test,pipeline = prepare_data(data)

    joblib.dump(pipeline,"models/preprocess.pkl")

    models = initialize_models(X_train.shape[1])

    results=[]
    best_model=None
    best_recall=0
    best_name=""

    for name,model in models.items():

        result,trained,rec = train_and_evaluate_model(
            name,model,X_train,y_train,X_test,y_test
        )

        results.append(result)
        save_model(name,trained)

        if rec>best_recall:
            best_recall=rec
            best_model=trained
            best_name=name

    results_df = pd.DataFrame(results)

    return {
        "results_table":results_df.to_dict("records"),
        "best_model":best_name,
        "best_recall":round(best_recall,4)
    }


# ================= PREDICT =================
def predict_with_best_model(best_model_name, best_model, pipeline, values):

    values = np.array(values).reshape(1,-1)
    values = pipeline.transform(values)

    if best_model_name=="ANN":
        pred=(best_model.predict(values)>0.5).astype(int).flatten()
    else:
        pred=best_model.predict(values)

    return "Selected" if pred[0]==1 else "Not Selected" 