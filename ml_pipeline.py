from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGETS={"budget":"Budget(INR)","revenue":"Revenue(INR)"}
FEATURES=["Release Period","Whether Remake","Whether Franchise","Genre","New Actor",
          "New Director","New Music Director","Lead Star","Director","Music Director","Number of Screens"]
CAT=FEATURES[:-1]
NUM=["Number of Screens"]

def _clean(df):
    d=df.copy()
    required=FEATURES+list(TARGETS.values())
    missing=[c for c in required if c not in d.columns]
    if missing: raise ValueError("Dataset is missing columns: "+", ".join(missing))
    for c in CAT:
        d[c]=d[c].fillna("Unknown").astype(str).str.strip()
        d.loc[d[c].eq(""),c]="Unknown"
    d["Number of Screens"]=pd.to_numeric(d["Number of Screens"],errors="coerce")
    for t in TARGETS.values(): d[t]=pd.to_numeric(d[t],errors="coerce")
    d=d.dropna(subset=list(TARGETS.values()))
    d=d[(d["Budget(INR)"]>0)&(d["Revenue(INR)"]>=0)&(d["Number of Screens"]>0)]
    if len(d)<50: raise ValueError("Need at least 50 valid movie rows.")
    return d

def _pipeline():
    prep=ColumnTransformer([
        ("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore",min_frequency=2))]),CAT),
        ("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),NUM)
    ])
    model=ExtraTreesRegressor(n_estimators=450,min_samples_leaf=2,max_features=.9,n_jobs=-1,random_state=42)
    return Pipeline([("prep",prep),("model",model)])

def train_models(df,model_dir):
    d=_clean(df); X=d[FEATURES]
    train_idx,test_idx=train_test_split(np.arange(len(d)),test_size=.2,random_state=42)
    metrics={"rows_used":int(len(d)),"train_rows":int(len(train_idx)),"test_rows":int(len(test_idx)),"models":{}}
    md=Path(model_dir);md.mkdir(parents=True,exist_ok=True)
    for key,target in TARGETS.items():
        y=np.log1p(d[target].clip(lower=0))
        pipe=_pipeline()
        pipe.fit(X.iloc[train_idx],y.iloc[train_idx])
        pred=np.expm1(pipe.predict(X.iloc[test_idx])).clip(min=0)
        actual=d[target].iloc[test_idx].to_numpy()
        metrics["models"][key]={"target_column":target,"mae_inr":float(mean_absolute_error(actual,pred)),
            "rmse_inr":float(np.sqrt(mean_squared_error(actual,pred))),"r2":float(r2_score(actual,pred))}
        # Refit deployed model on all available rows after held-out evaluation.
        pipe.fit(X,y)
        joblib.dump(pipe,md/f"{key}_model.joblib")
    (md/"metrics.json").write_text(json.dumps(metrics,indent=2))
    (md/"feature_columns.json").write_text(json.dumps(FEATURES,indent=2))
    return metrics

def model_status(model_dir):
    p=Path(model_dir)
    return all((p/f"{k}_model.joblib").exists() for k in TARGETS)

def load_models(model_dir):
    p=Path(model_dir)
    if not model_status(p): raise FileNotFoundError("Train models in Model Lab.")
    return {k:joblib.load(p/f"{k}_model.joblib") for k in TARGETS}

def predict(inputs,model_dir):
    models=load_models(model_dir)
    row={c:inputs.get(c,"Unknown") for c in FEATURES}
    X=pd.DataFrame([row],columns=FEATURES)
    budget=max(0,float(np.expm1(models["budget"].predict(X)[0])))
    revenue=max(0,float(np.expm1(models["revenue"].predict(X)[0])))
    # Budget allocation is an explicit planning heuristic, not an ML output.
    weights={"Cast & talent":.24,"Crew & operations":.18,"Locations & permissions":.12,
             "Equipment & technology":.13,"Art, costume & makeup":.10,"Transport & accommodation":.09,
             "Food & logistics":.06,"Contingency":.08}
    return {"budget":budget,"revenue":revenue,"profit":revenue-budget,
            "ratio":revenue/budget if budget else 0,
            "breakdown":{k:budget*v for k,v in weights.items()}}

def dataset_summary(df):
    return {"rows":len(df),"columns":len(df.columns)}
