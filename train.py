"""Train three regression families; select via 5-fold CV, then evaluate once."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib, sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from schema import ROOT, NUM, CAT, FEATURES, TARGET, UNITS, EXCLUDED
from export_web import export_model

def read_data(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    absent = set(FEATURES+[TARGET])-set(df.columns)
    if absent: raise ValueError(f'Missing required columns: {sorted(absent)}')
    original = len(df)
    df = df[FEATURES+[TARGET]].copy()
    for c in NUM+[TARGET]: df[c] = pd.to_numeric(df[c], errors='coerce').replace([np.inf,-np.inf],np.nan)
    for c in CAT: df[c] = df[c].map(lambda x: x.strip() if isinstance(x,str) else np.nan).replace('',np.nan)
    # Missing labels cannot be used in supervised learning. Keep source score scale (including >100 if present).
    missing_target = int(df[TARGET].isna().sum())
    df = df.dropna(subset=[TARGET])
    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    if len(df)<50: raise ValueError('At least 50 usable rows are required.')
    return df, {'original_rows':original,'usable_rows':len(df),'missing_target_removed':missing_target,'duplicates_removed':duplicates,'missing_by_feature':{c:int(df[c].isna().sum()) for c in FEATURES}}

def make_pipeline():
    numeric=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())])
    categorical=Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',drop='first',sparse_output=False))])
    prep=ColumnTransformer([('numeric',numeric,NUM),('categorical',categorical,CAT)])
    return Pipeline([('preprocess',prep),('model',LinearRegression())])

def train(path, out, web, demo=False, jobs=1):
    df, quality=read_data(path)
    Xtr,Xte,ytr,yte=train_test_split(df[FEATURES],df[TARGET],test_size=.2,random_state=42)
    if Xtr.isna().all().any(): raise ValueError('A feature is entirely missing in the training partition.')
    grids=[{'model':[LinearRegression()],'model__fit_intercept':[True]},
           {'model':[RandomForestRegressor(random_state=42,n_jobs=1)],'model__n_estimators':[40,80],'model__max_depth':[5,10],'model__min_samples_leaf':[2]},
           {'model':[GradientBoostingRegressor(random_state=42)],'model__n_estimators':[60,120],'model__learning_rate':[.05,.1],'model__max_depth':[2]}]
    cv=KFold(n_splits=5,shuffle=True,random_state=42)
    search=GridSearchCV(make_pipeline(),grids,scoring='neg_root_mean_squared_error',cv=cv,n_jobs=jobs,refit=True,error_score='raise')
    search.fit(Xtr,ytr)
    best=search.best_estimator_; pred=best.predict(Xte)
    mse=float(mean_squared_error(yte,pred))
    metrics={'mae':float(mean_absolute_error(yte,pred)),'mse':mse,'rmse':float(np.sqrt(mse)),'r2':float(r2_score(yte,pred)),'baseline_rmse':float(np.sqrt(mean_squared_error(yte,np.repeat(ytr.mean(),len(yte)))))}
    rows=[]
    for i,p in enumerate(search.cv_results_['params']):
        rows.append({'model':type(p['model']).__name__,'params':{k.replace('model__',''):v for k,v in p.items() if k!='model'},'cv_rmse':float(-search.cv_results_['mean_test_score'][i]),'cv_std':float(search.cv_results_['std_test_score'][i]),'rank':int(search.cv_results_['rank_test_score'][i])})
    rows.sort(key=lambda a:a['rank'])
    train_df=Xtr.assign(Exam_Score=ytr)
    corr=train_df[NUM+[TARGET]].corr()[TARGET].drop(TARGET)
    counts,edges=np.histogram(ytr,bins=12)
    grouped=train_df.groupby('Motivation_Level')[TARGET].agg(['mean','count']).dropna()
    eda={'correlations':{k:float(v) if pd.notna(v) else None for k,v in corr.items()},'histogram':{'edges':edges.tolist(),'counts':counts.tolist()},'motivation':[{'level':str(k),'mean':float(v['mean']),'count':int(v['count'])} for k,v in grouped.iterrows()], 'summary':json.loads(train_df[NUM+[TARGET]].describe().to_json()), 'target_range':[float(df[TARGET].min()),float(df[TARGET].max())]}
    report={'demo':demo,'source':'Generated software test fixture' if demo else 'User-supplied Student Performance Factors CSV (expected Kaggle source)','sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'sklearn_version':sklearn.__version__,'seed':42,'folds':5,'train_rows':len(Xtr),'test_rows':len(Xte),'features':FEATURES,'excluded':EXCLUDED,'quality':quality,'best_model':type(best.named_steps['model']).__name__,'best_params':rows[0]['params'],'cv_rmse':float(-search.best_score_),'metrics':metrics,'candidates':rows,'eda':eda,'test_points':[{'actual':float(a),'predicted':float(b)} for a,b in zip(yte,pred)]}
    out.mkdir(parents=True,exist_ok=True); web.mkdir(parents=True,exist_ok=True)
    joblib.dump(best,out/'pipeline.joblib')
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    model=export_model(best,Xtr)
    model['demo']=demo
    (web/'model.json').write_text(json.dumps(model,allow_nan=False,separators=(',',':')),encoding='utf-8')
    (web/'report.json').write_text(json.dumps(report,allow_nan=False,separators=(',',':')),encoding='utf-8')
    print(f"Selected {report['best_model']} | CV RMSE: {report['cv_rmse']:.3f}")
    print('Held-out metrics:',metrics)
    print(f'Training rows: {len(Xtr)}; Test rows: {len(Xte)}; Candidates: {len(rows)}; CV fits: {len(rows)*5}')
    return best,report

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=ROOT/'data'/'StudentPerformanceFactors.csv'); p.add_argument('--jobs',type=int,default=1); p.add_argument('--demo',action='store_true',help='Use isolated synthetic fixture; never for submission'); args=p.parse_args()
    if args.demo:
        from tests.fixture import fixture
        path=ROOT/'demo'/'fixture.csv'; path.parent.mkdir(exist_ok=True); fixture().to_csv(path,index=False)
        train(path,ROOT/'demo'/'artifacts',ROOT/'demo'/'web',True,args.jobs)
        print('Demo artifacts isolated; real web deployment files unchanged.')
    else:
        if not args.data.exists(): p.error(f'CSV not found: {args.data}. Download the Kaggle dataset first (README).')
        train(args.data,ROOT/'artifacts',ROOT/'web',False,args.jobs)
if __name__=='__main__': main()
