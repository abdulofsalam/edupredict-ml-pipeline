import json, shutil, subprocess
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from schema import ROOT, FEATURES, TARGET
from train import read_data, make_pipeline, train
from export_web import export_model
from tests.fixture import fixture

@pytest.mark.parametrize('estimator',[LinearRegression(),RandomForestRegressor(n_estimators=5,max_depth=4,random_state=42),GradientBoostingRegressor(n_estimators=10,max_depth=2,random_state=42)])
def test_export_matches_python(estimator):
    if not shutil.which('node'):pytest.skip('Node.js required for JS parity test')
    df=fixture(); X=df[FEATURES].replace({None:np.nan}); pipe=make_pipeline().set_params(model=estimator).fit(X,df[TARGET]); sample=X.iloc[:30].copy();sample.loc[2,'Motivation_Level']='Unseen';sample.loc[3,'Sleep_Hours']=np.nan
    rows=json.loads(sample.to_json(orient='records')); bundle=export_model(pipe,X)
    script="const {predict}=require(process.argv[1]);let x=JSON.parse(require('fs').readFileSync(0,'utf8'));console.log(JSON.stringify(x.rows.map(r=>predict(x.bundle,r))));"
    res=subprocess.run(['node','-e',script,str(ROOT/'web'/'predict.js')],input=json.dumps({'rows':rows,'bundle':bundle}),text=True,capture_output=True,check=True)
    np.testing.assert_allclose(json.loads(res.stdout),pipe.predict(sample),rtol=1e-8,atol=1e-7)

def test_cleaning(tmp_path):
    df=fixture();df=pd.concat([df,df.iloc[[0]],df.iloc[[1]].assign(Exam_Score=np.nan)],ignore_index=True); p=tmp_path/'input.csv';df.to_csv(p,index=False); clean,q=read_data(p);assert len(clean)==250;assert q['duplicates_removed']==1;assert q['missing_target_removed']==1;assert clean['Sleep_Hours'].isna().sum()==1

def test_full_training(tmp_path):
    p=tmp_path/'input.csv'; fixture().to_csv(p,index=False);model,r=train(p,tmp_path/'artifacts',tmp_path/'web',True);assert r['train_rows']==200 and r['test_rows']==50;assert r['folds']==5 and len(r['candidates'])==9;assert r['metrics']['rmse']>=0;assert (tmp_path/'artifacts'/'pipeline.joblib').exists();assert json.loads((tmp_path/'web'/'model.json').read_text())['demo']
