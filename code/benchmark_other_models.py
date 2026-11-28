#!/usr/bin/env python3
"""Compare RF, ExtraTrees, HistGradientBoosting using the same SmartRent data and folds."""
from pathlib import Path
import time,json,hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold,KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor,ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from reproduce_comparison import CATS,BASE_NUM,GIS,FORBIDDEN,make_x
ROOT=Path(__file__).resolve().parent
INPUT=ROOT.parent/'rentals_v3.csv'
OUT=ROOT/'benchmarks';OUT.mkdir(exist_ok=True)
def run():
    df=pd.read_csv(INPUT,low_memory=False)
    cols=CATS+BASE_NUM+sorted(c for c in df if c.startswith('txt_'))+GIS
    assert len(df)==9752 and len(cols)==49 and not set(cols).intersection(FORBIDDEN)
    x=make_x(df,cols);y=df.price.to_numpy(float)
    groups=(df.city.astype('string').fillna('UNKNOWN')+' | '+df.district.astype('string').fillna('UNKNOWN')).to_numpy()
    nums=[c for c in cols if c not in CATS]
    configs={
      'random_forest':lambda:RandomForestRegressor(n_estimators=200,max_depth=18,min_samples_leaf=2,max_features=.85,n_jobs=4,random_state=42),
      'extra_trees':lambda:ExtraTreesRegressor(n_estimators=200,max_depth=18,min_samples_leaf=2,max_features=.85,n_jobs=4,random_state=42),
      'hist_gradient_boosting':lambda:HistGradientBoostingRegressor(max_iter=300,learning_rate=.06,max_leaf_nodes=31,l2_regularization=3,early_stopping=True,validation_fraction=.12,random_state=42),
    }
    rows=[];folds=[];start=time.time()
    for mode in ['spatial','random']:
        spl=(GroupKFold(n_splits=5).split(x,y,groups) if mode=='spatial' else KFold(n_splits=5,shuffle=True,random_state=42).split(x,y))
        for k,(tr,te) in enumerate(spl,1):
            if mode=='spatial':assert set(groups[tr]).isdisjoint(set(groups[te]))
            for name,fn in configs.items():
                t=time.time()
                pre=ColumnTransformer([('nums',SimpleImputer(strategy='median',keep_empty_features=True),nums),('cats',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CATS)])
                model=Pipeline([('pre',pre),('model',fn())]);model.fit(x.iloc[tr],y[tr]);pred=np.maximum(model.predict(x.iloc[te]),0)
                mae=float(mean_absolute_error(y[te],pred));rmse=float(np.sqrt(mean_squared_error(y[te],pred)));r2=float(r2_score(y[te],pred))
                folds.append({'validation':mode,'fold':k,'model':name,'n':len(te),'MAE_PLN':mae,'RMSE_PLN':rmse,'R2':r2})
                rows.append(pd.DataFrame({'validation':mode,'fold':k,'model':name,'id':df.id.iloc[te].to_numpy(),'price':y[te],'prediction':pred}))
                print(f'{mode:7} fold={k} {name:23} MAE={mae:8.2f} RMSE={rmse:8.2f} time={time.time()-t:.1f}s',flush=True)
    pp=pd.concat(rows,ignore_index=True);pp.to_csv(OUT/'predictions_oof.csv',index=False)
    pd.DataFrame(folds).to_csv(OUT/'fold_metrics.csv',index=False)
    sm=[]
    for (mode,name),g in pp.groupby(['validation','model']):
        sm.append({'validation':mode,'model':name,'n':len(g),'MAE_PLN':mean_absolute_error(g.price,g.prediction),'RMSE_PLN':np.sqrt(mean_squared_error(g.price,g.prediction)),'R2':r2_score(g.price,g.prediction)})
    pd.DataFrame(sm).to_csv(OUT/'summary.csv',index=False)
    meta={'input':str(INPUT),'sha256':hashlib.sha256(INPUT.read_bytes()).hexdigest(),'n':len(df),'n_features':len(cols),'split':'GroupKFold by city | district / KFold(shuffle=True,random_state=42)','seed':42,'configs':{'random_forest':{'n_estimators':200,'max_depth':18,'min_samples_leaf':2,'max_features':.85},'extra_trees':{'n_estimators':200,'max_depth':18,'min_samples_leaf':2,'max_features':.85},'hist_gradient_boosting':{'max_iter':300,'learning_rate':.06,'max_leaf_nodes':31,'l2_regularization':3,'early_stopping':True}},'runtime_s':round(time.time()-start,2)}
    (OUT/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
    print('\nRESULTS\n',pd.DataFrame(sm).round(2).to_string(index=False),flush=True)
if __name__=='__main__':run()
