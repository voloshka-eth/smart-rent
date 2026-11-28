#!/usr/bin/env python3
"""SmartRent: reproducible, leak-free controlled comparison on rentals_v3.csv.

Use: python reproduce_comparison.py --input rentals_v3.csv --out results --validation spatial
       python reproduce_comparison.py --input rentals_v3.csv --out results --validation random
Models trained on identical folds with exact same rows. Target-derived price/m2
is used only for model B's TRAINING target or train-only city median; never as
an input feature. This remains EXPLORATORY cross-validation until a separate
frozen future-dated dataset is tested.
"""
import argparse, hashlib, json, warnings, time, os
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.model_selection import KFold,GroupKFold
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

CATS=['city','district','floor']
BASE_NUM=['area_m2','rooms','lat','lng','extra_balcony','extra_lift','extra_garage','extra_separate_kitchen','extra_non_smokers_only','extra_air_conditioning','extra_basement','extra_terrace','extra_usable_room','extra_garden','extra_two_storey','has_bathtub','has_garden','is_private']
GIS=['distance_city_center_m','nearest_transit_m','nearest_supermarket_m','nearest_university_m','nearest_park_m','transit_count_500m','shops_count_1km']
FORBIDDEN={'price','price_per_m2','details_price','calculated_price_m2','id','url','description'}
RAW=dict(iterations=500,depth=6,learning_rate=0.05,l2_leaf_reg=3.0,random_strength=1.0,loss_function='RMSE')
UNIT=dict(iterations=600,depth=6,learning_rate=0.05,l2_leaf_reg=8.0,random_strength=1.0,loss_function='RMSE')

def metric(y,p):
    return {'MAE_PLN':float(mean_absolute_error(y,p)),'RMSE_PLN':float(np.sqrt(mean_squared_error(y,p))),'R2':float(r2_score(y,p))}

def read(path):
    if path.suffix.lower()=='.csv':return pd.read_csv(path,low_memory=False)
    with path.open('r',encoding='utf-8-sig') as f: first=next((c for c in f.read(4000) if not c.isspace()),'')
    return pd.read_json(path,lines=(first=='{'))

def linear(xtr,ytr,xte):
    nums=[c for c in xtr if c not in CATS]; cats=[c for c in CATS if c in xtr]
    prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]),nums),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats)])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mdl=Pipeline([('prep',prep),('lin',LinearRegression())]);mdl.fit(xtr,ytr)
    return np.maximum(0,mdl.predict(xte))

def median_city(df,tr,te):
    trdf=df.iloc[tr]; tedf=df.iloc[te]; v=trdf.price/trdf.area_m2
    s=v.groupby(trdf.city).median();fallback=float(v.median())
    return (tedf.area_m2*tedf.city.map(s).fillna(fallback)).to_numpy(float)

def make_x(df,cols):
    x=df[cols].copy()
    for c in cols:
        if c in CATS:x[c]=x[c].fillna('UNKNOWN').astype(str).replace({'nan':'UNKNOWN','':'UNKNOWN'})
        else:x[c]=pd.to_numeric(x[c],errors='coerce').replace([np.inf,-np.inf],np.nan).astype(float)
    return x

def run(args):
    df=read(args.input)
    if not df.id.is_unique or not df.url.is_unique: raise ValueError('Duplicate id/url')
    t_cols=sorted(c for c in df.columns if c.startswith('txt_'))
    all_cols=CATS+BASE_NUM+t_cols+GIS
    if any(c not in df.columns for c in all_cols):raise ValueError('Missing columns: '+str([c for c in all_cols if c not in df]))
    assert len(df)==9752 and len(t_cols)==21 and not FORBIDDEN.intersection(all_cols), 'Unexpected data'
    for c in ['price','area_m2']:df[c]=pd.to_numeric(df[c],errors='raise')
    y=df.price.to_numpy(float);area=df.area_m2.to_numpy(float)
    g=(df.city.astype('string').fillna('UNKNOWN')+' | '+df.district.astype('string').fillna('UNKNOWN')).to_numpy()
    seed=42
    xviews={'basic':make_x(df,CATS+BASE_NUM),'text':make_x(df,CATS+BASE_NUM+t_cols),'gis':make_x(df,CATS+BASE_NUM+GIS),'full':make_x(df,all_cols)}
    folds=GroupKFold(args.folds).split(df,y,g) if args.validation=='spatial' else KFold(args.folds,shuffle=True,random_state=seed).split(df,y)
    models=['city_median_m2','linear_regression','catboost_basic','catboost_text','catboost_gis','catboost_full','catboost_unit','ensemble_50_50']
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    fold_rows=[];pred_rows=[]
    start=time.perf_counter()
    for k,(tr,te) in enumerate(folds,1):
        if args.validation=='spatial':assert not set(g[tr]).intersection(g[te])
        yy=y[te];pr={}
        pr['city_median_m2']=median_city(df,tr,te)
        pr['linear_regression']=linear(xviews['basic'].iloc[tr],y[tr],xviews['basic'].iloc[te])
        for name,key,config,target in [('catboost_basic','basic',RAW,'price'),('catboost_text','text',RAW,'price'),('catboost_gis','gis',RAW,'price'),('catboost_full','full',RAW,'price'),('catboost_unit','full',UNIT,'unit')]:
            md=CatBoostRegressor(**config,random_seed=seed,thread_count=args.threads,verbose=False,allow_writing_files=False)
            md.fit(xviews[key].iloc[tr],y[tr] if target=='price' else y[tr]/area[tr],cat_features=CATS)
            pred=np.maximum(0,md.predict(xviews[key].iloc[te]))
            if target=='unit':pred=pred*area[te]
            pr[name]=pred
        pr['ensemble_50_50']=(pr['catboost_full']+pr['catboost_unit'])*0.5
        for name in models:
            res=metric(yy,pr[name]);fold_rows.append(dict(validation=args.validation,fold=k,model=name,n=len(te),**res))
            pred_rows.append(pd.DataFrame({'validation':args.validation,'fold':k,'model':name,'id':df.id.iloc[te].to_numpy(),'city':df.city.iloc[te].to_numpy(),'price':yy,'prediction':pr[name]}))
        print(f'{args.validation.upper()} fold {k}/{args.folds} ({len(te)}): '+', '.join(f'{m}={metric(yy,pr[m])["MAE_PLN"]:.2f}' for m in models),flush=True)
    foldsdf=pd.DataFrame(fold_rows);p=pd.concat(pred_rows,ignore_index=True)
    sm=[]
    for name,x in p.groupby('model',sort=False):
        sm.append(dict(validation=args.validation,model=name,n=len(x),**metric(x.price,x.prediction)))
    sm=pd.DataFrame(sm).sort_values('MAE_PLN')
    fd=out/f'{args.validation}_folds.csv';sd=out/f'{args.validation}_summary.csv';pdn=out/f'{args.validation}_oof_predictions.csv'
    foldsdf.to_csv(fd,index=False);sm.to_csv(sd,index=False);p.to_csv(pdn,index=False)
    meta={'input':str(args.input),'sha256':hashlib.sha256(args.input.read_bytes()).hexdigest(),'n':len(df),'city_count':int(df.city.nunique()),'group_count':int(len(set(g))),'features_basic':len(xviews['basic'].columns),'features_text':len(xviews['text'].columns),'features_gis':len(xviews['gis'].columns),'features_full':len(xviews['full'].columns),'validation':args.validation,'folds':args.folds,'seed':seed,'raw':RAW,'unit':UNIT,'run_seconds':round(time.perf_counter()-start,2),'models':models,'note':'exploratory CV, no temporal holdout; no target-derived input features'}
    (out/f'{args.validation}_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
    print('\nFINAL',sm.round(2).to_string(index=False),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,default=Path('rentals_v3.csv'));ap.add_argument('--out',type=Path,default=Path('results'));ap.add_argument('--folds',type=int,default=5);ap.add_argument('--validation',choices=['random','spatial'],default='spatial');ap.add_argument('--threads',type=int,default=4)
    run(ap.parse_args())
