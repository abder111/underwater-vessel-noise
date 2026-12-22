# Consolidate the 25 common bands from all South African stations into one parquet
import pandas as pd, numpy as np, glob, os
BANDS=['31.6','39.8','50.1','63.1','79.4','100','125.9','158.5','199.5','251.2','316.2','398.1','501.2','631','794.3','1000','1258.9','1584.9','1995.3','2511.9','3162.3','3981.1','5011.9','6309.6','7943.3']
cols=['TOL_'+b for b in BANDS]
src='../South_African_Real_Acoustics/acoustics'
out=[]
for f in sorted(glob.glob(src+'/*.parquet')):
    d=pd.read_parquet(f,columns=['site','recorder','file_kind','t','dur','qc_duration_ge55','qc_25band_finite']+cols)
    out.append(d)
d=pd.concat(out,ignore_index=True)
d['site_id']=d['site'].str.split(' ').str[0].astype(int)
d=d.sort_values(['site_id','recorder','t']).reset_index(drop=True)
d.to_parquet('sa_25band.parquet')
print(d.shape)
print(d.groupby(['site_id','recorder','file_kind']).size())
print(d['dur'].describe())
