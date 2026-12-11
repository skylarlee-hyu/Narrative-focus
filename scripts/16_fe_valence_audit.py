"""Independent Eq. (1) audit for the revised manuscript (Appendix A3 and A5).
Uses the delivered firm-day panel, not the older return-based ONE flag.
Date FE absorb the date-constant KOSPI return. No bootstrap p-values are generated.
"""
import os
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import t as tdist

ROOT = Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--panel',default=str(Path(os.environ.get('FINSENT_DATA',ROOT/'data'/'raw'))/'firm_day_level_with_AR_with_ONE.csv'))
parser.add_argument('--out',default=str(ROOT/'outputs'/'tables'))
parser.add_argument('--kospi',default=None)
args=parser.parse_args()
out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
p=pd.read_csv(args.panel)
p=p[p.ticker.str.endswith('.KS')].sort_values(['company','event_day']).copy()
tech={'삼성전자','SK하이닉스','LG전자','SK텔레콤','KT','네이버','카카오','엔씨소프트','넷마블','크래프톤','삼성바이오로직스','셀트리온','LG에너지솔루션','삼성SDI','금양','포스코퓨처엠','LG화학','SK이노베이션'}
p['tech']=p.company.isin(tech)
p['abn_cov']=np.log1p(p.article_count)-np.log1p(p.groupby('company').article_count.transform(lambda x:x.shift().rolling(40,min_periods=20).median()))
e=p[(p.article_count>0)&p.event_day.between('2021-01-01','2025-12-31')].copy()
e['hype5']=e.abn_cov>e.groupby('company').abn_cov.transform(lambda x:x.quantile(.95))
e['tie']=e.leader_article_share==e.firm_article_share
e['leader']=(e.leader_article_share>e.firm_article_share).astype(int)
e['pos_main']=np.where(e.leader==1,e.leader_finbert_positive>=e.leader_finbert_negative,e.firm_finbert_positive>=e.firm_finbert_negative)
e['pos_all']=e.overall_finbert_positive>=e.overall_finbert_negative
e['overall_net']=e.overall_finbert_positive-e.overall_finbert_negative
e['weighted_net']=(e.leader_article_count*(e.leader_finbert_positive-e.leader_finbert_negative)+e.firm_article_count*(e.firm_finbert_positive-e.firm_finbert_negative))/e.article_count
counts=dict(firms=e.company.nunique(),news_days=len(e),ties=int(e.tie.sum()),extreme=int(e.hype5.sum()),overlap=int((e.tie&e.hype5).sum()),ordinary_before_ties=int((~e.hype5).sum()),ordinary_after_ties=int((~e.hype5&~e.tie).sum()),full_after_ties=int((~e.tie).sum()),article_firm_records=int(e.article_count.sum()),leader_records=int(e.leader_article_count.sum()),firm_records=int(e.firm_article_count.sum()),leader_days=int(e.leader.sum()),tech_days=int(e.tech.sum()),same_date_t0=int(e.groupby('event_day').t0.nunique().max()),weighted_net_max_diff=float((e.overall_net-e.weighted_net).abs().max()),overall_net_missing=int(e.overall_net.isna().sum()))
print('AUDIT',counts)
assert e.groupby('event_day').t0.nunique().max()==1
assert e.overall_net.notna().all()
assert (e.overall_net-e.weighted_net).abs().max()<1e-9
for h in [1,3,5,10,30]:
    assert e.groupby('event_day')[f't{h}'].nunique().max()==1
    assert e[f'ret_t{h}'].notna().all()
e['log_n']=np.log1p(e.article_count)
e['abn_miss']=e.abnormal_news_ratio.isna().astype(int)
e['log_abn']=np.log1p(e.abnormal_news_ratio.fillna(0))
o=e[~e.tie&~e.hype5].copy()
print('reclassification counts',o.groupby(['tech','leader','pos_main','pos_all']).size().to_string())
controls=['leader','leader_sentiment_mean','firm_sentiment_mean','log_n','log_abn','abn_miss','multi_company_article_share']

def residualize(A,g,d):
    A=A.copy();ng=np.bincount(g);nd=np.bincount(d)
    for _ in range(1000):
        old=A.copy()
        for idx,n in [(g,ng),(d,nd)]:
            for j in range(A.shape[1]): A[:,j]-=(np.bincount(idx,weights=A[:,j],minlength=len(n))/n)[idx]
        if np.max(np.abs(A-old))<1e-12:break
    return A

def fit(data,y,x):
    data=data.dropna(subset=[y]+x).copy()
    while True:
        keep=data.groupby('company').company.transform('size').gt(1)&data.groupby('event_day').event_day.transform('size').gt(1)
        if keep.all():break
        data=data[keep]
    g=pd.factorize(data.company)[0];d=pd.factorize(data.event_day)[0]
    A=residualize(data[[y]+x].to_numpy(float),g,d);Y=A[:,0];X=A[:,1:]
    active=np.linalg.norm(X,axis=0)>1e-9;assert active[0];X=X[:,active]
    b=np.linalg.lstsq(X,Y,rcond=None)[0];u=Y-X@b;xx=np.linalg.pinv(X.T@X)
    n=len(Y);k=np.linalg.matrix_rank(X);G=len(set(g));D=len(set(d));score=X*u[:,None]
    def meat(ids):
        S=np.zeros((ids.max()+1,X.shape[1]));np.add.at(S,ids,score);return S.T@S
    V=xx@(meat(g)+meat(d)-score.T@score)@xx*(G/(G-1))*((n-1)/(n-k))
    se=float(np.sqrt(max(V[0,0],0)));crit=tdist.ppf(.975,G-1)
    pv=2*tdist.sf(abs(b[0]/se),G-1) if se else np.nan
    return dict(n=n,n_leader=int(data.leader.sum()),firm_clusters=G,date_clusters=D,beta_pp=100*b[0],se_pp=100*se,p_cluster=pv,ci95_lo_pp=100*(b[0]-crit*se),ci95_hi_pp=100*(b[0]+crit*se))

if args.kospi:
    k=pd.read_csv(args.kospi).set_index('date').close
    for h in [1,3,5,10,30]:
        o[f'bhar_t{h}']=o[f'ret_t{h}']-(o[f't{h}'].map(k)/o.t0.map(k)-1)
        assert o[f'bhar_t{h}'].notna().all(),f'Incomplete KOSPI coverage {h}'
rows=[]
for typ in [True,False]:
    for rule in ['pos_main','pos_all']:
        for val in ['Positive','Negative','Pooled']:
            d=o[o.tech==typ].copy();d['posi']=d[rule].astype(int)
            if val!='Pooled':d=d[d[rule]==(val=='Positive')]
            for h in [1,3,5,10,30]:
                r=fit(d,f'ret_t{h}',controls+(['posi'] if val=='Pooled' else []))
                r.update(firm_type='Tech' if typ else 'Non-Tech',valence_rule=rule,valence=val,horizon=h,n_before_FE=len(d),n_leader_before_FE=int(d.leader.sum()))
                if args.kospi and val!='Pooled':
                    r['raw_bhar_gap_pp']=100*(d.loc[d.leader==1,f'bhar_t{h}'].mean()-d.loc[d.leader==0,f'bhar_t{h}'].mean())
                rows.append(r)
r=pd.DataFrame(rows)
r.to_csv(out/'fe_valence_audit.csv',index=False)
pd.DataFrame([counts]).to_csv(out/'sample_audit.csv',index=False)
print(r[(r.firm_type=='Tech')&r.horizon.isin([10,30])].round(4).to_string(index=False))
