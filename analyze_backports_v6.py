"""V6: local robustness and matched-patch analysis for JavaBackports.

Requires the unchanged analyze_backports_v5.py, its outputs, and V4/V4.1 CSVs.
Does not contact GitHub or overwrite extraction/V5 outputs. All V6 checks are
secondary analyses specified after seeing V5 results, not confirmatory tests.
"""
import argparse
import hashlib
import json
import platform
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import f1_score, log_loss, balanced_accuracy_score
from threadpoolctl import threadpool_limits
import analyze_backports_v5 as v5

SEED = v5.SEED
KEY = v5.KEY
METRICS = ['roc_auc', 'average_precision', 'log_loss', 'macro_f1', 'balanced_accuracy', 'brier']
# Only this known compatibility warning is suppressed; convergence warnings remain visible.
warnings.filterwarnings('ignore', message=r".*'C' was deprecated.*", category=FutureWarning)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def logistic(c):
    # C=1 is V5's default. Prefer the same parameterization even on newer sklearn.
    return LogisticRegression(C=c, solver='lbfgs', max_iter=3000)


def model(cols, c):
    transforms = [('repo', OneHotEncoder(handle_unknown='ignore'), ['Project'])]
    if cols:
        transforms.append(('numeric', StandardScaler(), cols))
    return make_pipeline(ColumnTransformer(transforms), logistic(c))


def splits_for(d, y, old_fold=None):
    g = d.patch_group.to_numpy()
    if old_fold is None:
        splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(d, y, g))
    else:
        f = np.asarray(old_fold, dtype=int)
        require(set(f) == set(range(1, 6)), 'Expected five saved folds')
        splits = [(np.flatnonzero(f != i), np.flatnonzero(f == i)) for i in range(1, 6)]
    seen = np.zeros(len(d), int)
    for tr, te in splits:
        require(len(tr)>0 and len(te)>0 and not set(g[tr]) & set(g[te]), 'Invalid grouped folds')
        require(set(y[tr]) == set(y), 'Training fold missing outcome class')
        if len(set(y)) == 2:
            require(len(set(y[te])) == 2, 'Binary test fold missing class')
        seen[te] += 1
    require((seen == 1).all(), 'Not exactly one held-out prediction per observation')
    return splits


def align_saved(d, saved, cohort, names):
    z = saved[saved.cohort.eq(cohort)].copy()
    require(len(z) == len(d) and not z.duplicated(KEY).any(), 'Saved predictions have unexpected keys')
    z = d[KEY+['Type','patch_group','code_adaptation']].merge(z, on=KEY, how='left', validate='one_to_one', suffixes=('', '_saved'))
    for c in ['Type','patch_group','code_adaptation']:
        require(z[c].eq(z[c+'_saved']).all(), 'V5 prediction label or group mismatch: '+c)
    for n in names:
        require(z[n+'_probability'].between(0,1).all(), 'Invalid V5 probabilities: '+n)
    return z


def cv_binary(d, y, splits, cols, c):
    p = np.full(len(d), np.nan)
    for tr, te in splits:
        fit = model(cols,c).fit(d.iloc[tr],y[tr])
        p[te] = fit.predict_proba(d.iloc[te])[:,1]
    require(np.isfinite(p).all(), 'Nonfinite CV prediction')
    return p


def groups_indices(d):
    return [np.asarray(ix) for ix in d.groupby('patch_group',sort=True).indices.values()]


def samples(d, y, reps):
    groups = groups_indices(d); rng = np.random.default_rng(SEED)
    for _ in range(reps):
        ix = np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
        if len(np.unique(y[ix])) == 2:
            yield ix


def weighted_metrics(y, p, weights):
    """Exact binary ROC-AUC (half credit for ties) and log loss for row weights.

    Each row of weights represents the multiplicities of a cluster bootstrap
    draw. Sorting once per prediction vector avoids thousands of sklearn calls.
    """
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float)
    weights=np.atleast_2d(np.asarray(weights,dtype=float))
    require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid probabilities')
    order=np.argsort(p,kind='stable'); sorted_p=p[order]
    starts=np.r_[0,np.flatnonzero(sorted_p[1:]!=sorted_p[:-1])+1]
    w=weights[:,order]; ys=y[order]
    pos=np.add.reduceat(w*ys,starts,axis=1)
    neg=np.add.reduceat(w*(1-ys),starts,axis=1)
    denom=pos.sum(axis=1)*neg.sum(axis=1)
    require((denom>0).all(),'AUC requires both classes')
    auc=(pos*(np.cumsum(neg,axis=1)-.5*neg)).sum(axis=1)/denom
    eps=np.finfo(float).eps
    q=np.clip(p,eps,1-eps)
    losses=-(y*np.log(q)+(1-y)*np.log1p(-q))
    loss=(weights*losses).sum(axis=1)/weights.sum(axis=1)
    return np.column_stack([auc,loss])


def paired_intervals(d,y,p0,p1,reps):
    one=np.ones((1,len(y)))
    center=(weighted_metrics(y,p1,one)-weighted_metrics(y,p0,one))[0]
    # Preserve the original RNG seed, group order, sampled groups and skipping
    # of one-class draws. Multiplicity weights are equivalent to repeated rows.
    batches=[]; batch=[]
    for ix in samples(d,y,reps):
        batch.append(np.bincount(ix,minlength=len(y)))
        if len(batch)==128:
            w=np.asarray(batch)
            batches.append(weighted_metrics(y,p1,w)-weighted_metrics(y,p0,w))
            batch=[]
    if batch:
        w=np.asarray(batch)
        batches.append(weighted_metrics(y,p1,w)-weighted_metrics(y,p0,w))
    require(len(batches)>0,'No valid performance bootstrap replicates')
    ds=np.concatenate(batches,axis=0)
    lo,hi=np.quantile(ds,[.025,.975],axis=0)
    return [(m,center[i],lo[i],hi[i],len(ds)) for i,m in enumerate(['roc_auc','log_loss'])]


def ridge_effects(d,y,cols,c,reps):
    # Same fixed full-cohort numerical scaling and full repository coding as V5.
    numeric=[v for v in cols if d[v].nunique()>1]
    if not numeric:
        return []
    a=d[numeric].astype(float); scale=a.std(ddof=0).to_numpy()
    z=(a-a.mean())/scale
    x=pd.concat([z,pd.get_dummies(d.Project,prefix='repo',dtype=float)],axis=1).to_numpy()
    def fit(ix):
        est=logistic(c).fit(x[ix],y[ix]); return est.coef_[0,:len(numeric)]/scale
    center=fit(np.arange(len(d)))
    vals=[]
    for ix in samples(d,y,reps):
        vals.append(fit(ix))
        if len(vals)%100==0 or len(vals)==reps:
            print(f'    coefficient bootstrap: {len(vals)}/{reps}',flush=True)
    require(len(vals)>0,'No valid coefficient bootstrap replicates')
    lo,hi=np.quantile(vals,[.025,.975],axis=0)
    return [dict(term=n,log_odds=center[i],odds_ratio=np.exp(center[i]),ci_low=np.exp(lo[i]),ci_high=np.exp(hi[i]),bootstrap_success=len(vals)) for i,n in enumerate(numeric)]


class Analysis:
    def __init__(self, boot, perf_boot, checkpoint_dir):
        self.boot=boot; self.perf_boot=perf_boot
        self.checkpoint_dir=checkpoint_dir
        checkpoint_dir.mkdir(parents=True,exist_ok=True)
        self.scores=[]; self.deltas=[]; self.intervals=[]; self.effects=[]; self.preds=[]; self.folds=[]; self.specs=[]
    def run(self,cohort,d,endpoint,models,contrasts,*,saved=None,effects=(),splits=None,alternate=None):
        # models: name -> (list of numeric features, C). alternate: model name -> same-key frame.
        cp=self.checkpoint_dir/(cohort+'.json')
        fields=['scores','deltas','intervals','effects','folds','specs']
        if cp.exists():
            saved_cp=json.loads(cp.read_text(encoding='utf-8'))
            for k in fields: getattr(self,k).extend(saved_cp[k])
            self.preds.append(pd.DataFrame(**saved_cp['pred']))
            print(f'Resumed {cohort}: restored completed cohort',flush=True)
            return
        counts={k:len(getattr(self,k)) for k in fields}
        begin=time.perf_counter()
        print(f'Starting {cohort}: {len(d)} rows, {len(models)} models',flush=True)
        d=d.reset_index(drop=True); alternate=alternate or {}
        y=(d.Type.eq('TYPE-V') if endpoint=='type_v' else d.Type.isin(v5.TYPES[2:])).astype(int).to_numpy()
        if splits is None:
            splits=splits_for(d,y,None if saved is None else saved.fold)
        fold=np.zeros(len(d),int)
        for i,(_,te) in enumerate(splits,1): fold[te]=i
        pred=d[KEY+['Type','patch_group']].copy(); pred['cohort']=cohort; pred['endpoint']=endpoint; pred['fold']=fold; pred['outcome']=y
        ps={}; scores={}
        for name,(cols,c) in models.items():
            print(f'  {cohort}/{name}: fitting or loading held-out predictions',flush=True)
            source=alternate.get(name,d).reset_index(drop=True)
            require(source[KEY].equals(d[KEY]), 'Model input row order mismatch')
            require(source[cols].notna().all().all(),f'Missing features: {cohort}/{name}')
            self.specs.append(dict(cohort=cohort,model=name,endpoint=endpoint,C=c,features=cols,source='V4' if name in alternate else 'V4.1',saved_v5=bool(saved is not None and name+'_probability' in saved)))
            if saved is not None and name+'_probability' in saved:
                p=saved[name+'_probability'].to_numpy(float)
            else:
                p=cv_binary(source,y,splits,cols,c)
            ps[name]=p; scores[name]=v5.metrics(y,p)
            self.scores.append(dict(cohort=cohort,endpoint=endpoint,model=name,C=c,n=len(d),groups=d.patch_group.nunique(),positives=int(y.sum()),**scores[name]))
            pred[name+'_probability']=p
            if name in effects:
                self.effects.extend(dict(cohort=cohort,endpoint=endpoint,model=name,C=c,n=len(d),**r) for r in ridge_effects(source,y,cols,c,self.boot))
        for base,added in contrasts:
            print(f'  {cohort}: {base} -> {added}, {self.perf_boot} paired draws',flush=True)
            delta={m:scores[added][m]-scores[base][m] for m in METRICS}
            self.deltas.append(dict(cohort=cohort,endpoint=endpoint,baseline=base,added=added,n=len(d),**delta))
            for m,point,lo,hi,k in paired_intervals(d,y,ps[base],ps[added],self.perf_boot):
                self.intervals.append(dict(cohort=cohort,endpoint=endpoint,baseline=base,added=added,metric=m,n=len(d),groups=d.patch_group.nunique(),delta=point,ci_low=lo,ci_high=hi,bootstrap_success=k,bootstrap_requested=self.perf_boot))
        self.preds.append(pred)
        for i,(tr,te) in enumerate(splits,1):
            self.folds.append(dict(cohort=cohort,endpoint=endpoint,fold=i,train_n=len(tr),test_n=len(te),train_positives=int(y[tr].sum()),test_positives=int(y[te].sum())))
        payload={k:getattr(self,k)[counts[k]:] for k in fields}
        payload['pred']=pred.to_dict(orient='split')
        tmp=cp.with_suffix('.tmp')
        tmp.write_text(json.dumps(payload),encoding='utf-8')
        tmp.replace(cp)
        print(f'Completed {cohort}: {len(d)} rows, {len(models)} models; {time.perf_counter()-begin:.1f}s (checkpoint saved)',flush=True)


def match_analysis(d,out):
    """Independent unit is original patch group; opposite-outcome pair means per group.
    No regression on tiny matched sample. Exact sign test descriptive/exploratory.
    """
    repeat=d[d.patch_group.duplicated(False)].copy()
    summary=[]; pairs=[]; group_rows=[]; stats=[]
    for endpoint in ['primary','type_v']:
        repeat['outcome']=(repeat.Type.eq('TYPE-V') if endpoint=='type_v' else repeat.code_adaptation).astype(int)
        for group,x in repeat.groupby('patch_group',sort=True):
            a=x[x.rq2_available]
            summary.append(dict(endpoint=endpoint,patch_group=group,n=len(x),available=len(a),types='|'.join(sorted(x.Type.unique())),binary_varies=x.outcome.nunique()>1,available_binary_varies=a.outcome.nunique()>1,releases='|'.join(sorted(x.Project.unique()))))
            if a.outcome.nunique()!=2: continue
            # Compare only across distinct target repositories/releases.
            local=[]
            for _,pos in a[a.outcome.eq(1)].iterrows():
                for _,neg in a[a.outcome.eq(0)].iterrows():
                    if pos.Project==neg.Project and pos.get('Backport Version','')==neg.get('Backport Version',''): continue
                    row=dict(endpoint=endpoint,patch_group=group,positive_project=pos.Project,negative_project=neg.Project,positive_type=pos.Type,negative_type=neg.Type,positive_backport=pos['Backport Commit'],negative_backport=neg['Backport Commit'])
                    row.update({m:float(pos[m]-neg[m]) for m in v5.DIV_RAW}); local.append(row); pairs.append(row)
            if local:
                group_rows.append(dict(endpoint=endpoint,patch_group=group,n_pairs=len(local),**{m:float(np.mean([r[m] for r in local])) for m in v5.DIV_RAW}))
        for m in v5.DIV_RAW:
            v=np.asarray([r[m] for r in group_rows if r['endpoint']==endpoint]); n=len(v)
            positive=int((v>1e-12).sum()); negative=int((v< -1e-12).sum()); ties=n-positive-negative
            stats.append(dict(endpoint=endpoint,metric=m,groups=n,positive=positive,negative=negative,ties=ties,median_difference=np.median(v) if n else np.nan,mean_difference=np.mean(v) if n else np.nan,sign_test_p=binomtest(positive,positive+negative,.5).pvalue if positive+negative else np.nan))
    pd.DataFrame(summary).to_csv(out/'matched_group_inventory.csv',index=False)
    pd.DataFrame(pairs,columns=['endpoint','patch_group','positive_project','negative_project','positive_type','negative_type','positive_backport','negative_backport']+v5.DIV_RAW).to_csv(out/'matched_pairs.csv',index=False)
    pd.DataFrame(group_rows,columns=['endpoint','patch_group','n_pairs']+v5.DIV_RAW).to_csv(out/'matched_group_differences.csv',index=False)
    table=pd.DataFrame(stats); table.to_csv(out/'matched_summary.csv',index=False)
    return pd.DataFrame(summary),table


def multiclass(d,patch,out):
    rows=[]; predictions=[]; diagnostics=[]
    for cohort,sub,sets in [('five_type_RQ1',d,{'M0':[],'M1':patch}),('five_type_RQ2',d[d.rq2_available],{'M1':patch,'M2':patch+v5.DIV})]:
        sub=sub.reset_index(drop=True); y=sub.Type.to_numpy(); labels=np.array(v5.TYPES)
        try: folds=splits_for(sub,y)
        except ValueError as e:
            diagnostics.append(dict(cohort=cohort,status='SKIPPED',reason=str(e))); continue
        diagnostics.append(dict(cohort=cohort,status='OK',reason=''))
        for name,cols in sets.items():
            p=np.full((len(sub),len(labels)),np.nan)
            for tr,te in folds:
                est=model(cols,1).fit(sub.iloc[tr],y[tr]); order=[list(est.classes_).index(k) for k in labels]; p[te]=est.predict_proba(sub.iloc[te])[:,order]
            require(np.isfinite(p).all(),'Invalid multiclass probabilities')
            pred=labels[p.argmax(axis=1)]
            # sklearn log_loss sorts labels internally; calculate in explicit TYPES order.
            ix=np.array([list(labels).index(k) for k in y]); ll=-np.log(np.clip(p[np.arange(len(y)),ix],1e-15,1)).mean()
            rows.append(dict(cohort=cohort,model=name,n=len(sub),groups=sub.patch_group.nunique(),macro_f1=f1_score(y,pred,labels=labels,average='macro',zero_division=0),balanced_accuracy=balanced_accuracy_score(y,pred),log_loss=ll))
            tmp=sub[KEY+['Type','patch_group']].copy(); tmp['cohort']=cohort; tmp['model']=name; tmp['fold']=0
            for i,(_,te) in enumerate(folds,1): tmp.iloc[te,tmp.columns.get_loc('fold')]=i
            tmp['predicted_type']=pred
            for j,k in enumerate(labels): tmp[k+'_probability']=p[:,j]
            predictions.append(tmp)
    table=pd.DataFrame(rows,columns=['cohort','model','n','groups','macro_f1','balanced_accuracy','log_loss']); table.to_csv(out/'multiclass_scores.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(out/'multiclass_diagnostics.csv',index=False)
    if predictions: pd.concat(predictions,ignore_index=True).to_csv(out/'multiclass_predictions.csv',index=False)
    return table


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=Path('results/enriched_dataset_full_v41.csv'))
    ap.add_argument('--v4-input',type=Path,default=Path('results/enriched_dataset_full_v4.csv'))
    ap.add_argument('--v5-dir',type=Path,default=Path('results/analysis_v5'))
    ap.add_argument('--output',type=Path,default=Path('results/analysis_v6'))
    ap.add_argument('--bootstrap',type=int,default=500,help='Coefficient cluster bootstrap repetitions')
    ap.add_argument('--performance-bootstrap',type=int,default=1000,help='Fixed out-of-fold prediction cluster bootstrap repetitions')
    ap.add_argument('--allow-other-size',action='store_true',help='Synthetic tests only')
    a=ap.parse_args(); require(min(a.bootstrap,a.performance_bootstrap)>=10,'At least ten repetitions')
    out=a.output.resolve(); require(out != a.v5_dir.resolve() and out not in [a.input.resolve().parent,a.v4_input.resolve().parent],'Use a separate V6 output directory')
    # Integrity check: the dataset and helper must be exactly the ones used for V5.
    manifest_path=a.v5_dir/'manifest.json'; pred_path=a.v5_dir/'cv_predictions.csv'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    require(manifest['input_sha256']==digest(a.input),'V4.1 differs from V5 manifest')
    require(manifest['script_sha256']==digest(v5.__file__),'V5 script differs from V5 manifest; restore the original script')
    versions={k:version(k) for k in ['numpy','pandas','scikit-learn','statsmodels','scipy','threadpoolctl']}
    version_diff={k:[manifest['versions'].get(k),v] for k,v in versions.items() if manifest['versions'].get(k)!=v}
    if version_diff: print('WARNING: library versions differ from V5:',version_diff,flush=True)
    d=v5.prepare(a.input,a.allow_other_size).reset_index(drop=True); old=v5.prepare(a.v4_input,a.allow_other_size)
    require(len(old)==len(d) and not old.duplicated(KEY).any(),'V4/V4.1 row mismatch')
    old=d[KEY].merge(old,on=KEY,how='left',validate='one_to_one')
    for c in ['Type','patch_group']+v5.PATCH+['no_java_files','new_java_file_fraction',v5.DIV[-1]]:
        if pd.api.types.is_numeric_dtype(d[c]): require(np.allclose(d[c],old[c],equal_nan=True),f'V4/V4.1 invariant changed: {c}')
        else: require(d[c].eq(old[c]).all(),f'V4/V4.1 invariant changed: {c}')
    r=d[d.rq2_available].reset_index(drop=True); full=r[r.complete_coverage].reset_index(drop=True)
    if not a.allow_other_size:
        require((len(d),len(r),len(full),d.patch_group.nunique())==(474,427,408,424),'Unexpected cohort sizes')
    saved=pd.read_csv(pred_path,dtype={k:str for k in KEY}); s1=align_saved(d,saved,'RQ1_all',['M0','M1']); s2=align_saved(r,saved,'RQ2_available',['M1','M2'])
    # Confirm that persisted predictions agree with persisted V5 metric table.
    v5_scores=pd.read_csv(a.v5_dir/'cv_model_comparison.csv')
    for sub,s,names,cohort in [(d,s1,['M0','M1'],'RQ1_all'),(r,s2,['M1','M2'],'RQ2_available')]:
        for n in names:
            check=v5_scores[v5_scores.cohort.eq(cohort)&v5_scores.model.eq(n)]
            require(len(check)==1,'Missing V5 score row')
            score=v5.metrics(sub.code_adaptation.to_numpy(),s[n+'_probability'].to_numpy())
            require(all(np.isclose(score[k],check.iloc[0][k],atol=1e-8) for k in METRICS),'V5 saved predictions do not reproduce saved scores')
    patch=v5.PATCH+(['no_java_files'] if d.no_java_files.any() else []); reduced=[x for x in patch if x!=v5.PATCH[2]]
    div=v5.DIV; whole,context,path=div
    require(patch==manifest['patch_predictors'] and div==manifest['divergence_predictors'],'V5 predictor mismatch')
    def spec(*cols,c=1.): return (list(cols),c)
    M0=spec(); M1=spec(*patch); M2=spec(*patch,*div)
    # Different code, inputs, settings, or library versions never reuse checkpoints.
    run_key=dict(script=digest(__file__),v5_script=digest(v5.__file__),
                 v41=digest(a.input),v4=digest(a.v4_input),manifest=digest(manifest_path),
                 predictions=digest(pred_path),scores=digest(a.v5_dir/'cv_model_comparison.csv'),
                 versions=versions,python=platform.python_version(),seed=SEED,
                 bootstrap=a.bootstrap,performance_bootstrap=a.performance_bootstrap,
                 allow_other_size=a.allow_other_size)
    signature=hashlib.sha256(json.dumps(run_key,sort_keys=True).encode()).hexdigest()
    checkpoint_dir=Path('.api_cache')/'v6_checkpoints'/signature
    print('V6 optimized bootstrap; checkpoint directory:',checkpoint_dir,flush=True)
    ana=Analysis(a.bootstrap,a.performance_bootstrap,checkpoint_dir)
    out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        # Existing V5 predictions for primary comparisons; all new models share saved folds.
        ana.run('RQ1_primary',d,'primary',{'M0':M0,'M1':M1,'M1_no_dirs':spec(*reduced)},[('M0','M1'),('M0','M1_no_dirs')],saved=s1,effects=['M1_no_dirs'])
        models={'M1':M1,'M2':M2,'M1_no_dirs':spec(*reduced),'M2_no_dirs':spec(*reduced,*div),
                'M1_whole':spec(*patch,whole),'M1_context':spec(*patch,context),'M1_path':spec(*patch,path),
                'M2_no_path':spec(*patch,whole,context),'M2_no_context':spec(*patch,whole,path),'M2_no_whole':spec(*patch,context,path)}
        contrasts=[('M1','M2'),('M1_no_dirs','M2_no_dirs'),('M1','M1_whole'),('M1','M1_context'),('M1','M1_path'),('M1_whole','M1_context'),('M1','M2_no_path'),('M2_no_context','M2'),('M2_no_whole','M2')]
        ana.run('RQ2_primary',r,'primary',models,contrasts,saved=s2,effects=['M2_no_dirs','M1_whole','M1_context','M2_no_path'])
        # Different cohorts obtain fresh grouped folds, identical within each comparison.
        ana.run('RQ2_complete_coverage',full,'primary',{'M1':M1,'M2':M2},[('M1','M2')],effects=['M2'])
        # V4 and V4.1 on identical rows, folds, controls and endpoint.
        mask=d.rq2_available & old.rq2_available
        common=d[mask].reset_index(drop=True); common_old=old[mask].reset_index(drop=True)
        require(len(common)>0,'No common V4/V4.1 RQ2 cohort')
        ana.run('RQ2_common_V4_V41',common,'primary',{'M1':M1,'M2_V4':M2,'M2_V41':M2},[('M1','M2_V4'),('M1','M2_V41'),('M2_V4','M2_V41')],alternate={'M2_V4':common_old},effects=['M2_V4','M2_V41'])
        # Endpoint sensitivity: TYPE-V vs all other categories, with fresh stratification.
        ana.run('RQ1_typeV',d,'type_v',{'M0':M0,'M1':M1},[('M0','M1')],effects=['M1'])
        ana.run('RQ2_typeV',r,'type_v',{'M1':M1,'M2':M2},[('M1','M2')],effects=['M2'])
        # Fixed alternative C values, not tuned/selected by held-out performance.
        for c in [.1,10.]:
            label=str(c).replace('.','p')
            ana.run('RQ1_C_'+label,d,'primary',{'M0':spec(c=c),'M1':spec(*patch,c=c)},[('M0','M1')],splits=splits_for(d,d.code_adaptation.to_numpy(),s1.fold),effects=['M1'])
            ana.run('RQ2_C_'+label,r,'primary',{'M1':spec(*patch,c=c),'M2':spec(*patch,*div,c=c)},[('M1','M2')],splits=splits_for(r,r.code_adaptation.to_numpy(),s2.fold),effects=['M2'])
        # Exploratory check of composition, motivated by observed missingness in V4.1.
        if d.new_java_file_fraction.notna().all():
            extra=patch+['new_java_file_fraction']
            ana.run('RQ1_new_files_exploratory',d,'primary',{'M1':M1,'M1_new':spec(*extra)},[('M1','M1_new')],saved=s1[['fold','M1_probability']],effects=['M1_new'])
            ana.run('RQ2_new_files_exploratory',r,'primary',{'M1_new':spec(*extra),'M2_new':spec(*extra,*div)},[('M1_new','M2_new')],splits=splits_for(r,r.code_adaptation.to_numpy(),s2.fold),effects=['M2_new'])
        inventory,matched=match_analysis(d,out)
        multi=multiclass(d,patch,out)
    scores=pd.DataFrame(ana.scores); delta=pd.DataFrame(ana.deltas); intervals=pd.DataFrame(ana.intervals); effects=pd.DataFrame(ana.effects)
    for name,frame in [('model_scores',scores),('model_deltas',delta),('paired_performance_intervals',intervals),('coefficient_sensitivity',effects),('fold_diagnostics',pd.DataFrame(ana.folds)),('heldout_predictions',pd.concat(ana.preds,ignore_index=True))]:
        frame.to_csv(out/(name+'.csv'),index=False)
    notes=['V6 robustness analyses specified after V5; exploratory/sensitivity, not independent confirmation.',
           'Performance bootstrap uses exact tie-aware weighted AUC and log loss, equivalent to duplicated sampled rows. Performance intervals resample original-patch clusters of fixed held-out predictions; conditional on fitted CV models and splits, not full training/split uncertainty. Negative log-loss delta is improvement.',
           'Coefficient intervals are for regularized estimates with fixed sample scaling; not classical significance tests. C alternatives not tuned.',
           'Matched analysis uses one mean contrast per discordant original patch; positive = outcome-1 backport has higher divergence (TYPE-III/IV/V for primary; TYPE-V for alternative). Target release differences remain confounders. No multiplicity adjustment; sign tests exploratory.',
           'Complete coverage refers to eligible files, not all affected files. RQ2 remains restricted to measurable historical Java divergence.',
           'Exploratory new_java_file_fraction measures files excluded for no original baseline (added, copied, or non-Java old path), not strictly newly created files.']
    metadata=dict(performance_bootstrap_algorithm='batched weighted binary AUC and log loss',checkpoint_signature=signature,script_sha256=digest(__file__),v5_script_sha256=digest(v5.__file__),v41_sha256=digest(a.input),v4_sha256=digest(a.v4_input),v5_manifest_sha256=digest(manifest_path),v5_predictions_sha256=digest(pred_path),v5_scores_sha256=digest(a.v5_dir/'cv_model_comparison.csv'),python=platform.python_version(),versions=versions,version_differences=version_diff,seed=SEED,bootstrap=a.bootstrap,performance_bootstrap=a.performance_bootstrap,rq1_n=len(d),rq2_n=len(r),complete_n=len(full),common_n=len(common),models=ana.specs,notes=notes)
    (out/'manifest.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    inv=inventory.groupby('endpoint').agg(repeated_groups=('patch_group','size'),discordant_groups=('binary_varies','sum'),available_discordant_groups=('available_binary_varies','sum')).reset_index() if not inventory.empty else inventory
    # Use long-format intervals for readable and unambiguous endpoints.
    summary=[f'RQ1 n={len(d)}; RQ2 n={len(r)}; complete n={len(full)}; common V4/V4.1 n={len(common)}',
             '--- Paired performance differences (added minus baseline; 95% conditional bootstrap intervals) ---\n'+intervals.drop(columns=['endpoint','bootstrap_requested']).round(4).to_string(index=False),
             '--- Selected adjusted effects (regularized) ---\n'+effects[effects.term.isin(div+['new_java_file_fraction'])].round(4).to_string(index=False),
             '--- Matched original patch inventory ---\n'+inv.to_string(index=False),
             '--- Matched differences (outcome 1 minus outcome 0, group-weighted) ---\n'+matched.round(4).to_string(index=False),
             '--- Five-category outcome sensitivity ---\n'+multi.round(4).to_string(index=False), '\n'.join(notes)]
    text='\n\n'.join(summary)+'\n'; (out/'summary.txt').write_text(text,encoding='utf-8'); print(text); print('Saved V6 outputs:',out)

if __name__=='__main__':
    main()
