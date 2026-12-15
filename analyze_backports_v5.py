"""V5: reproducible local analysis of JavaBackports (474-instance release).
Primary endpoint: TYPE III/IV/V vs I/II. No API requests or input modifications.
Predictions use fixed L2 logistic regression and identical grouped CV folds per
cohort. Adjusted associations use unpenalized binomial GLM with patch-clustered
SEs when estimable; ridge bootstrap intervals are reported separately for all
models and are useful if unpenalized models are unstable.
"""
import argparse
import hashlib
import json
import platform
import warnings
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.sm_exceptions import PerfectSeparationError
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss,
                             f1_score, balanced_accuracy_score, brier_score_loss)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
TYPES = ['TYPE-I', 'TYPE-II', 'TYPE-III', 'TYPE-IV', 'TYPE-V']
KEY = ['Project', 'Original Commit', 'Backport Commit']
COUNTS = ['lines_changed', 'files_changed', 'directories_changed']
PATCH = ['log2_lines_plus1', 'log2_files_plus1', 'log2_dirs_plus1', 'test_fraction_per_0p1']
DIV_RAW = ['mean_line_divergence', 'mean_context_divergence', 'target_path_404_fraction']
DIV = ['whole_div_per_0p1', 'context_div_per_0p1', 'path_missing_per_0p1']
DESC = COUNTS + ['java_files_changed', 'java_directories_changed', 'test_java_file_fraction',
                 'new_java_file_fraction', 'mean_line_divergence', 'max_line_divergence',
                 'mean_context_divergence', 'max_context_divergence', 'target_path_404_fraction',
                 'comparison_coverage', 'context_comparison_coverage']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare(path, allow_other_size=False):
    d = pd.read_csv(path, dtype={k: str for k in KEY + ['Type']})
    needed = set(KEY + ['Type', 'rq1_status', 'rq2_status', 'context_status',
                       'new_java_files_excluded', 'all_four_verified'] +
                 [c for c in DESC if c != 'new_java_file_fraction'])
    require(not (needed - set(d)), f'Missing columns: {sorted(needed - set(d))}')
    require(not d[KEY + ['Type']].isna().any().any(), 'Missing identifiers or labels')
    require(not d.duplicated(KEY).any(), 'Duplicate observation identifiers')
    require(set(d.Type) == set(TYPES), 'Unexpected or missing Type categories')
    require(d.rq1_status.eq('OK').all(), 'Not all RQ1 rows successful')
    require(d.all_four_verified.astype(str).str.lower().eq('true').all(), 'Unverified commits')
    if not allow_other_size:
        require(len(d) == 474, 'Expected 474 observations; use assigned dataset')
        require(d.Type.value_counts().reindex(TYPES).tolist() == [50,264,15,20,125], 'Unexpected type counts')
    numeric = [c for c in DESC if c != 'new_java_file_fraction'] + ['new_java_files_excluded']
    for c in numeric:
        d[c] = pd.to_numeric(d[c], errors='raise')
        require(not np.isinf(d[c]).any(), f'Infinite value: {c}')
        require(d[c].dropna().ge(0).all(), f'Negative value: {c}')
    fractions = [c for c in numeric if any(s in c for s in ('fraction','divergence','coverage'))]
    for c in fractions:
        require(d[c].dropna().le(1+1e-10).all(), f'Value above 1: {c}')
    require(not d[COUNTS+['java_files_changed','java_directories_changed']].isna().any().any(), 'Missing patch counts')
    require(d.files_changed.ge(d.java_files_changed).all(), 'Java count exceeds all-file count')
    require(d.files_changed.ge(d.directories_changed).all(), 'Directory count exceeds file count')
    require(not (d.test_java_file_fraction.isna() & d.java_files_changed.gt(0)).any(), 'Missing test fraction despite Java files')
    d['project_family'] = d.Project.where(~d.Project.str.startswith('jdk'), 'OpenJDK')
    d['patch_group'] = d.project_family + ':' + d['Original Commit'].str.lower()
    d['code_adaptation'] = d.Type.isin(TYPES[2:]).astype(int)
    d['new_java_file_fraction'] = d.new_java_files_excluded / d.java_files_changed.replace(0, np.nan)
    # The numerator is no-baseline Java files (usually additions); retained for exploration only.
    require(d.new_java_file_fraction.dropna().between(0,1).all(), 'Invalid new-file fraction')
    for c, name in zip(COUNTS, PATCH[:3]):
        d[name] = np.log2(d[c]+1)
    # If non-Java-only observations exist, encode test fraction as zero plus an indicator.
    # This avoids equating undefined test composition with observed zero.
    d['no_java_files'] = d.java_files_changed.eq(0).astype(int)
    d[PATCH[3]] = d.test_java_file_fraction.fillna(0)*10
    for c, name in zip(DIV_RAW,DIV):
        d[name] = d[c]*10
    d['rq2_available'] = (d.rq2_status.eq('OK') & d.context_status.eq('OK') &
                          d[DIV].notna().all(axis=1))
    d['complete_coverage'] = d.comparison_coverage.eq(1) & d.context_comparison_coverage.eq(1)
    return d


def describe(d):
    rows = []
    for cohort, sub in [('all',d), ('rq2_available',d[d.rq2_available])]:
        for label, x in [('ALL',sub)] + list(sub.groupby('Type',sort=False)):
            for col in DESC:
                v = x[col].dropna()
                rows.append(dict(cohort=cohort, adaptation_type=label, metric=col,
                                 n=len(v), missing=len(x)-len(v), median=v.median(),
                                 q1=v.quantile(.25), q3=v.quantile(.75), min=v.min(), max=v.max()))
    return pd.DataFrame(rows)


def folds_for(d):
    y = d.code_adaptation.to_numpy()
    g = d.patch_group.to_numpy()
    splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(d,y,g))
    seen = np.zeros(len(d),dtype=int)
    for tr,te in splits:
        require(not set(g[tr]) & set(g[te]), 'Group leakage')
        require(len(np.unique(y[tr]))==2 and len(np.unique(y[te]))==2, 'Fold missing class')
        seen[te]+=1
    require((seen==1).all(),'Invalid fold coverage')
    return splits


def metrics(y,p):
    pred=(p>=.5).astype(int)
    return dict(roc_auc=roc_auc_score(y,p), average_precision=average_precision_score(y,p),
                log_loss=log_loss(y,p,labels=[0,1]), macro_f1=f1_score(y,pred,average='macro',zero_division=0),
                balanced_accuracy=balanced_accuracy_score(y,pred), brier=brier_score_loss(y,p))


def prediction_model(cols):
    transforms=[('repo',OneHotEncoder(handle_unknown='ignore'),['Project'])]
    if cols:
        transforms.append(('numeric',StandardScaler(),cols))
    return make_pipeline(ColumnTransformer(transforms),LogisticRegression(C=1.0,solver='lbfgs',max_iter=3000))


def cross_validate(d, cohort, models):
    y=d.code_adaptation.to_numpy()
    splits=folds_for(d)
    scores=[]; fold_scores=[]; pred=d[KEY+['Type','patch_group','code_adaptation']].copy()
    pred['cohort']=cohort
    pred['fold']=0
    for i,(_,te) in enumerate(splits,1):
        pred.iloc[te,pred.columns.get_loc('fold')]=i
    for name,cols in models.items():
        p=np.full(len(d),np.nan)
        for i,(tr,te) in enumerate(splits,1):
            model=prediction_model(cols)
            model.fit(d.iloc[tr],y[tr]); p[te]=model.predict_proba(d.iloc[te])[:,1]
            fold_scores.append(dict(cohort=cohort, model=name,fold=i,n=len(te),**metrics(y[te],p[te])))
        require(np.isfinite(p).all(),'Nonfinite predictions')
        pred[name+'_probability']=p
        scores.append(dict(cohort=cohort, model=name,n=len(d),groups=d.patch_group.nunique(),**metrics(y,p)))
    return scores,fold_scores,pred


def design(d,cols):
    repos=pd.get_dummies(d.Project,prefix='repo',dtype=float,drop_first=True)
    x=pd.concat([d[cols].astype(float),repos],axis=1)
    return x.loc[:,x.nunique()>1]


def adjusted_glm(d,cohort,name,cols):
    x=sm.add_constant(design(d,cols),has_constant='add'); y=d.code_adaptation
    diagnostic=dict(cohort=cohort,model=name,n=len(d),groups=d.patch_group.nunique(),
                    predictors=x.shape[1]-1, rank=int(np.linalg.matrix_rank(x)),status='OK',detail='')
    try:
        if diagnostic['rank']<x.shape[1]:
            raise ValueError('Rank deficient design')
        if d.groupby('Project').code_adaptation.nunique().eq(1).any():
            raise ValueError('At least one repository has only one outcome; fixed effects may separate')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fit=sm.GLM(y,x,family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':d.patch_group},maxiter=200)
        if not fit.converged or not np.isfinite(fit.params).all() or not np.isfinite(fit.bse).all() or (fit.bse<=0).any() or any('separation' in str(w.message).lower() for w in caught):
            raise ValueError('Unstable or nonconvergent fit')
        ci=fit.conf_int(alpha=.05)
        if (fit.params.abs()>20).any() or (ci.abs()>50).any():
            raise ValueError('Extreme coefficients or intervals; possible quasi-separation')
        diagnostic['detail']='; '.join(str(w.message) for w in caught)
        rows=[dict(cohort=cohort,model=name,term=c,log_odds=fit.params[c],odds_ratio=np.exp(fit.params[c]),
                   ci_low=np.exp(ci.loc[c,0]),ci_high=np.exp(ci.loc[c,1]),p_value=fit.pvalues[c]) for c in x.columns]
        return rows,diagnostic
    except (ValueError,np.linalg.LinAlgError,RuntimeError,OverflowError,PerfectSeparationError) as exc:
        diagnostic.update(status='UNSTABLE',detail=str(exc))
        return [],diagnostic


def ridge_bootstrap(d,cohort,name,cols,reps):
    # Full repository one-hot coding; numeric scaling fixed to the analytical sample
    # for comparable coefficient units across resamples. CV uses fold-only scaling.
    x0=d[cols].astype(float)
    numeric=[c for c in cols if x0[c].nunique()>1]
    scale=x0[numeric].std(ddof=0).to_numpy() if numeric else np.array([])
    z=(x0[numeric]-x0[numeric].mean())/scale if numeric else x0[numeric]
    x=pd.concat([z,pd.get_dummies(d.Project,prefix='repo',dtype=float)],axis=1).to_numpy()
    y=d.code_adaptation.to_numpy()
    groups=[np.array(ix) for ix in d.groupby('patch_group',sort=True).indices.values()]
    def fit(ix):
        clf=LogisticRegression(C=1.0,solver='lbfgs',max_iter=3000).fit(x[ix],y[ix])
        return clf.coef_[0,:len(numeric)]/scale
    center=fit(np.arange(len(d)))
    rng=np.random.default_rng(SEED); values=[]
    for _ in range(reps):
        ix=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
        if len(np.unique(y[ix]))==2:
            values.append(fit(ix))
    bounds=np.quantile(values,[.025,.975],axis=0) if values else np.full((2,len(numeric)),np.nan)
    return [dict(cohort=cohort,model=name,term=c,log_odds=center[i],odds_ratio=np.exp(center[i]),
                 ci_low=np.exp(bounds[0,i]),ci_high=np.exp(bounds[1,i]),bootstrap_success=len(values),
                 bootstrap_requested=reps) for i,c in enumerate(numeric)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('results/enriched_dataset_full_v41.csv'))
    p.add_argument('--output',type=Path,default=Path('results/analysis_v5'))
    p.add_argument('--bootstrap',type=int,default=500)
    p.add_argument('--allow-other-size',action='store_true',help='For synthetic tests only')
    a=p.parse_args(); require(a.bootstrap>=10,'At least 10 bootstrap replicates required')
    d=prepare(a.input,a.allow_other_size); out=a.output; out.mkdir(parents=True,exist_ok=True)
    r2=d[d.rq2_available].reset_index(drop=True); d=d.reset_index(drop=True)
    require(len(r2)>0,'No eligible RQ2 rows')
    if not a.allow_other_size:
        require(d.patch_group.nunique()==424,'Expected 424 patch groups')
        require(len(r2)==427,'Expected 427 available RQ2 rows; check missing values and statuses')
    patch=PATCH+(['no_java_files'] if d.no_java_files.any() else [])
    modelsets=[('RQ1_all',d,{'M0':[],'M1':patch}),('RQ2_available',r2,{'M1':patch,'M2':patch+DIV})]
    describe(d).to_csv(out/'descriptive_statistics.csv',index=False)
    d[DESC].corr(method='spearman').to_csv(out/'spearman_correlations_all.csv')
    r2[DESC].corr(method='spearman').to_csv(out/'spearman_correlations_rq2.csv')
    pd.crosstab(d.Type,d.rq2_status,margins=True).to_csv(out/'missingness_by_type.csv')
    pd.crosstab(d.Project,d.rq2_status,margins=True).to_csv(out/'missingness_by_project.csv')
    pd.crosstab(d.Project,d.code_adaptation,margins=True).to_csv(out/'outcome_by_repository.csv')
    scores=[]; fs=[]; predictions=[]; assoc=[]; diagnostics=[]; ridge=[]; vifs=[]
    with threadpool_limits(limits=1):
        for cohort,sub,models in modelsets:
            print(f'Analyzing {cohort}: {len(sub)} rows, {sub.patch_group.nunique()} original patch groups',flush=True)
            s,f,pr=cross_validate(sub,cohort,models); scores+=s; fs+=f; predictions.append(pr)
            for name,cols in models.items():
                rr,dd=adjusted_glm(sub,cohort,name,cols); assoc+=rr; diagnostics.append(dd)
                if cols:
                    ridge+=ridge_bootstrap(sub,cohort,name,cols,a.bootstrap)
                x=sm.add_constant(design(sub,cols),has_constant='add')
                for c in cols:
                    if c in x:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            vifs.append(dict(cohort=cohort,model=name,term=c,vif=variance_inflation_factor(x.to_numpy(),x.columns.get_loc(c))))
            print(f'Completed {cohort}',flush=True)
    score=pd.DataFrame(scores); score.to_csv(out/'cv_model_comparison.csv',index=False)
    pd.DataFrame(fs).to_csv(out/'cv_fold_metrics.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(out/'cv_predictions.csv',index=False)
    pd.DataFrame(assoc,columns=['cohort','model','term','log_odds','odds_ratio','ci_low','ci_high','p_value']).to_csv(out/'adjusted_glm_effects.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(out/'glm_diagnostics.csv',index=False)
    pd.DataFrame(ridge).to_csv(out/'ridge_bootstrap_effects.csv',index=False)
    pd.DataFrame(vifs).to_csv(out/'vif.csv',index=False)
    manifest=dict(input=str(a.input),input_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),python=platform.python_version(),
                  versions={k:version(k) for k in ['numpy','pandas','scikit-learn','statsmodels','scipy','threadpoolctl']},
                  seed=SEED,bootstrap=a.bootstrap,cv_folds=5,ridge_C=1.0,threshold=.5,patch_predictors=patch,
                  divergence_predictors=DIV,endpoint='TYPE-III/IV/V=1; TYPE-I/II=0',
                  group='project_family + original SHA',rq1_n=len(d),rq2_n=len(r2),
                  rq2_complete_coverage=int(r2.complete_coverage.sum()),
                  note='Bootstrap intervals for penalized estimates conditional on scaling; no formal hypothesis tests for ridge. CV is internal, not external or prospective. No model selection by observed outcomes.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    summary=[]
    summary.append(f'RQ1 n={len(d)}; RQ2 n={len(r2)}; complete coverage both={r2.complete_coverage.sum()}')
    summary.append(f'Original patch groups={d.patch_group.nunique()}; no Java files={d.no_java_files.sum()}')
    summary.append('--- CV model comparison (pooled held-out predictions) ---\n'+score.round(4).to_string(index=False))
    for cohort,base,added in [('RQ1_all','M0','M1'),('RQ2_available','M1','M2')]:
        s=score[score.cohort.eq(cohort)].set_index('model')
        delta=s.loc[added,['roc_auc','average_precision','log_loss','macro_f1','balanced_accuracy','brier']]-s.loc[base,['roc_auc','average_precision','log_loss','macro_f1','balanced_accuracy','brier']]
        summary.append(f'{cohort}: {added} minus {base}\n'+delta.round(4).to_string())
    summary.append('--- GLM diagnostics ---\n'+pd.DataFrame(diagnostics).to_string(index=False))
    summary.append('--- Adjusted unpenalized GLM effects (cluster robust intervals) ---\n'+pd.DataFrame(assoc).round(4).to_string(index=False))
    summary.append('--- Penalized effects (patch-cluster bootstrap intervals) ---\n'+pd.DataFrame(ridge).round(4).to_string(index=False))
    summary.append('--- VIF ---\n'+pd.DataFrame(vifs).round(3).to_string(index=False))
    text='\n\n'.join(summary)+'\n'; (out/'summary.txt').write_text(text,encoding='utf-8')
    print(text); print(f'Saved V5 outputs: {out.resolve()}')

if __name__=='__main__':
    main()
