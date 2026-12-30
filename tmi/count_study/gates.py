"""Evaluate the locked research gates from deidentified aggregate files."""
from pathlib import Path
import numpy as np
import pandas as pd

D = Path('results/count_v1')


def table(name):
    t = pd.read_csv(D / (name + '.csv'))
    assert not t.isna().any().any() and np.isfinite(t.select_dtypes('number')).all().all()
    return t


def run():
    pairs = table('paired')
    mech = table('mechanism').set_index('method')
    centers = table('centers').set_index(['method','center'])
    locked = table('locked').set_index('outer')
    inner = table('inner')
    checks = []

    def check(group, name, value, predicate, limit):
        good = value < limit if predicate == '<' else value > limit if predicate == '>' else value >= limit
        checks.append(dict(family=group,test=name,value=value,comparison=predicate,
                           limit=limit,passed=good))

    for hospital, row in locked.iterrows():
        src = inner[inner.outer==hospital]
        assert not (src.held==hospital).any()
        g = src.groupby('method')[['auc','nll']].mean()
        floor = g.loc['R4','auc'] - .005
        target = g.loc[['R4','Prior','Risk'],'nll'].min() - .005
        passed = g.loc['Total','auc'] >= floor and g.loc['Total','nll'] <= target
        assert row.choice == ('Total' if passed else 'R4')
        np.testing.assert_allclose(centers.loc[('Fallback',hospital)].to_numpy(),
                                   centers.loc[(row.choice,hospital)].to_numpy())
    p = pairs[pairs.method=='Total'].set_index(['ref','metric'])
    check('efficacy','auc_bound',p.loc[('R4','auc'),'low'],'>',-.005)
    for ref in ('R4','Prior','Risk','R4Platt','Weight','ShuffleT'):
        group = 'mechanism' if ref=='ShuffleT' else 'efficacy'
        check(group, 'nll_diff_'+ref,p.loc[(ref,'nll'),'diff'],'<',0.)
        check(group, 'nll_holm_'+ref,p.loc[(ref,'nll'),'holm'],'<',.05)
    check('mechanism','midpoint_diff',p.loc[('ShuffleT','mid_sd'),'diff'],'<',0.)
    check('mechanism','midpoint_holm',p.loc[('ShuffleT','mid_sd'),'holm'],'<',.05)
    for m in ('R4','ShuffleT'):
        check('mechanism','two_hospitals_'+m,mech.loc['Total','full_abs']-mech.loc[m,'full_abs'],'<',0.)
    d = centers.loc['Total'] - centers.loc['R4']
    for k in ['se','sp']:
        check('transfer','min_change_'+k,d[k].min(),'>=',-.02)
    assert pairs.groupby('family').size().to_dict() == dict(efficacy=5,mechanism=4,transfer=3,descriptive=10)
    result = pd.DataFrame(checks)
    print(result.to_string(index=False))
    out = D/'gates.csv'
    data = result.to_csv(index=False)
    if out.exists():
        assert out.read_text() == data
    else:
        out.write_text(data)
    # Every nonnumeric public field has a constrained vocabulary.
    safe = {'outer','held','choice','method','center','first','second','excluded','stage',
            'metric','ref','family','held_a','held_b','test','comparison'}
    for file in D.glob('*.csv'):
        t = table(file.stem)
        for name, col in t.select_dtypes('object').items():
            assert name in safe and col.str.fullmatch('[A-Za-z0-9_<>.=]+').all(), (file,name)
    print('all public aggregate tables checked')


if __name__ == '__main__':
    run()
