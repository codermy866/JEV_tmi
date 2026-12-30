"""Source fitted common fields. Codes are tokens, never additional diagnoses."""
import re
import unicodedata
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def clean(v):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC',str(v)).upper())


def features(rows):
    answer = []
    for row in rows:
        try:
            age = float(row['age'])
        except (ValueError,TypeError):
            age = np.nan
        if not 0 < age < 120:
            age = np.nan
        h,t = clean(row['hpv']),clean(row['tct']).replace('-','').replace('_','')
        if h in ('MISSING','未查','无','/', 'NAN','NONE','','未做','UNKNOWN'):
            code = 0
        elif h in ('-','(-)','阴性','NEG','NEGATIVE'):
            code = 1
        elif re.search(r'(?<!\d)(16|18)(?!\d)',h):
            code = 2
        else:
            code = 3
        values = ['NILM','ASCUS','LSIL','ASCH','HSIL','AGC']
        answer.append([age, float(np.isnan(age))] + [float(code==k) for k in range(4)]
                      + [float(t==v) for v in values] + [float(t not in values)])
    return np.array(answer)


def predict(x,y,tr,query):
    # Imputation, scaling and prediction fitted only on the specified train set.
    median = np.nanmedian(x[tr,0])
    x = np.nan_to_num(x,nan=median)
    query = np.nan_to_num(query,nan=median)
    scale = StandardScaler().fit(x[tr])
    clf = LogisticRegression(C=.03,max_iter=1000).fit(scale.transform(x[tr]),y[tr])
    return clf.decision_function(scale.transform(query))


def offset(x,y,tr):
    pred = predict(x,y,tr,x)
    for a,b in StratifiedKFold(5,shuffle=True,random_state=416).split(tr,y[tr]):
        pred[tr[b]] = predict(x,y,tr[a],x[tr[b]])
    assert np.isfinite(pred).all()
    return pred
