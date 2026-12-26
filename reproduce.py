"""Validate released splits and optional local MAT inputs. Rebuild summaries and plots."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
out = root / 'generated'
out.mkdir(exist_ok=True)
meta = pd.read_csv(root / 'datasets.csv').set_index('dataset')
for d, row in meta.iterrows():
    m = np.loadtxt(root / 'splits' / (d+'.csv'), delimiter=',')
    assert m.shape == (row.samples,20) and np.isin(m,[0,1]).all()
    assert (m.sum(axis=0)==row.labeled).all()
    f = root / 'splits/ratios' / (d+'.csv')
    if f.exists():
        v = np.loadtxt(f,delimiter=',')
        assert v.shape == (row.samples,100) and np.isin(v,[0,1]).all()
    if len(sys.argv)>1:
        from scipy.io import loadmat
        a = loadmat(Path(sys.argv[1]) / (d+'.mat'))
        y = np.unique(a['gnd'].ravel(),return_inverse=True)[1].ravel()
        assert hashlib.sha256(a['fea'].astype('<f8').tobytes()).hexdigest()==row.feature_sha256,d
        assert hashlib.sha256((y+1).astype('<i8').tobytes()).hexdigest()==row.label_sha256,d
        for l in m.T:
            assert np.array_equal(np.bincount(y[l==1]),np.ceil(np.bincount(y)/10)),d

tables = {}
for f in sorted((root / 'results').glob('*.csv')):
    a = pd.read_csv(f)
    keys = [k for k in 'dataset method ratio noise n candidate prop_T alpha_multiplier iteration'.split() if k in a]
    if f.stem=='mechanism':
        keys.remove('n')
    assert not a.duplicated(keys+['seed']).any(), f
    assert set(a.seed)==set(range(20260627,20260647)) and set(a.dataset)<=set(meta.index)
    assert a.groupby(keys).size().eq(20).all(), f
    metrics = [k for k in 'ACC NMI Purity Fscore Precision Recall seconds objective peak_mib'.split() if k in a]
    if metrics:
        assert np.isfinite(a[metrics]).all().all()
        a.groupby(keys)[metrics].agg(['mean','std']).to_csv(out/(f.stem+'_summary.csv'))
    tables[f.stem] = a
    print(f.stem,len(a))
a = tables['main']
assert len(a)==2520 and a.method.nunique()==14
print(a[a.method=='BEC-NMF'].groupby('dataset').ACC.mean())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot(a,x,metrics,tag):
    for d,b in a.groupby('dataset'):
        fig,axs = plt.subplots(1,len(metrics),figsize=(12,5),squeeze=False)
        for ax,k in zip(axs[0],metrics):
            for i,(method,t) in enumerate(b.groupby('method')):
                z = t.groupby(x)[k].mean()
                ax.plot(z.index,z,marker='.',ls=['-','--',':'][i//7%3],label=method,
                        lw=2.5 if method=='BEC-NMF' else 1.2)
            ax.set(xlabel=x,ylabel=k,title=d)
        axs[0,-1].legend(loc='center left',bbox_to_anchor=(1,0.5),fontsize=8)
        fig.tight_layout()
        fig.savefig(out/(tag+'_'+d+'.pdf'),bbox_inches='tight')
        plt.close(fig)

plot(tables['label_ratio'],'ratio',['ACC','NMI'],'labels')
for noise,b in tables['noise'].groupby('noise'):
    plot(b,'ratio',['ACC','NMI'],noise)
plot(tables['iterations'].assign(method='BEC-NMF'),'iteration',['ACC','NMI','objective'],'iterations')
plot(tables['scale'],'n',['ACC','seconds','peak_mib'],'scale')
plot(tables['sensitivity'].rename(columns={'alpha_multiplier':'method'}),'prop_T',['ACC','NMI'],'sensitivity')
