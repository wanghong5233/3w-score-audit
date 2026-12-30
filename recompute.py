"""Reproduce Tables I and II, Fig. 1 intervals and the Fig. 2 example offline."""
from pathlib import Path
from hashlib import sha256
import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = ["DeepSeek", "Qwen", "Pointwise forest", "DeepSeek staged", "Qwen A",
         "Length and position", "Length only", "Always normal"]


def load():
    for line in (HERE/"SHA256SUMS").read_text("ascii").splitlines():
        expected, name = line.split("  ")
        payload = (HERE/name).read_bytes()
        # Git for Windows can check out text with CRLF. Preserve binary data.
        if name in {"README.md", "LICENSE", "recompute.py"}:
            payload = payload.replace(b"\r\n", b"\n")
        if sha256(payload).hexdigest() != expected:
            raise ValueError("File integrity check failed for "+name)
    with np.load(HERE/"counts.npz", allow_pickle=False) as data:
        d = {k:data[k] for k in data.files}
    h, p = d["truth"], d["pred"]
    assert h.shape == (1119,8,17) and p.shape == (5,1119,8,17)
    assert np.all(h>=0) and np.all(p>=0) and h.sum()==28843850
    assert np.all(p.sum(-1)==h.sum(-1)) and d["classes"][0]==0
    assert np.array_equal(np.bincount(d["fold"])[1:], [11,18,11])
    return d


def weights(h):
    n = h.sum((0,1))
    return (n>0) / (np.count_nonzero(n)*np.maximum(1,n))


def average(x,fold):
    return np.array([x[fold==f].mean(axis=0) for f in (1,2,3)])


def interval(x,fold):
    # A single index draw per well, shared across all metrics and predictors.
    x = np.asarray(x).reshape(len(fold), -1)
    rng = np.random.default_rng(20261219)
    samples = []
    for f in (1,2,3):
        idx = np.flatnonzero(fold==f)
        samples.append(x[rng.choice(idx,size=(2000,len(idx)))].mean(axis=1))
    draws = np.mean(samples,axis=0)
    return 100*np.column_stack([average(x,fold).mean(axis=0),
                                np.percentile(draws,[2.5,97.5],axis=0).T])


def bounds(d):
    h, owner, fold = d["truth"], d["well"], d["fold"]
    mixed = (h.sum(1)>0).sum(-1)>1
    rows = []
    # Eq. (6): maximum improvement from predicting one recording perfectly.
    extra = np.zeros(len(h))
    for w in range(40):
        t = h[owner==w]
        a = weights(t)
        def fixed(k):
            return (t.reshape(len(t),k,8//k,17).sum(2)*a).max(-1).sum()
        # Eq. (3) restricted to cuts at eighth boundaries. The final cut
        # includes the constant case. No ordered labels or supplied optima.
        left = np.cumsum(t, axis=1)*a
        right = left[:, -1:, :] - left
        restricted = (left.max(-1) + right.max(-1)).max(1).sum()
        total = left[:, -1, :]
        extra[owner==w] = total.sum(1) - total.max(1)
        assert fixed(2) <= restricted + 1e-12
        assert restricted <= d["switch"][w] + 1e-12
        rows.append([fixed(1),fixed(2),d["switch"][w],fixed(4),
                     (t[mixed[owner==w]].sum((0,1))*a).sum(),restricted])
    upper = average(np.array(rows),fold)
    print("Table I     folds 1, 2, 3 (%)      above")
    print("Mixed records", np.bincount(fold[owner[mixed]])[1:], "requests",h[mixed].sum())
    print("Mixed weight", (100*upper[:,4]).round(2))
    for i,name in enumerate(["Constant","Midpoint","One switch*","Quarters"]):
        above = d["scores"]>upper[d["public_fold"]-1,i]+1e-9
        print(name,(100*upper[:,i]).round(2), int(above.sum()),"/",len(above))
    print("Astra", (100*d["astra"]).round(2), "delta (pp)",(100*(d["astra"]-upper[:,0])).round(2))
    print("*Exact arbitrary-cut optima are supplied per well.")
    peak = np.array([d["scores"][d["public_fold"]==f].max() for f in (1,2,3)])
    print("Independent check: cut at an eighth boundary (%)", (100*upper[:,5]).round(2))
    print("Highest public score by fold (%)", (100*peak).round(2))
    assert np.all(peak < upper[:,5])
    gains = np.sort(extra[fold[owner]==3])[::-1] / np.count_nonzero(fold==3)
    ceilings = upper[2,0] + np.r_[0., np.cumsum(gains)]
    minimum = np.flatnonzero(ceilings+1e-12 >= d["astra"][2])[0]
    print("Fold 3 ceiling with one perfect recording (%)", round(100*ceilings[1],2),
          "minimum changing recordings for Astra", int(minimum))
    assert minimum == 2
    return upper[:,0]


def controls(d):
    # Use the other two held-out folds as the development pool for each fold.
    h = d["truth"]
    sizes = h.sum((1,2))
    pred = np.zeros((3,*h.shape), dtype=np.int64)
    f = d["fold"][d["well"]]
    for i,n in enumerate(sizes):
        train = np.flatnonzero(f!=f[i])
        dist = np.abs(sizes[train]-n)
        pooled = h[train[dist==dist.min()]].sum(0)
        label = pooled.argmax(1)
        pred[0,i,np.arange(8),label] = h[i].sum(1)
        pred[1,i,:,pooled.sum(0).argmax()] = h[i].sum(1)
        pred[2,i,:,0] = h[i].sum(1)
    return pred


def evaluate(d,m,p):
    result = []
    for w in range(40):
        mask = d["well"]==w
        h, q = d["truth"][mask], p[mask]
        total = h.sum((0,1))
        a = weights(h)
        if m<5:
            hits = d["hits"][m,w,0]
            drop = (hits-d["hits"][m,w,1:].mean(0))@a
            flip = d["flips"][m,w].mean()/total.sum()
        else:
            hits = (h*(q>0)).sum((0,1))
            drop = flip = 0.
        assert np.all(hits<=np.minimum(total,q.sum((0,1))))
        # All correct normals are true negatives in the binary task.
        n0, n1 = total[0], total[1:].sum()
        tp = n1 - (q[:,:,0].sum()-hits[0])
        assert 0<=tp<=n1
        binary = np.mean([k/n for k,n in [(hits[0],n0),(tp,n1)] if n])
        def expected(t,v):
            size = t.sum(-1,keepdims=True)
            return (t*(v/np.maximum(size,1))).reshape(-1,17).sum(0)
        c = a*(hits-expected(h.sum(1),q.sum(1)))
        fine = a@(hits-expected(h,q))
        result.append([hits@a,c.sum(),fine,c[0],c[1:].sum(),binary,drop,flip])
    return np.array(result)


def report(d):
    fold = d["fold"]
    constant = bounds(d)
    x = [evaluate(d,m,p) for m,p in enumerate([*d["pred"],*controls(d)])]
    print("\nTable II      B1 B2 B3 mean | G1 by fold and mean | normal other G8 binary drop flip")
    def fmt(vals):
        return " ".join(f"{v*100:.2f}" for v in vals)
    for i in [0,1,2,5,6,7,None,3,4]:
        if i is None:
            ref = d["reference"]
            print("Reference forest",fmt([*ref,ref.mean()]),"remaining values unavailable")
            continue
        f = average(x[i],fold)
        if i in (0,1):
            assert np.all(f[:,0] < constant) and np.all(f[:,1] > 0)
        a = f.mean(0)
        print(NAMES[i],fmt([*f[:,0],a[0],*f[:,1],a[1],a[3],a[4],a[2],*a[5:]]))
    print("\nFig. 1 differences (pp) versus pointwise forest. Each row gives mean, 2.5%, 97.5%.")
    for i in (0,1):
        print(NAMES[i],"B, G1, G8\n",interval(x[i][:,:3]-x[2][:,:3],fold).round(2))
        print("Own G1, G8, other\n",interval(x[i][:,[1,2,4]],fold).round(2))
    print("DeepSeek minus Qwen G1",interval(x[0][:,1]-x[1][:,1],fold).round(2))
    w = d["example"].item()
    sel = d["well"]==w
    assert sel.sum()==1 and fold[w]==1
    truth = d["truth"][sel].sum((0,1))
    pred = d["pred"][3,sel].sum((0,1))
    nonzero = lambda v: {int(k):int(n) for k,n in zip(d["classes"],v) if n}
    print("\nFig. 2 class counts",nonzero(truth),nonzero(pred))
    print("Staged B, P1, G1",fmt([x[3][w,0],x[3][w,0]-x[3][w,1],x[3][w,1]]))
    print("Always normal B, G1",fmt(x[7][w,:2]))
    print("Correct abnormal labels",int(d["hits"][3,w,0,1:].sum()))
    print("Abnormal recall (%)",fmt([1-(pred[0]-d["hits"][3,w,0,0])/truth[1:].sum()]))
    np.testing.assert_allclose(average(x[0],fold).mean(0)[1]*100,10.77,atol=0.005,rtol=0)
    np.testing.assert_allclose(average(x[1],fold).mean(0)[1]*100,7.66,atol=0.005,rtol=0)
    np.testing.assert_allclose(interval(x[0][:,1]-x[1][:,1],fold)[0],
                               [3.11,-2.43,8.98],atol=0.005,rtol=0)
    print("OK. Units are percent for rates and percentage points for differences.")


if __name__ == "__main__":
    report(load())
