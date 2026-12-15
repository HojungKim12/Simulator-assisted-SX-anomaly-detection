"""Validation FAR calibration and reporting of monitoring performance."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


def operating_points(curve, goal, zero):
    """Recreate published matched points from independently saved validation counts."""
    if not 0<goal<=len(curve)//100 or not curve[goal-1]>curve[goal]:
        raise ValueError("Validation count unavailable under the paper protocol")
    return [(0,zero),(1,float((curve[goal-1]+curve[goal])/2))]


def validation_targets(curve, zero, goals, study, model, seed):
    """Return (target %, multiplier, attained validation count) for the B3 rule."""
    if goals is not None:
        goal = int(goals[study].loc[(model, str(seed)), "points"])
        return [(level, m, goal if level else 0)
                for level, m in operating_points(curve, goal, zero)]

    # curve is the descending list of per-minute critical B3 multipliers.
    # A minute is flagged when its critical multiplier strictly exceeds m.
    if not len(curve) or np.isnan(curve).any() or np.isposinf(curve).any():
        raise ValueError("Invalid normal-validation B3 breakpoints")
    cutoff = max(0.0, float(curve[len(curve) // 100]))
    count = int(np.count_nonzero(curve > cutoff))
    if count == 0:
        multiplier = zero
    elif cutoff == 0:
        multiplier = 0.0
    else:
        upper = float(curve[count - 1])
        middle = cutoff + (upper - cutoff) / 2
        multiplier = middle if middle < upper else cutoff
    return [(0, zero, 0), (1, multiplier, count)]


def ranking(scores, bounds, t, held, mask):
    keep=mask & held.group.ne("temporary").to_numpy()[:,None]
    truth=(t>=held.onset.fillna(np.inf).to_numpy()[:,None])[keep]
    score=(scores/bounds).max(axis=-1)[keep]
    return dict(AUROC=roc_auc_score(truth,score),AUPRC=average_precision_score(truth,score))


def group_stats(f, hit, delay, temp):
    detected=f[hit].notna()
    return dict(detected=int(detected.sum()),delay=f[delay].mean(),
        persistent_detected=int((detected&~temp).sum()),persistent_delay=f.loc[~temp,delay].mean(),
        temporary_detected=int((detected&temp).sum()),temporary_delay=f.loc[temp,delay].mean())

def breakpoints(chart,mean,sd,times):
    phase=(times>=200).astype(int)
    standardized=(chart-mean[phase])/sd[phase]
    triples=np.minimum(np.minimum(standardized[:,:-2],standardized[:,1:-1]),standardized[:,2:]).max(axis=-1)
    triples[:,np.diff(times[:-1])!=1]=-np.inf
    triples[:,np.diff(times[1:])!=1]=-np.inf
    critical=np.full(chart.shape[:2],-np.inf)
    for i in range(3):np.maximum(critical[:,i:i+triples.shape[1]],triples,out=critical[:,i:i+triples.shape[1]])
    return np.sort(critical.ravel())[::-1].copy()


def zero_sigma(c):
    def count(m):return np.count_nonzero(c>m)
    lo,hi=0.,10.
    if count(hi)==0:return hi
    if count(lo)==0:return lo
    while count(hi)>0:hi*=2
    for _ in range(32):
        mid=(lo+hi)/2
        if count(mid)>0:lo=mid
        else:hi=mid
    return hi


def negative_metrics(flags, starts, negatives, prefix):
    points = int(negatives.sum())
    count = int(flags[negatives].sum())
    events = int(starts[negatives].sum())
    return {f"{prefix}_points": points, f"{prefix}_fp": count, f"{prefix}_far": count / points,
            f"{prefix}_events": events, f"{prefix}_hours": points / 60,
            f"{prefix}_events_per_hour": events * 60 / points}

def point_counts(truth,flags):
    return dict(TP=int((truth&flags).sum()),FP=int((~truth&flags).sum()),FN=int((truth&~flags).sum()),TN=int((~truth&~flags).sum()))


def metric_row(truth,flags,score):
    counts=point_counts(truth,flags)
    tp,fp,fn=counts['TP'],counts['FP'],counts['FN']
    return dict(**counts,Precision=tp/(tp+fp) if tp+fp else np.nan,Recall=tp/(tp+fn) if tp+fn else np.nan,
        F1=2*tp/(2*tp+fn+fp) if 2*tp+fn+fp else np.nan,
        AUROC=roc_auc_score(truth,score) if truth.any() and (~truth).any() else np.nan,
        AUPRC=average_precision_score(truth,score) if truth.any() else np.nan)


def limits(fit,mult):
    return np.vstack([np.broadcast_to(v[4]+mult*v[5],((200 if seg == 'startup' else 2681),7)) for seg,v in fit.items()])


def points(above,rule):
    if rule=='A':above=above.any(axis=2,keepdims=True)
    triple=above[:,:-2]&above[:,1:-1]&above[:,2:]
    run=triple.any(axis=2)
    alarm=np.zeros(above.shape[:2],bool)
    for j in range(3):alarm[:,j:j+run.shape[1]]|=run
    return int(alarm.sum())


def select(fit,vc,target,rule):
    def count(m):return points(vc>limits(fit,m),rule)
    hi=10.;lo=0.;n=count(hi)
    if n==target:return hi,n
    if count(lo)<=target:return lo,count(lo)
    while count(hi)>target:hi*=2
    for _ in range(32):
        mid=(lo+hi)/2
        if count(mid)>target:lo=mid
        else:hi=mid
    return hi,count(hi)


def critical(fit, vc):
    """Largest multiplier that covers each time point in any three-sample alarm run."""
    means = limits(fit, 0)
    sd = np.vstack([np.broadcast_to(z[5], ((200 if seg == 'startup' else 2681), 7)) for seg, z in fit.items()])
    assert (sd > 0).all()
    z = (vc - means) / sd
    triple = np.minimum(np.minimum(z[:, :-2], z[:, 1:-1]), z[:, 2:]).max(axis=2)
    point = np.full(vc.shape[:2], -np.inf)
    for i in range(3):
        np.maximum(point[:, i : i + triple.shape[1]], triple, out=point[:, i : i + triple.shape[1]])
    return np.sort(point.flatten())[::-1].copy()

def classical_breakpoints(score,mu,sd,rule,regions):
    u=(score-mu)/sd
    if rule=='A1':return np.sort(u.max(axis=-1).ravel())[::-1].copy()
    chunks=[]
    for s in regions(np.arange(score.shape[1]),True):
        v=u[:,s];g=np.minimum(np.minimum(v[:,:-2],v[:,1:-1]),v[:,2:]).max(axis=-1)
        out=np.full(v.shape[:2],-np.inf)
        for j in range(3):np.maximum(out[:,j:j+g.shape[1]],g,out=out[:,j:j+g.shape[1]])
        chunks.append(out)
    return np.sort(np.concatenate(chunks,axis=1).ravel())[::-1].copy()


def classical_zero(c):
    lo,hi=0.,10.
    if c[0]<=hi:return hi
    while c[0]>hi:hi*=2
    for _ in range(32):
        m=(lo+hi)/2
        if c[0]>m:lo=m
        else:hi=m
    return hi


def classical_calibrate(val, sections):
    mu, sd = np.empty(val.shape[1:]), np.empty(val.shape[1:])
    for phase, sl in sections.items():
        pool = val[:, sl].reshape(-1,val.shape[-1])
        mu[sl],sd[sl] = pool.mean(0),pool.std(0)
    if not np.all(np.isfinite(val)) or not (sd>0).all():
        raise ValueError("Invalid validation dispersion")
    return mu,sd


def classical_policies(val,mu,sd,rules,method,flags,regions):
    # Choose the first grid point within 0.1 percentage points of the minimum validation FAR.
    grid, curves, options, available = [], {}, {}, {}
    for rule in ("A1","B3"):
        c = classical_breakpoints(val,mu,sd,rule,regions)
        counts = np.array([int(np.sum(c>j)) for j in range(1,11)])
        for j,n in enumerate(counts,1):
            confirmed,_=flags(val>(mu+j*sd),np.ones(val.shape[:2],bool),rule,True)
            assert confirmed.sum()==n
        chosen = int(np.flatnonzero(counts/len(c)<=counts.min()/len(c)+.001)[0]+1)
        if rule == 'A1':
            native = chosen
            native_points = counts[native-1]
        if rule not in rules:
            continue
        curves[rule] = c
        cap = len(c)//100
        available[rule] = set(np.flatnonzero(c[:cap]>c[1:cap+1])+1)
        for j,n in enumerate(counts,1):
            grid.append(dict(method=method,rule=rule,sigma=j,points=len(c),false_positive_points=n,
                             validation_FAR_pct=100*n/len(c),selected=j==chosen))
        options[rule]=[('Selected',float(chosen)),('Matched 0%',classical_zero(c))]
        if rule=='B3':
            nearest=min(range(1,11),key=lambda j:(abs(counts[j-1]-native_points),abs(j-native),j))
            options[rule].extend([('Native A1 sigma',float(native)),('Matched native A1 grid',float(nearest))])
    # Compare the requested rules within this independent model only.
    common=max(set.intersection(*available.values()),default=0)
    for rule,c in curves.items():
        goal=common if common>=np.ceil(.0099*len(c)) else max(available[rule],default=0)
        if goal==0:
            raise ValueError("No attainable positive validation count at or below 1%")
        options[rule].append(('Matched 1%',float((c[goal-1]+c[goal])/2)))
        options[rule].extend((f'Grid {j}',float(j)) for j in range(1,11))
    return grid,curves,options

def summary(table,columns,keys):
    grouped=table.groupby(keys,dropna=False)[columns]
    return grouped.agg(["mean","std","count"]).rename_axis(columns=["metric","statistic"]).stack(level=0,dropna=False).reset_index()

REPORT_METRICS = {
    "AUROC": "AUROC",
    "AUPRC": "AUPRC (average precision)",
    "Precision": "Precision",
    "Recall": "Recall",
    "F1": "F1-score",
    "FAR": "Normal test FAR (%)",
    "events": "Normal false-alarm events",
    "MTFA": "Observed MTFA (min)",
    "persistent_detected": "Persistent faults detected (of 32)",
    "persistent_delay": "Mean persistent fault delay (min)",
    "temporary_detected": "Temporary faults detected (of 4)",
    "temporary_delay": "Mean temporary fault delay (min)",
    "detected": "Faults detected (of 36)",
    "delay": "Mean delay among detected faults (min)",
}

ABLATIONS = ["T0","TD","TS","TC","P0","PD","PS","PC","TSC","TSD","TSDC"]
DISPLAY_MODELS = ["FNN-AE","LSTM-AE","MAD-GAN","TadGAN","Direct pH-CUSUM","PCA-SPE","PCA-T²"]

def comparison(rows, study, period, target):
    """B3 paper table for one horizon and one validation target, with sample SD."""
    rows = rows.loc[(rows.rule == "B3") & (rows.period == period) & (rows.target == target)]
    names = ABLATIONS if study == "ablation" else DISPLAY_MODELS
    if set(rows.model) != set(names) or rows.duplicated(["model", "seed"]).any():
        raise ValueError(f"Incomplete or duplicate model results for {study}, {period}, FAR {target}%.")
    for model, group in rows.groupby("model"):
        expected = {"Fixed"} if model in DISPLAY_MODELS[4:] else {str(s) for s in range(42, 47)}
        if set(group.seed.astype(str)) != expected:
            raise ValueError(f"{model} requires {sorted(expected)} for this paper table. Check the replay seed list.")
    grouped = rows.groupby("model")[list(REPORT_METRICS)].agg(["mean", "std", "count"])
    # Show one fitted value for deterministic monitors. Missing MTFA intervals stay missing.
    def format_cell(model, metric):
        mean, sd, count = grouped.loc[model, metric]
        if count == 0:
            return "NA"
        if model in DISPLAY_MODELS[4:]:
            return f"{mean:.4f}"
        suffix = f" ({int(count)}/5)" if count < 5 else ""
        if count == 1:
            return f"{mean:.4f} (1/5, SD NA)"
        return f"{mean:.4f} ± {sd:.4f}{suffix}"
    return pd.DataFrame({model: [format_cell(model, metric) for metric in REPORT_METRICS]
                         for model in names}, index=list(REPORT_METRICS.values()))


class RunResults:
    """Tables for a single replay or custom run, kept in the current kernel."""
    def __init__(self, keep_scores=False):
        self.keep_scores = keep_scores
        self.scores, self.checkpoints = {}, {}
        self._metrics, self._faults, self._events, self._limits = [], [], [], []

    def record(self, model, seed, rule, target, period, perf, faults, events):
        key = dict(model=model, seed=str(seed), rule=rule, target=target, period=period)
        self._metrics.append({**perf, **key})
        self._faults.append(faults.assign(**key))
        if len(events):
            self._events.append(events.assign(**key))

    def add_limits(self, model, seed, rule, target, table):
        self._limits.append(table.assign(model=model, seed=str(seed), rule=rule, target=target))

    def limits(self, model, seed, rule, target, h, channels):
        table = pd.DataFrame(h, columns=channels, index=["startup", "steady"])
        self.add_limits(model, seed, rule, target,
                        table.rename_axis("phase").reset_index().melt("phase", var_name="channel", value_name="threshold"))

    def trace(self, model, seed, chart, times, cases):
        if self.keep_scores:
            self.scores[model, str(seed)] = dict(scores=chart, times=times, cases=np.asarray(cases, str))

    def tables(self):
        metrics = pd.DataFrame(self._metrics)
        logs = pd.concat(self._faults, ignore_index=True)
        events = pd.concat(self._events, ignore_index=True) if self._events else pd.DataFrame()
        keys = ["model","seed","rule","target","period"]
        if metrics.duplicated(keys).any() or logs.duplicated(keys+["case"]).any():
            raise ValueError("Duplicate metric or fault key")
        sizes = logs.groupby(keys).size().reindex(pd.MultiIndex.from_frame(metrics[keys]))
        if not sizes.eq(36).all():
            raise ValueError("Each metric row must have 36 corresponding fault records")
        if not logs.confirmed.notna().equals(logs.status.str.lower().eq("detected")):
            raise ValueError("Confirmation time and fault status disagree")
        return metrics, logs, events, pd.concat(self._limits, ignore_index=True)
