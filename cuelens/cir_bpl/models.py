"""Tiny L2 logistic fits with train-only scaling and portable weights."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


@dataclass(frozen=True)
class Model:
    classes: tuple
    mean: list
    scale: list
    coef: list
    bias: list
    optimizer_iterations: int

    def predict(self, x):
        values = (np.asarray(x)-self.mean)/self.scale
        logits = values @ np.asarray(self.coef).T + self.bias
        return np.exp(logits-logsumexp(logits,axis=1,keepdims=True))

    def dump(self):
        return asdict(self)


def fit(x,y,weights,classes,c,balanced=False):
    x = np.asarray(x,dtype=float)
    y = np.asarray(y)
    weights = np.asarray(weights,dtype=float)
    classes = tuple(classes)
    if len(x)==0 or set(y) != set(classes):
        raise ValueError("Every logistic class must be represented in the grouped training fold")
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0),.01)
    z = np.column_stack(((x-mean)/scale,np.ones(len(x))))
    indicator = np.column_stack([y==label for label in classes])
    if balanced:
        mass = weights @ indicator
        factor = np.minimum(np.sqrt(mass.max()/mass),3.)
        weights = weights * (indicator @ factor)
    weights *= len(weights)/weights.sum()
    regularize = np.ones(z.shape[1])/c
    regularize[-1] = 0.

    def objective(params):
        theta = params.reshape(len(classes),-1)
        log_probs = z @ theta.T
        log_probs -= logsumexp(log_probs,axis=1,keepdims=True)
        loss = -np.sum(weights[:,None]*indicator*log_probs)+.5*np.sum(regularize*theta**2)
        diff = (np.exp(log_probs)-indicator)*weights[:,None]
        gradient = diff.T @ z + regularize*theta
        return float(loss),gradient.ravel()

    result = minimize(objective,np.zeros(len(classes)*z.shape[1]),method="L-BFGS-B",jac=True,
                      options={"maxiter":350,"ftol":1e-10})
    if not result.success:
        raise RuntimeError(result.message)
    theta = result.x.reshape(len(classes),-1)
    return Model(classes,mean.tolist(),scale.tolist(),theta[:,:-1].tolist(),theta[:,-1].tolist(),int(result.nit))


def grouped_folds(groups,n_splits=5,seed=120629):
    rng = np.random.default_rng(seed)
    unique,counts = np.unique(groups,return_counts=True)
    if len(unique)<n_splits:
        raise ValueError("Too few independent groups for cross-validation")
    order = rng.permutation(len(unique))
    order = order[np.argsort(-counts[order],kind="stable")]
    bins,loads = [[] for _ in range(n_splits)],np.zeros(n_splits,dtype=int)
    for i in order:
        fold = int(np.argmin(loads))
        bins[fold].append(unique[i])
        loads[fold] += counts[i]
    return [np.flatnonzero(np.isin(groups,b)) for b in bins]
