"""Original center classifier optimizer, 32 epochs per initialization."""
import numpy as np
import torch
from center import PairScore, crps


def fit_model(features, target, angles, observed, patient, fit, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(features)
    mean = x[fit].mean((0,1))
    scale = x[fit].std((0,1)).clamp_min(.03)
    x = ((x-mean)/scale).clamp(-15,15)
    training = np.flatnonzero(fit)
    _, inv, counts = np.unique(patient[fit],return_inverse=True,return_counts=True)
    iw = np.ones(len(x),dtype=np.float32)
    iw[training] = len(training) / (len(counts)*counts[inv])
    weights = torch.from_numpy(iw)
    labels = torch.tensor(target,dtype=torch.int64)
    angle_table = torch.tensor(angles,dtype=torch.float32)
    ys = torch.tensor(observed,dtype=torch.float32)
    model = PairScore(features.shape[2],features.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    rng = np.random.default_rng(seed)
    for epoch in range(32):
        shuffled = rng.permutation(training)
        for batch in np.array_split(shuffled, int(np.ceil(len(shuffled)/48))):
            logprob = model(x[batch]).log_softmax(-1)
            nll = -logprob.gather(1,labels[batch]).mean(1)
            continuous = crps(logprob.exp(),angle_table[batch],ys[batch])
            loss = ((nll + continuous / 10) * weights[batch]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss')
    with torch.inference_mode():
        probability = torch.cat([model(sample).softmax(-1) for sample in x.split(64)]).numpy()
    np.testing.assert_allclose(probability.sum(1),1.,atol=2e-6)
    return probability, dict(weights=model.state_dict(), mean=mean, scale=scale)
