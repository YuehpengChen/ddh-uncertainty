"""Patient-weighted width regression and scale selection."""
import math
import numpy as np
from scipy.optimize import minimize, minimize_scalar

STRENGTHS = (0., .25, .5, .75, 1.)
QUANTILE = .90
LOG_LIMIT = math.log(1.6)
SMOOTH = .04
RIDGE = .025


def gains(x, coef):
    return LOG_LIMIT * np.tanh((x * coef[None, :]).sum(1))


def robust_loss(e):
    return .5 * np.sqrt(e**2 + SMOOTH**2) + (QUANTILE - .5) * e


def true_pinball(e):
    return np.maximum(QUANTILE * e, (QUANTILE - 1.) * e)


def fit_model(x, train):
    w = train['weight']
    y = train['y']

    def objective(theta):
        effect = np.tanh((x * theta[None,1:]).sum(1))
        err = y - (theta[0] + LOG_LIMIT * effect)[:,None]
        risk = (w * robust_loss(err).mean(1)).sum() + RIDGE * np.square(theta[1:]).sum()
        common = -w * (.5*err/np.sqrt(err**2 + SMOOTH**2) + QUANTILE - .5).mean(1)
        gradients = np.concatenate(([common.sum()],
                        (x * (common*LOG_LIMIT*(1-effect**2))[:,None]).sum(0) + 2*RIDGE*theta[1:]))
        return float(risk), gradients

    starting = np.zeros(x.shape[1]+1)
    starting[0] = float(np.quantile(y, QUANTILE))
    result = minimize(objective, starting, jac=True, method='L-BFGS-B',
                      bounds=[(-2.,2.)]+[(-1.5,1.5)]*x.shape[1],
                      options=dict(ftol=1e-10,gtol=1e-7,maxiter=140))
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[1:], int(result.nit)


def tune_intercept(train, shift):
    result = minimize_scalar(lambda b:
                    (train['weight'] * robust_loss(train['y']-(shift+b)[:,None]).mean(1)).sum(),
                    bounds=(-2, 2), method='bounded')
    if not result.success:
        raise RuntimeError('Could not fit global scale offset.')
    return float(result.x)



def fit_width(fitting, selecting):
    w = fitting["weight"][:, None]
    center = (w * fitting["x"]).sum(0)
    scale = np.sqrt((w * (fitting["x"] - center)**2).sum(0)).clip(min=.025)
    train, select = (((p["x"] - center) / scale).clip(-2., 2.) for p in (fitting, selecting))
    coef, iterations = fit_model(train, fitting)
    fit_shift, select_shift = [gains(x, coef) for x in (train, select)]
    mean_gain = float((fitting["weight"] * fit_shift).sum())
    choices = []
    for strength in STRENGTHS:
        bias = tune_intercept(fitting, strength * fit_shift)
        residual = selecting["y"] - (bias + strength * select_shift)[:, None]
        loss = float((selecting["weight"] * true_pinball(residual).mean(1)).sum())
        choices.append({"strength": strength, "select_loss": loss, "intercept_fit": bias})
    chosen = min(choices, key=lambda v: v["select_loss"])
    return {"coef": coef.tolist(), "center": center.tolist(), "scale": scale.tolist(),
            "mean_gain": mean_gain, "iterations": iterations, "choices": choices, "chosen": chosen}


def adjusted_sigma(features, fit):
    x = np.clip((features["x"] - np.array(fit["center"])) / np.array(fit["scale"]), -2., 2.)
    effect = gains(x, np.array(fit["coef"])) - fit["mean_gain"]
    return np.maximum(.5, features["sigma"] * np.exp(fit["chosen"]["strength"] * effect))
