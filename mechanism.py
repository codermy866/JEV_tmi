"""Exact count and conditional allocation losses for archived patient probabilities."""
from benchmark import centers, groups, y, np, pd, log_loss
from scipy.special import logit
from itertools import combinations


def log_partition(scores, count):
    # log elementary symmetric polynomial of exp(scores), in log space.
    state = np.full(count + 1, -np.inf)
    state[0] = 0.
    for score in scores:
        state[1:] = np.logaddexp(state[1:], state[:-1] + score)
    return state[count]


def decompose(target, prob):
    scores = logit(prob)
    partition = log_partition(scores, int(target.sum()))
    total = np.logaddexp(0, scores).sum()
    allocation = partition - target @ scores
    count = total - partition
    assert np.isclose(allocation + count, log_loss(target, prob, normalize=False, labels=[0, 1]))
    return np.array([allocation, count]) / len(target)


if __name__ == '__main__':
    test = np.array([-3., 0., .7, 2.])
    for k in range(5):
        exact = np.log(sum(np.exp(sum(s)) for s in combinations(test, k)))
        assert np.isclose(log_partition(test + 4, k), exact + 4*k)
    predictions = np.load('private_predictions.npz')
    records = []
    for center in centers:
        idx = groups == center
        for name, p in predictions.items():
            allocation, count = decompose(y[idx], p[idx])
            records.append(dict(center=center, name=name, n=idx.sum(), cases=y[idx].sum(),
                                allocation=allocation, count_loss=count, nll=allocation+count))
    frame = pd.DataFrame(records)
    frame.to_csv('mechanism.csv', index=False)
    cols = ['allocation','count_loss','nll']
    for name in ['G0','B0','B1','oof_interaction']:
        part = frame[frame.name == name]
        print(name, np.average(part[cols], weights=part.n, axis=0), part[cols].mean().values)
    print((frame[frame.name=='B1'].set_index('center')[cols] -
           frame[frame.name=='B0'].set_index('center')[cols]).round(6))
