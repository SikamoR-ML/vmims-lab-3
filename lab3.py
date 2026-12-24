"""Лабораторная 3: метод моментов и обобщённый метод моментов."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.special import eval_sh_legendre, eval_laguerre

OUTPUT = Path(__file__).resolve().parent
SIZES = (20, 50, 100, 300, 1000)
REPEATS = 1000
ORDERS = (3, 5, 7)
rng = np.random.default_rng(42)


def uniform_mm(x):
    m = x.mean(axis=-1)
    half = np.sqrt(3 * np.mean((x - m[..., None])**2, axis=-1))
    return np.stack((m-half, m+half), axis=-1)


def uniform_moments(a, b, order):
    k = np.arange(1, order+1)
    def primitive(x):
        return (eval_sh_legendre(k+1, x)-eval_sh_legendre(k-1, x))/(2*(2*k+1))
    return (primitive(b)-primitive(a))/(b-a)


def uniform_gmm(empirical, initial):
    order = len(empirical)
    weights = np.sqrt(2*np.arange(1, order+1)+1)
    def residual(p):
        center, log_half = p
        half = np.exp(log_half)
        return weights*(uniform_moments(center-half, center+half, order)-empirical)
    center, half = initial.mean(), (initial[1]-initial[0])/2
    result = least_squares(residual, [center, np.log(half)], method='lm', max_nfev=1000)
    if not result.success:
        raise RuntimeError(f'Оптимизация равномерного закона: {result.message}')
    center, log_half = result.x
    return np.array([center-np.exp(log_half), center+np.exp(log_half)])


def exponential_gmm(empirical, initial_mean):
    k = np.arange(1, len(empirical)+1)
    def residual(p):
        return (1-np.exp(p[0]))**k-empirical
    result = least_squares(residual, [np.log(initial_mean)], method='lm', max_nfev=1000)
    if not result.success:
        raise RuntimeError(f'Оптимизация экспоненциального закона: {result.message}')
    return 1/np.exp(result.x[0])


def moments(samples, distribution):
    fn = eval_sh_legendre if distribution == 'uniform' else eval_laguerre
    return np.stack([np.mean(fn(k, samples), axis=-1) for k in range(1, 8)], axis=-1)


def main():
    records = []
    for distribution in ('uniform', 'exponential'):
        for n in SIZES:
            samples = rng.uniform(0, 1, (REPEATS,n)) if distribution == 'uniform' else rng.exponential(1, (REPEATS,n))
            initial = uniform_mm(samples) if distribution == 'uniform' else 1/samples.mean(axis=1)
            emp = moments(samples, distribution)
            results = {'ММ': initial}
            for order in ORDERS:
                if distribution == 'uniform':
                    result = [uniform_gmm(m[:order], p) for m,p in zip(emp,initial)]
                else:
                    result = [exponential_gmm(m[:order], x.mean()) for m,x in zip(emp,samples)]
                results[f'ОММ {order}'] = np.array(result)
            for method, est in results.items():
                est = est.reshape(REPEATS,-1)
                for j in range(est.shape[1]):
                    truth = [0,1][j] if distribution == 'uniform' else 1
                    records.append([distribution,n,method,j,est[0,j],est[:,j].mean(),est[:,j].std(ddof=1),
                                    np.sqrt(np.mean((est[:,j]-truth)**2))])
            print(f'{distribution}: n={n}, {REPEATS} выборок обработано', flush=True)

    with (OUTPUT/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(['distribution','n','method','parameter_index','first_estimate','mean_estimate','std','rmse']); w.writerows(records)
    for distribution, nparams in [('uniform',2),('exponential',1)]:
        fig, axes=plt.subplots(2,nparams,figsize=(7*nparams,8),squeeze=False,constrained_layout=True)
        for j in range(nparams):
            truth = [0,1][j] if distribution=='uniform' else 1
            label = ['левая граница a','правая граница b'][j] if distribution=='uniform' else 'интенсивность λ'
            for method in ('ММ','ОММ 3','ОММ 5','ОММ 7'):
                data=[r for r in records if r[0]==distribution and r[2]==method and r[3]==j]
                axes[0,j].plot(SIZES,[r[4] for r in data],marker='o',label=method)
                axes[1,j].plot(SIZES,[r[6] for r in data],marker='o',label=method)
            axes[0,j].axhline(truth,color='black',linestyle='--',label='Истинное значение')
            axes[0,j].set(title=f'Оценка: {label}',ylabel='Оценка по одной выборке')
            axes[1,j].set(title=f'Разброс: {label}',xlabel='Размер выборки n',ylabel='СКО оценок',yscale='log')
            for ax in axes[:,j]: ax.set_xscale('log'); ax.set_xticks(SIZES,labels=SIZES); ax.grid(alpha=.25); ax.legend(fontsize=8)
        fig.suptitle('Равномерное U(0, 1)' if distribution=='uniform' else 'Экспоненциальное Exp(λ=1)')
        fig.savefig(OUTPUT/f'{distribution}_results.png',dpi=180)
    plt.show()


if __name__ == '__main__':
    main()
