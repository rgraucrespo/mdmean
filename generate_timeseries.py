import numpy as np

np.random.seed(2)

N = 20000
phi = 0.99
mu = -1.0
sigma = 0.1

x = np.zeros(N)
x[0] = mu

noise = np.random.normal(0, sigma, size=N)

for i in range(1, N):
    x[i] = mu + phi*(x[i-1] - mu) + noise[i]

np.savetxt("series_known_tau.dat", x)
