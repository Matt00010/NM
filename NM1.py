import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import newton

def root_bisection(fn, xmin, xmax, tol, nits):
    assert fn(xmin) * fn(xmax) < 0
    assert xmax - xmin > tol
    a = xmin
    b = xmax
    n = 0
    mid = 0
    while n <= nits:
        mid = (a + b) / 2
        if fn(mid) * fn(a) < 0:
            b = mid
        elif fn(mid) * fn(b) < 0:
            a = mid
        n += 1
        if b - a < tol:
            break
    return mid

def root_newton(fn, fnderiv, x0, tolx, tolf, nits):
    n = 0
    x = x0
    while n <= nits:
        x = x - fn(x)/fnderiv(x)
        n += 1
    intolf = abs(fn(x)) < tolf
    return x, intolf

def forward_step(n, y, t, Dt, f, F):
    n += 1
    y = y + Dt * (f(y, t) + F(t))
    t += Dt
    return n, y, t

def backward_step(n, y, t, Dt, f, F):
    # t += Dt
    # n += 1

    # w = -f(1.0, t) # = df_dy coincidentally
    # dg_dy = 1 + w * Dt # where g is the residual function

    # ## Using y current and new t as a guess for Newton root finding
    # y = y + Dt * (f(y, t) + F(t)) / dg_dy

    t_next = t + Dt

    def residual(y_next):
        return y_next - y - Dt * (f(y_next, t_next) + F(t_next))

    guess = y + Dt * (f(y, t) + F(t))
    y = newton(residual, guess)
    t = t_next
    n += 1

    return n, y, t

def EF(f, F, t0, y0, N, Dt):
    n, y, t = 0, y0, t0
    tlist = [t]
    ylist = [y]

    while n < N:
        n, y, t = forward_step(n, y, t, Dt, f, F)
        tlist.append(t)
        ylist.append(y)
        #print(n, y, t)
    return tlist, ylist

def EB(f, F, t0, y0, N, Dt):
    n, y, t = 0, y0, t0
    tlist = [t]
    ylist = [y]

    while n < N:
        n, y, t = backward_step(n, y, t, Dt, f, F)
        tlist.append(t)
        ylist.append(y)
    return tlist, ylist

def Run(w, t0, y0, t_end=None, N=None, Dt=None):
    none_count = sum(x is None for x in (t_end, N, Dt))
    assert none_count == 1, f"Exactly one step argument must be None. t_end = {t_end}, N = {N}, Dt = {Dt}"

    if Dt is None:
        Dt = (t_end - t0) / N
    elif N is None:
        steps = (t_end - t0) / Dt
        N = round(steps)
        assert abs(steps - N) < 1e-10
    else:
        t_end = t0 + N * Dt

    def f(y, t):
        return -w * y

    def F(t):
        # return 2 + 2 * np.sin(4 * np.pi * t)
        return 0

    print(w, t0, y0, t_end, N, Dt)

    tlist, EFlist = EF(f, F, t0, y0, N, Dt)
    _, EBlist = EB(f, F, t0, y0, N, Dt)

    exact = y0 * np.exp(-w*np.array(tlist))

    fig, ax = plt.subplots(figsize=(8,8))
    ax.plot(tlist, EFlist, label='Euler Forward')
    ax.plot(tlist, EBlist, label='Euler Backward')
    ax.plot(tlist, exact, label='Exact Solution')
    ax.legend()
    plt.show()

    return tlist, EFlist, EBlist, exact