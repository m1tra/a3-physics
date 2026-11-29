import numpy as np

def integrate_trapezoidal(func, a: float, b: float, n: int) -> float:
    if n <= 0:
        raise ValueError("Количество разбиений n должно быть > 0")

    h = (b - a) / n
    
    x = np.linspace(a, b, n + 1)
    y = np.array([func(xi) for xi in x])
    
    return (h / 2) * (y[0] + 2 * np.sum(y[1:-1]) + y[-1])

def integrate_simpson(func, a: float, b: float, n: int) -> float:
    if n <= 0:
        raise ValueError("Количество разбиений n должно быть > 0")
    if n % 2 != 0:
        n += 1 
        
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = np.array([func(xi) for xi in x])
    
    sum_odd = np.sum(y[1:-1:2]) 
    sum_even = np.sum(y[2:-1:2])
    
    return (h / 3) * (y[0] + 4 * sum_odd + 2 * sum_even + y[-1])

def integrate_gauss_legendre(func, a: float, b: float, n_points: int) -> float:
    x_gauss, w_gauss = np.polynomial.legendre.leggauss(n_points)
    
    mid = (b + a) / 2.0
    half_length = (b - a) / 2.0
    
    x_mapped = half_length * x_gauss + mid
    w_mapped = half_length * w_gauss
    
    result = 0.0
    for xi, wi in zip(x_mapped, w_mapped):
        result += wi * func(xi)
        
    return result