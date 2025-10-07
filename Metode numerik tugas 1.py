import numpy as np

# -----------------------------
# Definisi fungsi
# -----------------------------
def f1(x, y):
    return x**2 + x*y - 10

def f2(x, y):
    return y + 3*x*y**2 - 57

# -----------------------------
# Fungsi iterasi (g1A, g2B)
# -----------------------------
def g1A(y):
    return (-y + np.sqrt(y*y + 40.0)) / 2.0

def g2B(x):
    return (-1.0 + np.sqrt(1.0 + 684.0*x)) / (6.0*x)

# -----------------------------
# 1. Fixed-point Jacobi
# -----------------------------
def fixed_point_jacobi(x0, y0, eps=1e-6, max_iter=1000):
    x, y = x0, y0
    for k in range(1, max_iter+1):
        x_new = g1A(y)
        y_new = g2B(x)
        if np.isnan(x_new) or np.isnan(y_new):
            return {"method":"Jacobi","converged":False,"iter":k,"x":x_new,"y":y_new,"reason":"nan"}
        err = max(abs(x_new-x), abs(y_new-y))
        if err < eps:
            return {"method":"Jacobi","converged":True,"iter":k,"x":x_new,"y":y_new,"err":err}
        x, y = x_new, y_new
    return {"method":"Jacobi","converged":False,"iter":max_iter,"x":x,"y":y,"reason":"max_iter"}

# -----------------------------
# 2. Fixed-point Seidel
# -----------------------------
def fixed_point_seidel(x0, y0, eps=1e-6, max_iter=1000):
    x, y = x0, y0
    for k in range(1, max_iter+1):
        x = g1A(y)
        y = g2B(x)
        resid = max(abs(f1(x,y)), abs(f2(x,y)))
        if resid < eps:
            return {"method":"Seidel","converged":True,"iter":k,"x":x,"y":y,"resid":resid}
    return {"method":"Seidel","converged":False,"iter":max_iter,"x":x,"y":y,"reason":"max_iter"}

# -----------------------------
# 3. Newton-Raphson
# -----------------------------
def jacobian(x, y):
    return np.array([[2*x + y, x],
                     [3*y*y,   1 + 6*x*y]], dtype=float)

def newton_raphson(x0, y0, eps=1e-6, max_iter=100):
    X = np.array([x0, y0], dtype=float)
    for k in range(1, max_iter+1):
        F = np.array([f1(X[0], X[1]), f2(X[0], X[1])])
        J = jacobian(X[0], X[1])
        try:
            delta = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            return {"method":"Newton","converged":False,"iter":k,"reason":"Jacobian singular"}
        X = X + delta
        err = np.linalg.norm(delta, ord=np.inf)
        if err < eps:
            return {"method":"Newton","converged":True,"iter":k,"x":X[0],"y":X[1],"err":err}
    return {"method":"Newton","converged":False,"iter":max_iter,"x":X[0],"y":X[1]}

# -----------------------------
# 4. Secant (Broyden)
# -----------------------------
def secant_broyden(x0, y0, eps=1e-6, max_iter=200):
    X = np.array([x0, y0], dtype=float)
    F = np.array([f1(X[0], X[1]), f2(X[0], X[1])])
    B = np.eye(2) 
    for k in range(1, max_iter+1):
        try:
            delta = np.linalg.solve(B, -F)
        except np.linalg.LinAlgError:
            B = np.eye(2)
            delta = np.linalg.solve(B, -F)
        X_new = X + delta
        F_new = np.array([f1(X_new[0], X_new[1]), f2(X_new[0], X_new[1])])
        if np.linalg.norm(delta, ord=np.inf) < eps:
            return {"method":"Broyden","converged":True,"iter":k,"x":X_new[0],"y":X_new[1],
                    "err":np.linalg.norm(delta,ord=np.inf),"resid":np.linalg.norm(F_new,np.inf)}
      
        y = F_new - F
        B = B + np.outer((y - B @ delta), delta) / (delta @ delta)
        X, F = X_new, F_new
    return {"method":"Broyden","converged":False,"iter":max_iter,"x":X[0],"y":X[1]}

# -----------------------------
# Jalankan semua metode
# -----------------------------
x0, y0 = 1.5, 3.5  

results = [
    fixed_point_jacobi(x0, y0),
    fixed_point_seidel(x0, y0),
    newton_raphson(x0, y0),
    secant_broyden(x0, y0)
]

for r in results:
    print(r)
