# Neuralink-Ssammy — Guía de Uso / User Guide

**Arquitecto / Architect:** Sammy (UNEXEE, Núcleo Guri — Venezuela)  
**Colaboradores / Collaborators:** Aria (Optimización y motor en C / C Engine & Optimization) & Kaela (API, UX y documentación / API, UX & Documentation)

---

**INSTALACION / INSTALLATION**

```bash
pip install Neuralink-Ssammy```

**IMPORTACION / IMPORT**

```python
import Neuralink as nl```

## Español (ES)

### 1. Diagnóstico del motor y arquitectura
```python
import Neuralink as nl

print(nl.backend())       # 'c_pure_vectorized', 'c_ctypes' o 'numpy_fallback'
print(nl.arquitectura())  # Ej. 'aarch64', 'x86_64'
print(nl.architecture())  # Alias en inglés de arquitectura()
print(nl.info_motor())    # Dict con backend, architecture, lib_path y platform
```

Si existe motor.c y no hay un binario compilado listo, el paquete intenta compilarlo con -O3 -fPIC -shared y, si no hay compilador o el binario falla, usa el respaldo en NumPy de forma segura.

### 2. Funciones de activación y derivadas (float64)

Todas operan sobre arreglos contiguos o secuencias convertibles a float64:

Función Llamadas en ES / EN Derivada
Sigmoide nl.sigmoid(x), nl.sigmoide(x), nl.sig(x) nl.d_sigmoid(x), nl.d_sigmoide(x), nl.d_sig(x)
Tangente hiperbólica nl.tanh(x), nl.tanh_act(x) nl.d_tanh(x), nl.d_tangente_hiperbolica(x)
ReLU nl.relu(x), nl.relu_c(x) nl.d_relu(x), nl.d_relu_asm(x)
Lineal nl.linear(x), nl.lineal(x) nl.d_linear(x), nl.d_lineal(x)

### 3. Red neuronal, optimizadores y memoria

```python
red = nl.RedNeuronal(
    arquitectura=[2, 8, 1],
    activaciones=["tanh", "sig"],
    peso_l2=1e-4,
    clip_grad=5.0,
)

# Entrenamiento clásico: 'sgd', 'momentum', 'adam', 'adamw'
red.entrenar(X, Y, vueltas=500, taza=0.01, optimizador="adamw")

# Entrenamiento adaptativo con seguimiento, sacudidas y reglas
historial, eventos = red.entrenar_legendario(
    X, Y, vueltas=2000, taza_inicial=0.015, optimizador="adamw", tol=1e-4,
)

# Consolidación de memoria y checkpoints
red.consolidar_memoria(X, Y, etiqueta="tarea_1", escalar_omega=1.0)
red.guardar_checkpoint("cp_1")
red.cargar_checkpoint("cp_1")

# Inferencia
salida = red.predecir(X_prueba)
```

### 4. Reglas personalizadas en entrenar_legendario

El método permite inyectar reglas que se evalúan en cada época. Cada regla es un diccionario con: nombre, cada (frecuencia), cooldown, condicion (recibe ctx y devuelve True/False) y accion (recibe (red, ctx) y devuelve una nota).

```python
def regla_bajar_lr(red, ctx):
    ctx["taza"] *= 0.5
    return f"LR bajado a {ctx['taza']:.5f} por estancamiento"

def regla_detener_si_mse_bajo(red, ctx):
    if ctx["mse"] < 1e-6:
        ctx["detener"] = True
        return "MSE por debajo del umbral. Deteniendo entrenamiento."

reglas = [
    {
        "nombre": "bajar_lr_si_estancado",
        "cada": 500,
        "cooldown": 1000,
        "condicion": lambda ctx: ctx["sin_mejora"] > 50,
        "accion": regla_bajar_lr,
    },
    {
        "nombre": "detener_si_mse_bajo",
        "cada": 100,
        "cooldown": 100,
        "condicion": lambda ctx: ctx["mse"] < 1e-6,
        "accion": regla_detener_si_mse_bajo,
    },
]

historial, eventos = red.entrenar_legendario(X, Y, vueltas=5000, reglas=reglas)
```

---

English (EN)

### 1. Engine Diagnostics & Architecture

```python
import Neuralink as nl

print(nl.backend())       # 'c_pure_vectorized', 'c_ctypes', or 'numpy_fallback'
print(nl.architecture())  # Hardware architecture ('aarch64', 'x86_64', etc.)
print(nl.arquitectura())  # Spanish alias of architecture()
print(nl.info_motor())    # Dict with backend, architecture, lib_path, and platform
```

If motor.c is present and no compiled binary is available yet, the package attempts compilation with -O3 -fPIC -shared and safely falls back to NumPy if needed.

### 2. Activation Functions & Derivatives (float64)

All operations run on float64 arrays or sequences:

Activation ES / EN Calls Derivative
Sigmoid nl.sigmoid(x), nl.sigmoide(x), nl.sig(x) nl.d_sigmoid(x), nl.d_sigmoide(x), nl.d_sig(x)
Hyperbolic tangent nl.tanh(x), nl.tanh_act(x) nl.d_tanh(x), nl.d_tangente_hiperbolica(x)
ReLU nl.relu(x), nl.relu_c(x) nl.d_relu(x), nl.d_relu_asm(x)
Linear nl.linear(x), nl.lineal(x) nl.d_linear(x), nl.d_lineal(x)

### 3. Neural Network, Optimizers & Memory Consolidation

```python
net = nl.NeuralNetwork(
    architecture=[2, 8, 1],
    activations=["tanh", "sig"],
    weight_decay=1e-4,
    grad_clip=5.0,
)

# Standard training: 'sgd', 'momentum', 'adam', 'adamw'
net.train(X, Y, epochs=500, lr=0.01, optimizer="adamw")

# Adaptive training with stagnation shocks and custom rules
history, events = net.legendary_train(
    X, Y, epochs=2000, initial_lr=0.015, optimizer="adamw", tol=1e-4,
)

# Memory anchors and checkpoints
net.consolidate_memory(X, Y, label="task_1", omega_scale=1.0)
net.save_checkpoint("cp_1")
net.load_checkpoint("cp_1")

# Inference
preds = net.predict(X_test)
```

### 4. Custom Rules in legendary_train

The method allows injecting rules evaluated on each epoch. Each rule is a dictionary with: nombre, cada (frequency), cooldown, condicion (receives ctx, returns True/False), and accion (receives (net, ctx), returns a note).

```python
def lower_lr_rule(net, ctx):
    ctx["taza"] *= 0.5
    return f"LR lowered to {ctx['taza']:.5f} due to stagnation"

def stop_if_low_mse(net, ctx):
    if ctx["mse"] < 1e-6:
        ctx["detener"] = True
        return "MSE below threshold. Stopping training."

rules = [
    {
        "nombre": "lower_lr_if_stagnant",
        "cada": 500,
        "cooldown": 1000,
        "condicion": lambda ctx: ctx["sin_mejora"] > 50,
        "accion": lower_lr_rule,
    },
    {
        "nombre": "stop_if_mse_low",
        "cada": 100,
        "cooldown": 100,
        "condicion": lambda ctx: ctx["mse"] < 1e-6,
        "accion": stop_if_low_mse,
    },
]

history, events = net.legendary_train(X, Y, epochs=5000, rules=rules)
```

```

---
