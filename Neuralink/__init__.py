from __future__ import annotations

import ctypes
import math
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

__version__ = "0.2.0"

# ==========================================
# 0. PUENTE HACIA MOTOR EN C + FALLBACK NUMPY
# ==========================================

_BASE_DIR = Path(__file__).resolve().parent
VOID_PTR = ctypes.c_void_p

_np_ascontiguousarray = np.ascontiguousarray
_np_empty = np.empty
_np_empty_like = np.empty_like
_np_zeros_like = np.zeros_like
_np_matmul = np.matmul
_np_add = np.add
_np_subtract = np.subtract
_np_multiply = np.multiply
_np_sum = np.sum


def detectar_arquitectura() -> str:

    
    maquina = platform.machine().lower()
    if maquina in ("aarch64", "arm64"):
        return "aarch64"
    if maquina.startswith("armv7") or maquina in ("arm", "armhf"):
        return "armv7"
    if maquina in ("x86_64", "amd64"):
        return "x86_64"
    if maquina in ("i386", "i686", "x86"):
        return "i386"
    return maquina or "unknown"


def _compilar_motor(c_file: Path, salida_so: Path) -> bool:
    if not c_file.exists():
        return False

    for compilador in ("cc", "gcc", "clang"):
        for libs_args in (["-lm"], []):
            try:
                subprocess.run(
                    [
                        compilador,
                        "-O3",
                        "-fPIC",
                        "-shared",
                        str(c_file),
                        *libs_args,
                        "-o",
                        str(salida_so),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if salida_so.exists():
                    return True
            except (OSError, subprocess.CalledProcessError):
                continue
    return False


def _buscar_candidatos_binario(arch: str) -> list[Path]:
    candidatos = [
        _BASE_DIR / f"libmotor_{arch}.so",
        _BASE_DIR / "libmotor.so",
        _BASE_DIR / "motor.so",
        _BASE_DIR / "_motor.so",
    ]
    for patron in ("*motor*.so", "*motor*.dylib", "*motor*.dll", "*motor*.pyd"):
        candidatos.extend(sorted(_BASE_DIR.glob(patron)))

    vistos: set[Path] = set()
    unicos: list[Path] = []
    for item in candidatos:
        if item not in vistos:
            vistos.add(item)
            unicos.append(item)
    return unicos


def _cargar_libmotor():
    arch = detectar_arquitectura()
    c_file = _BASE_DIR / "motor.c"
    so_arch = _BASE_DIR / f"libmotor_{arch}.so"

    for candidato in _buscar_candidatos_binario(arch):
        if candidato.exists():
            try:
                return ctypes.CDLL(str(candidato)), arch, candidato
            except OSError:
                pass

    if _compilar_motor(c_file, so_arch):
        try:
            return ctypes.CDLL(str(so_arch)), arch, so_arch
        except OSError:
            pass

    return None, arch, None


lib, ARQUITECTURA_ACTUAL, _LIB_PATH = _cargar_libmotor()

_FUNCIONES_1D = [
    "c_sig",
    "c_d_sig",
    "c_tanh",
    "c_d_tanh",
    "c_relu",
    "c_d_relu",
    "asm_d_relu",
]

_FN_MAP = {}
_BACKEND_NAME = "numpy_fallback"

if lib is not None:
    if hasattr(lib, "motor_asm_backend"):
        try:
            lib.motor_asm_backend.argtypes = []
            lib.motor_asm_backend.restype = ctypes.c_char_p
            raw_backend = lib.motor_asm_backend()
            _BACKEND_NAME = (
                raw_backend.decode("utf-8", errors="replace")
                if isinstance(raw_backend, bytes)
                else str(raw_backend)
            )
        except Exception:
            _BACKEND_NAME = "c_ctypes"
    else:
        _BACKEND_NAME = "c_ctypes"

    for _nombre in _FUNCIONES_1D:
        if hasattr(lib, _nombre):
            _fn = getattr(lib, _nombre)
            _fn.argtypes = [VOID_PTR, VOID_PTR, ctypes.c_size_t]
            _fn.restype = None
            _FN_MAP[_nombre] = _fn


def _llamar_c(nombre_c, x, out=None, fallback_fn=None):
    if isinstance(x, np.ndarray) and x.dtype == np.float64 and x.flags["C_CONTIGUOUS"]:
        arr = x
    else:
        arr = _np_ascontiguousarray(x, dtype=np.float64)

    if (
        out is None
        or not isinstance(out, np.ndarray)
        or out.dtype != np.float64
        or out.shape != arr.shape
        or not out.flags["C_CONTIGUOUS"]
    ):
        out = _np_empty_like(arr, dtype=np.float64)

    fn = _FN_MAP.get(nombre_c)
    if fn is not None:
        fn(
            VOID_PTR(arr.ctypes.data),
            VOID_PTR(out.ctypes.data),
            arr.size,
        )
        return out

    if fallback_fn is not None:
        return fallback_fn(arr, out=out)
    raise RuntimeError(f"Función '{nombre_c}' no disponible en C ni en fallback.")


# ==========================================
# 1. FUNCIONES DE ACTIVACIÓN Y DERIVADAS (EN + ES)
# ==========================================

def sigmoid(x, out=None):
    x_clip = np.clip(np.asarray(x, dtype=np.float64), -500.0, 500.0)
    with np.errstate(over="ignore", invalid="ignore"):
        res = 1.0 / (1.0 + np.exp(-x_clip))
    if out is not None and out.shape == res.shape and out.dtype == np.float64:
        out[...] = res
        return out
    return res


def d_sigmoid(x, out=None):
    s = sigmoid(x)
    res = s * (1.0 - s)
    if out is not None and out.shape == res.shape and out.dtype == np.float64:
        out[...] = res
        return out
    return res


def tanh_act(x, out=None):
    arr = np.asarray(x, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        res = np.tanh(arr)
    if out is not None and out.shape == res.shape and out.dtype == np.float64:
        out[...] = res
        return out
    return res


def d_tanh(x, out=None):
    t = tanh_act(x)
    res = 1.0 - (t * t)
    if out is not None and out.shape == res.shape and out.dtype == np.float64:
        out[...] = res
        return out
    return res


def relu(x, out=None):
    arr = np.asarray(x, dtype=np.float64)
    res = np.maximum(0.0, arr)
    if out is not None and out.shape == res.shape and out.dtype == np.float64:
        out[...] = res
        return out
    return res


def d_relu(x, out=None):
    arr = np.asarray(x, dtype=np.float64)
    res = (arr > 0.0).astype(np.float64)
    if out is not None and out.shape == res.shape and out.dtype == np.float64:
        out[...] = res
        return out
    return res


def linear(x, out=None):
    arr = np.asarray(x, dtype=np.float64)
    if out is not None and out.shape == arr.shape and out.dtype == np.float64:
        out[...] = arr
        return out
    return arr


def d_linear(x, out=None):
    arr = np.asarray(x, dtype=np.float64)
    if out is not None and out.shape == arr.shape and out.dtype == np.float64:
        out.fill(1.0)
        return out
    return np.ones_like(arr, dtype=np.float64)


# Wrappers C con fallback automático a NumPy
def sig_c(x, out=None):
    return _llamar_c("c_sig", x, out, fallback_fn=sigmoid)


def d_sig_c(x, out=None):
    return _llamar_c("c_d_sig", x, out, fallback_fn=d_sigmoid)


def tanh_c(x, out=None):
    return _llamar_c("c_tanh", x, out, fallback_fn=tanh_act)


def d_tanh_c(x, out=None):
    return _llamar_c("c_d_tanh", x, out, fallback_fn=d_tanh)


def relu_c(x, out=None):
    return _llamar_c("c_relu", x, out, fallback_fn=relu)


def d_relu_c(x, out=None):
    return _llamar_c("c_d_relu", x, out, fallback_fn=d_relu)


def d_relu_asm(x, out=None):
    return _llamar_c("asm_d_relu", x, out, fallback_fn=d_relu)


# Alias bilingües (Español + Inglés)
sigmoide = sigmoid
d_sigmoide = d_sigmoid
sig = sigmoid
d_sig = d_sigmoid
d_sigmoide_c = d_sig_c
sigmoide_c = sig_c

tanh = tanh_act
d_tangente_hiperbolica = d_tanh
d_tanh_c_alias = d_tanh_c

d_relu_es = d_relu
relu_es = relu

lineal = linear
d_lineal = d_linear


def backend() -> str:
    """Devuelve el backend activo ('c_pure_vectorized', 'c_ctypes' o 'numpy_fallback')."""
    return _BACKEND_NAME


def arquitectura() -> str:
    """Devuelve la arquitectura detectada del hardware."""
    return ARQUITECTURA_ACTUAL
architecture = arquitectura

def info_motor() -> dict[str, str | None]:
    """Devuelve información diagnóstica del motor nativo y el entorno."""
    return {
        "backend": _BACKEND_NAME,
        "architecture": ARQUITECTURA_ACTUAL,
        "lib_path": str(_LIB_PATH) if _LIB_PATH is not None else None,
        "platform": sys.platform,
    }


ACTIVACIONES = {
    "sig":      (sig_c, d_sig_c),
    "sigmoid":  (sig_c, d_sig_c),
    "sigmoide": (sig_c, d_sig_c),
    "tanh":     (tanh_c, d_tanh_c),
    "relu":     (relu_c, d_relu_asm),
    "lineal":   (linear, d_linear),
    "linear":   (linear, d_linear),
}


# ==========================================
# 2. CLASE CAPA / LAYER
# ==========================================

class Capa:
    def __init__(self, entradas, salidas, activacion="sig", peso_l2=0.0, clip_grad=None):
        if activacion not in ACTIVACIONES:
            raise ValueError(f"Activación '{activacion}' no válida. Usa: {list(ACTIVACIONES.keys())}")

        if activacion == "relu":
            escala = math.sqrt(2.0 / max(entradas, 1))
        elif activacion == "tanh":
            escala = math.sqrt(1.0 / max(entradas, 1))
        else:
            escala = 1.0

        self.entradas = entradas
        self.salidas = salidas
        self.activacion = activacion
        self.peso_l2 = float(peso_l2)
        self.clip_grad = clip_grad

        self.w = _np_ascontiguousarray(np.random.randn(entradas, salidas) * escala, dtype=np.float64)
        self.b = np.zeros((1, salidas), dtype=np.float64)
        self.fn, self.d_fn = ACTIVACIONES[activacion]

        # Estado SGD / Momentum
        self.v_w = _np_zeros_like(self.w)
        self.v_b = _np_zeros_like(self.b)

        # Estado Adam / AdamW
        self.m_w = _np_zeros_like(self.w)
        self.v_adam_w = _np_zeros_like(self.w)
        self.m_b = _np_zeros_like(self.b)
        self.v_adam_b = _np_zeros_like(self.b)
        self.paso_adam = 0

        # Memoria de consolidación
        self.w_ancla = None
        self.b_ancla = None
        self.omega_w = _np_zeros_like(self.w)
        self.omega_b = _np_zeros_like(self.b)

        # Buffers reutilizables
        self.entrada = None
        self.z = None
        self.salida = None
        self._buf_fn = None
        self._buf_dfn = None
        self._buf_delta = None
        self._buf_err_ant = None
        self._buf_grad_w = None
        self._buf_grad_b = None

    def fijar_ancla(self, omega_w=None, omega_b=None):
        self.w_ancla = self.w.copy()
        self.b_ancla = self.b.copy()
        if omega_w is not None:
            self.omega_w[...] = np.asarray(omega_w, dtype=np.float64)
        if omega_b is not None:
            self.omega_b[...] = np.asarray(omega_b, dtype=np.float64)

    def limpiar_ancla(self):
        self.w_ancla = None
        self.b_ancla = None
        self.omega_w.fill(0.0)
        self.omega_b.fill(0.0)

    def reset_momentos(self):
        self.v_w.fill(0.0)
        self.v_b.fill(0.0)
        self.m_w.fill(0.0)
        self.v_adam_w.fill(0.0)
        self.m_b.fill(0.0)
        self.v_adam_b.fill(0.0)
        self.paso_adam = 0

    def adelante(self, x):
        self.entrada = x
        shape_z = (x.shape[0], self.w.shape[1])
        if self.z is None or self.z.shape != shape_z:
            self.z = _np_empty(shape_z, dtype=np.float64)
        _np_matmul(x, self.w, out=self.z)
        _np_add(self.z, self.b, out=self.z)

        if self._buf_fn is None or self._buf_fn.shape != shape_z:
            self._buf_fn = _np_empty(shape_z, dtype=np.float64)
        self.salida = self.fn(self.z, out=self._buf_fn)
        return self.salida

    forward = adelante

    def _paso_adam_in_place(self, param, grad, m, v, lr, beta1, beta2, eps):
        m *= beta1
        m += (1.0 - beta1) * grad

        v *= beta2
        v += (1.0 - beta2) * (grad * grad)

        inv_denom_m = 1.0 / max(1.0 - (beta1 ** self.paso_adam), 1e-12)
        inv_denom_v = 1.0 / max(1.0 - (beta2 ** self.paso_adam), 1e-12)

        paso = (m * inv_denom_m) / (np.sqrt(v * inv_denom_v) + eps)
        paso *= lr
        param -= paso

    def atras(
        self,
        error_siguiente,
        taza,
        momentum=0.85,
        optimizador="adamw",
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        ancla_fuerza=0.0,
    ):
        shape_z = self.z.shape
        shape_err = (shape_z[0], self.w.shape[0])

        if self._buf_dfn is None or self._buf_dfn.shape != shape_z:
            self._buf_dfn = _np_empty(shape_z, dtype=np.float64)
        if self._buf_delta is None or self._buf_delta.shape != shape_z:
            self._buf_delta = _np_empty(shape_z, dtype=np.float64)
        if self._buf_err_ant is None or self._buf_err_ant.shape != shape_err:
            self._buf_err_ant = _np_empty(shape_err, dtype=np.float64)
        if self._buf_grad_w is None or self._buf_grad_w.shape != self.w.shape:
            self._buf_grad_w = _np_empty(self.w.shape, dtype=np.float64)
        if self._buf_grad_b is None or self._buf_grad_b.shape != self.b.shape:
            self._buf_grad_b = _np_empty(self.b.shape, dtype=np.float64)

        dfn_val = self.d_fn(self.z, out=self._buf_dfn)
        _np_multiply(error_siguiente, dfn_val, out=self._buf_delta)
        delta = self._buf_delta

        _np_matmul(delta, self.w.T, out=self._buf_err_ant)
        _np_matmul(self.entrada.T, delta, out=self._buf_grad_w)
        _np_sum(delta, axis=0, keepdims=True, out=self._buf_grad_b)

        grad_w = self._buf_grad_w
        grad_b = self._buf_grad_b

        if ancla_fuerza > 0.0 and self.w_ancla is not None:
            grad_w += ancla_fuerza * self.omega_w * (self.w - self.w_ancla)
            if self.b_ancla is not None:
                grad_b += ancla_fuerza * self.omega_b * (self.b - self.b_ancla)

        opt = optimizador.lower()

        if opt != "adamw" and self.peso_l2 > 0.0:
            grad_w += self.peso_l2 * self.w

        if self.clip_grad is not None and self.clip_grad > 0.0:
            norma_w = float(np.linalg.norm(grad_w))
            if np.isfinite(norma_w) and norma_w > self.clip_grad:
                grad_w *= (self.clip_grad / norma_w)

        if opt in ("adam", "adamw"):
            self.paso_adam += 1
            if opt == "adamw" and self.peso_l2 > 0.0:
                self.w -= taza * self.peso_l2 * self.w
                self.b -= taza * self.peso_l2 * self.b

            self._paso_adam_in_place(
                self.w, grad_w, self.m_w, self.v_adam_w, taza, beta1, beta2, eps
            )
            self._paso_adam_in_place(
                self.b, grad_b, self.m_b, self.v_adam_b, taza, beta1, beta2, eps
            )
        elif opt == "momentum":
            self.v_w *= momentum
            self.v_w += taza * grad_w
            self.w -= self.v_w

            self.v_b *= momentum
            self.v_b += taza * grad_b
            self.b -= self.v_b
        elif opt == "sgd":
            grad_w *= taza
            self.w -= grad_w

            grad_b *= taza
            self.b -= grad_b
        else:
            raise ValueError(f"Optimizador '{optimizador}' no válido. Usa: adam, adamw, momentum, sgd.")

        return self._buf_err_ant

    backward = atras


Layer = Capa


# ==========================================
# 3. CLASE RED NEURONAL / NEURAL NETWORK
# ==========================================

class RedNeuronal:
    def __init__(
        self,
        arquitectura=None,
        activaciones="sig",
        peso_l2=0.0,
        clip_grad=None,
        *,
        architecture=None,
        activations=None,
        weight_decay=None,
        grad_clip=None,
    ):
        arq = architecture if architecture is not None else arquitectura
        if arq is None:
            raise ValueError("Debes indicar 'arquitectura' o 'architecture'.")

        act = activations if activations is not None else activaciones
        l2 = weight_decay if weight_decay is not None else peso_l2
        clip = grad_clip if grad_clip is not None else clip_grad

        num_capas = len(arq) - 1

        if isinstance(act, str):
            lista_act = [act] * num_capas
        else:
            lista_act = act

        self.capas = [
            Capa(
                arq[i],
                arq[i + 1],
                activacion=lista_act[i],
                peso_l2=l2,
                clip_grad=clip,
            )
            for i in range(num_capas)
        ]
        self.layers = self.capas
        self._capas_inv = list(reversed(self.capas))
        self._buf_error = None
        self.snapshots_memoria = {}

    def predecir(self, x):
        actual = _np_ascontiguousarray(x, dtype=np.float64)
        for capa in self.capas:
            actual = capa.adelante(actual)
        return actual

    predict = predecir

    def _clonar_pesos(self):
        return [
            (
                c.w.copy(),
                c.b.copy(),
                c.v_w.copy(),
                c.v_b.copy(),
                c.m_w.copy(),
                c.v_adam_w.copy(),
                c.m_b.copy(),
                c.v_adam_b.copy(),
                c.paso_adam,
            )
            for c in self.capas
        ]

    def _restaurar_pesos(self, snap):
        for capa, datos in zip(self.capas, snap):
            w, b, vw, vb, mw, vaw, mb, vab, paso = datos
            capa.w[...] = w
            capa.b[...] = b
            capa.v_w[...] = vw
            capa.v_b[...] = vb
            capa.m_w[...] = mw
            capa.v_adam_w[...] = vaw
            capa.m_b[...] = mb
            capa.v_adam_b[...] = vab
            capa.paso_adam = paso

    def _sacudir_pesos(self, escala_ruido=0.15):
        for capa in self.capas:
            freno = (1.0 / (1.0 + capa.omega_w)) if capa.w_ancla is not None else 1.0
            capa.w += np.random.randn(*capa.w.shape) * escala_ruido * freno
            capa.b += np.random.randn(*capa.b.shape) * (escala_ruido * 0.5)
            capa.reset_momentos()

    def guardar_checkpoint(self, etiqueta):
        self.snapshots_memoria[etiqueta] = self._clonar_pesos()

    save_checkpoint = guardar_checkpoint

    def cargar_checkpoint(self, etiqueta):
        if etiqueta not in self.snapshots_memoria:
            raise KeyError(f"No existe el checkpoint '{etiqueta}'.")
        self._restaurar_pesos(self.snapshots_memoria[etiqueta])

    load_checkpoint = cargar_checkpoint

    def consolidar_memoria(
        self,
        x,
        y,
        etiqueta="tarea_base",
        escalar_omega=1.0,
        *,
        label=None,
        omega_scale=None,
    ):
        etiqueta_final = label if label is not None else etiqueta
        escala_final = omega_scale if omega_scale is not None else escalar_omega

        x_arr = _np_ascontiguousarray(x, dtype=np.float64)
        y_arr = _np_ascontiguousarray(y, dtype=np.float64)
        n = max(x_arr.shape[0], 1)

        actual = x_arr
        for capa in self.capas:
            actual = capa.adelante(actual)

        error_actual = (actual - y_arr) / n
        grads_w = [None] * len(self.capas)
        grads_b = [None] * len(self.capas)

        for idx in range(len(self.capas) - 1, -1, -1):
            capa = self.capas[idx]
            dfn_val = capa.d_fn(capa.z)
            delta = error_actual * dfn_val
            error_actual = delta @ capa.w.T
            grads_w[idx] = capa.entrada.T @ delta
            grads_b[idx] = np.sum(delta, axis=0, keepdims=True)

        for capa, gw, gb in zip(self.capas, grads_w, grads_b):
            ow = (gw * gw) * escala_final
            ob = (gb * gb) * escala_final
            max_w = float(np.max(ow)) if ow.size > 0 else 0.0
            if max_w > 0.0:
                ow /= max_w
            max_b = float(np.max(ob)) if ob.size > 0 else 0.0
            if max_b > 0.0:
                ob /= max_b
            capa.fijar_ancla(omega_w=ow, omega_b=ob)

        self.guardar_checkpoint(etiqueta_final)

    def consolidate_memory(
        self,
        x,
        y,
        label="tarea_base",
        omega_scale=1.0,
        *,
        etiqueta=None,
        escalar_omega=None,
    ):
        return self.consolidar_memoria(
            x,
            y,
            etiqueta=etiqueta if etiqueta is not None else label,
            escalar_omega=escalar_omega if escalar_omega is not None else omega_scale,
        )

    def entrenar(
        self,
        x,
        y,
        vueltas=100,
        taza=0.01,
        optimizador="sgd",
        momentum=0.85,
        beta1=0.9,
        beta2=0.999,
        ancla_fuerza=0.0,
        *,
        epochs=None,
        lr=None,
        optimizer=None,
        anchor_strength=None,
    ):
        vueltas = epochs if epochs is not None else vueltas
        taza = lr if lr is not None else taza
        optimizador = optimizer if optimizer is not None else optimizador
        ancla_fuerza = anchor_strength if anchor_strength is not None else ancla_fuerza

        x_arr = _np_ascontiguousarray(x, dtype=np.float64)
        y_arr = _np_ascontiguousarray(y, dtype=np.float64)
        n = max(x_arr.shape[0], 1)
        inv_n = 1.0 / n
        capas = self.capas
        capas_inv = self._capas_inv

        for _ in range(vueltas):
            actual = x_arr
            for capa in capas:
                actual = capa.adelante(actual)

            if self._buf_error is None or self._buf_error.shape != actual.shape:
                self._buf_error = _np_empty(actual.shape, dtype=np.float64)
            _np_subtract(actual, y_arr, out=self._buf_error)
            self._buf_error *= inv_n
            error = self._buf_error

            for capa in capas_inv:
                error = capa.atras(
                    error,
                    taza=taza,
                    momentum=momentum,
                    optimizador=optimizador,
                    beta1=beta1,
                    beta2=beta2,
                    ancla_fuerza=ancla_fuerza,
                )

    def train(
        self,
        x,
        y,
        epochs=100,
        lr=0.01,
        optimizer="sgd",
        momentum=0.85,
        beta1=0.9,
        beta2=0.999,
        anchor_strength=0.0,
        *,
        vueltas=None,
        taza=None,
        optimizador=None,
        ancla_fuerza=None,
    ):
        return self.entrenar(
            x,
            y,
            vueltas=vueltas if vueltas is not None else epochs,
            taza=taza if taza is not None else lr,
            optimizador=optimizador if optimizador is not None else optimizer,
            momentum=momentum,
            beta1=beta1,
            beta2=beta2,
            ancla_fuerza=ancla_fuerza if ancla_fuerza is not None else anchor_strength,
        )

    fit = train

    def entrenar_legendario(
        self,
        x,
        y,
        vueltas=2500,
        taza_inicial=0.015,
        optimizador="adamw",
        momentum=0.85,
        beta1=0.9,
        beta2=0.999,
        ancla_fuerza=0.0,
        tol=1e-4,
        paciencia=120,
        max_sacudidas=3,
        reglas=None,
        log_cada=500,
        *,
        epochs=None,
        initial_lr=None,
        optimizer=None,
        anchor_strength=None,
        patience=None,
        max_shocks=None,
        rules=None,
        log_every=None,
    ):
        vueltas = epochs if epochs is not None else vueltas
        taza_inicial = initial_lr if initial_lr is not None else taza_inicial
        optimizador = optimizer if optimizer is not None else optimizador
        ancla_fuerza = anchor_strength if anchor_strength is not None else ancla_fuerza
        paciencia = patience if patience is not None else paciencia
        max_sacudidas = max_shocks if max_shocks is not None else max_sacudidas
        reglas = rules if rules is not None else reglas
        log_cada = log_every if log_every is not None else log_cada

        x_arr = _np_ascontiguousarray(x, dtype=np.float64)
        y_arr = _np_ascontiguousarray(y, dtype=np.float64)
        reglas = reglas or []
        n = max(x_arr.shape[0], 1)
        inv_n = 1.0 / n

        mejor_mse = float("inf")
        mejor_snap = self._clonar_pesos()
        sin_mejora = 0
        sacudidas = 0
        ultimo_disparo = {i: -10**9 for i in range(len(reglas))}

        ctx = {
            "epoca": 0,
            "mse": float("inf"),
            "err_max": float("inf"),
            "mejor_mse": mejor_mse,
            "sin_mejora": 0,
            "sacudidas": 0,
            "taza": float(taza_inicial),
            "optimizador": optimizador,
            "momentum": float(momentum),
            "ancla_fuerza": float(ancla_fuerza),
            "detener": False,
            "error": None,
        }

        historial = []
        eventos = []
        capas = self.capas
        capas_inv = self._capas_inv

        for vuelta in range(1, vueltas + 1):
            actual = x_arr
            for capa in capas:
                actual = capa.adelante(actual)

            if self._buf_error is None or self._buf_error.shape != actual.shape:
                self._buf_error = _np_empty(actual.shape, dtype=np.float64)
            _np_subtract(actual, y_arr, out=self._buf_error)
            error_raw = self._buf_error

            mse = float(np.mean(error_raw * error_raw))
            err_max = float(np.max(np.abs(error_raw)))

            if not np.isfinite(mse):
                self._restaurar_pesos(mejor_snap)
                self._sacudir_pesos(escala_ruido=0.1)
                ctx["taza"] = max(ctx["taza"] * 0.5, 1e-5)
                sin_mejora = 0
                eventos.append(
                    f"Época {vuelta}: explosión numérica -> restauró mejor estado y bajó lr a {ctx['taza']:.6f}"
                )
                continue

            if mse < mejor_mse - 1e-7:
                mejor_mse = mse
                mejor_snap = self._clonar_pesos()
                sin_mejora = 0
            else:
                sin_mejora += 1

            ctx["epoca"] = vuelta
            ctx["mse"] = mse
            ctx["err_max"] = err_max
            ctx["mejor_mse"] = mejor_mse
            ctx["sin_mejora"] = sin_mejora
            ctx["sacudidas"] = sacudidas
            ctx["error"] = error_raw

            if vuelta == 1 or vuelta % log_cada == 0 or vuelta == vueltas:
                historial.append((vuelta, mse, ctx["taza"], ctx["optimizador"]))

            if (err_max <= tol) and (mse <= tol):
                eventos.append(f"Época {vuelta}: objetivo alcanzado (MSE={mse:.6f}).")
                break

            for idx, regla in enumerate(reglas):
                cada = regla.get("cada", 1)
                cooldown = regla.get("cooldown", 1)
                if vuelta % cada != 0:
                    continue
                if vuelta - ultimo_disparo[idx] < cooldown:
                    continue
                if regla["condicion"](ctx):
                    nota = regla["accion"](self, ctx)
                    ultimo_disparo[idx] = vuelta
                    detalle = f" -> {nota}" if nota else ""
                    eventos.append(f"Época {vuelta} [Regla '{regla['nombre']}']{detalle}")

            if ctx["detener"]:
                eventos.append(f"Época {vuelta}: detención solicitada por regla.")
                break

            if sin_mejora >= paciencia:
                if sacudidas < max_sacudidas:
                    sacudidas += 1
                    ctx["sacudidas"] = sacudidas
                    self._restaurar_pesos(mejor_snap)
                    self._sacudir_pesos(escala_ruido=0.12 * sacudidas)
                    ctx["taza"] = min(ctx["taza"] * 1.15, 0.1)
                    sin_mejora = 0
                    ctx["sin_mejora"] = 0
                    eventos.append(
                        f"Época {vuelta}: estancado -> sacudida #{sacudidas}, lr={ctx['taza']:.5f}"
                    )
                else:
                    self._restaurar_pesos(mejor_snap)
                    ctx["taza"] = max(ctx["taza"] * 0.7, 1e-5)
                    sin_mejora = 0
                    ctx["sin_mejora"] = 0
                    eventos.append(
                        f"Época {vuelta}: rescate fino -> lr={ctx['taza']:.6f}"
                    )

            error_raw *= inv_n
            err_actual = error_raw
            for capa in capas_inv:
                err_actual = capa.atras(
                    err_actual,
                    taza=ctx["taza"],
                    momentum=ctx["momentum"],
                    optimizador=ctx["optimizador"],
                    beta1=beta1,
                    beta2=beta2,
                    ancla_fuerza=ctx["ancla_fuerza"],
                )

        self._restaurar_pesos(mejor_snap)
        return historial, eventos

    def legendary_train(
        self,
        x,
        y,
        epochs=2500,
        initial_lr=0.015,
        optimizer="adamw",
        momentum=0.85,
        beta1=0.9,
        beta2=0.999,
        anchor_strength=0.0,
        tol=1e-4,
        patience=120,
        max_shocks=3,
        rules=None,
        log_every=500,
        *,
        vueltas=None,
        taza_inicial=None,
        optimizador=None,
        ancla_fuerza=None,
        paciencia=None,
        max_sacudidas=None,
        reglas=None,
        log_cada=None,
    ):
        return self.entrenar_legendario(
            x,
            y,
            vueltas=vueltas if vueltas is not None else epochs,
            taza_inicial=taza_inicial if taza_inicial is not None else initial_lr,
            optimizador=optimizador if optimizador is not None else optimizer,
            momentum=momentum,
            beta1=beta1,
            beta2=beta2,
            ancla_fuerza=ancla_fuerza if ancla_fuerza is not None else anchor_strength,
            tol=tol,
            paciencia=paciencia if paciencia is not None else patience,
            max_sacudidas=max_sacudidas if max_sacudidas is not None else max_shocks,
            reglas=reglas if reglas is not None else rules,
            log_cada=log_cada if log_cada is not None else log_every,
        )


NeuralNetwork = RedNeuronal


# ==========================================
# 4. AYUDA / HELPME
# ==========================================

class _AyudaGuia:
    """Despliega la guía de uso bilingüe desde el archivo externo o el respaldo interno."""

    _RESPALDO = """============================================================
NEURALINK-SSAMMY — GUÍA RÁPIDA / QUICK GUIDE (ES / EN)
============================================================

[ES]
1. Backend y diagnóstico:
   nl.backend()          -> 'c_pure_vectorized', 'c_ctypes' o 'numpy_fallback'
   nl.arquitectura()     -> 'aarch64', 'x86_64', etc.
   nl.info_motor()       -> diccionario con backend, ruta del binario y plataforma

2. Activaciones y derivadas (float64):
   nl.sigmoid / nl.sigmoide / nl.sig    y derivadas: nl.d_sigmoid / nl.d_sigmoide / nl.d_sig
   nl.tanh / nl.tanh_act               y derivada: nl.d_tanh
   nl.relu                             y derivada: nl.d_relu
   nl.linear / nl.lineal               y derivadas: nl.d_linear / nl.d_lineal

3. Red neuronal y entrenamiento:
   red = nl.RedNeuronal([2, 8, 1], activaciones=["tanh", "sig"], peso_l2=1e-4)
   red.entrenar(X, Y, vueltas=500, taza=0.01, optimizador="adamw")
   historial, eventos = red.entrenar_legendario(X, Y, vueltas=2000)
   pred = red.predecir(X_test)

[EN]
1. Backend & diagnostics:
   nl.backend()          -> 'c_pure_vectorized', 'c_ctypes', or 'numpy_fallback'
   nl.architecture()     -> hardware architecture ('aarch64', 'x86_64', etc.)
   nl.info_motor()       -> dict with backend, binary path, and platform

2. Activations & derivatives (float64):
   nl.sigmoid / nl.sigmoide / nl.sig    & derivatives: nl.d_sigmoid / nl.d_sigmoide / nl.d_sig
   nl.tanh / nl.tanh_act               & derivative: nl.d_tanh
   nl.relu                             & derivative: nl.d_relu
   nl.linear / nl.lineal               & derivatives: nl.d_linear / nl.d_lineal

3. Neural network & training:
   net = nl.NeuralNetwork(architecture=[2, 8, 1], activations=["tanh", "sig"], weight_decay=1e-4)
   net.train(X, Y, epochs=500, lr=0.01, optimizer="adamw")
   history, events = net.legendary_train(X, Y, epochs=2000, initial_lr=0.015)
   preds = net.predict(X_test)
============================================================"""

    def __init__(
        self,
        base_dir: Path,
        nombres_archivo: tuple[str, ...] = ("DOCUMENTACION.md", "GUIA_NEURALINK.md", "README.md"),
    ):
        self._base_dir = base_dir
        self._nombres_archivo = nombres_archivo

    def leer_texto(self) -> str:
        for nombre in self._nombres_archivo:
            ruta = self._base_dir / nombre
            if ruta.is_file():
                try:
                    contenido = ruta.read_text(encoding="utf-8").strip()
                    if contenido:
                        return contenido
                except OSError:
                    continue
        return self._RESPALDO

    def __str__(self) -> str:
        return self.leer_texto()

    def __repr__(self) -> str:
        return self.leer_texto()

    def __call__(self, *args, **kwargs) -> str:
        texto = self.leer_texto()
        print(texto)
        return texto


helpme = _AyudaGuia(_BASE_DIR)

print(f"""

ES ⟩⟩

Hecho Por Sammy...
Estudiante de la UNEXEE en Guri...
Desde Su casa...
Desde Su pais(Venezuela)...
Haz print(nl.helpme) para desplegar la guia de uso...

COLABORADORES: ARIA & KAELA ✨

EN ⟩⟩

Made By Sammy...
Student of UNEXEE in Guri
From His home...
From His Country(Venezuela)...
Write print(nl.helpme) to deploy use guide...

COLLABORATORS: ARIA & KAELA✨
""")
