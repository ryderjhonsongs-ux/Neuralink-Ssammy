import sys
from setuptools import setup, Extension

# ==========================================
# FLAGS DE COMPILACIÓN (Kaela & Aria)
# ==========================================
# Usamos flags portables. Quitamos -march=native y -ffast-math.
# Añadimos -fopenmp-simd para activar la vectorización del motor.c
if sys.platform == 'win32':
    extra_compile_args = ['/O2']
    libraries = []
else:
    extra_compile_args = ['-O3', '-fPIC', '-fopenmp-simd']
    libraries = ['m'] # Enlaza la librería matemática de C (libm)

# ==========================================
# DEFINICIÓN DE LA EXTENSIÓN EN C
# ==========================================
motor = Extension(
    'Neuralink.motor',           # Nombre del módulo compilado
    sources=['Neuralink/motor.c'], # Ruta al archivo C (dentro de la carpeta)
    include_dirs=['Neuralink'],    # Por si tienes headers (.h) ahí
    libraries=libraries,
    extra_compile_args=extra_compile_args,
)

# ==========================================
# CONFIGURACIÓN DEL PAQUETE
# ==========================================
setup(
    name='Neuralink-Ssammy',
    version='0.2.0',
    packages=['Neuralink'],
    ext_modules=[motor],
    install_requires=['numpy'],
    package_data={
        'Neuralink': ['*.c', '*.so', 'README.md'] # Incluye lo que tienes
    },
    include_package_data=True,
)
