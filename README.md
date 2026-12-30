# Reconocimiento de dígitos manuscritos

Una red neuronal convolucional que reconoce números escritos a mano, del 0 al 9. Está hecha con TensorFlow y Keras, y se entrena en menos de un minuto en una computadora normal, sin tarjeta gráfica.

![Diez dígitos de prueba, cada uno con su valor real y el que predijo la red](imagenes/comparacion.png)

## Los datos

Usa [`load_digits`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), un conjunto que ya viene con scikit-learn, así que no hay que descargar nada aparte. Son 1797 imágenes de 8×8 píxeles en escala de grises, con valores de 0 a 16 que el programa pasa a la escala de 0 a 1:

- 1437 para entrenar. De ellas, un 20 % se aparta para validar.
- 360 para la prueba final, que la red no ve durante el entrenamiento.

## La red

| Capa | Qué hace | Salida |
|---|---|---|
| Convolución, 16 filtros de 3×3 | Busca trazos y bordes | 8×8×16 |
| Max pooling de 2×2 | Reduce la imagen a la mitad | 4×4×16 |
| Convolución, 32 filtros de 3×3 | Combina los trazos en formas | 4×4×32 |
| Aplanado y capa densa de 64 | Reúne toda la información | 64 |
| Capa densa de 10 con softmax | Da la probabilidad de cada dígito | 10 |

En total son 38 282 parámetros. Se entrena durante 30 épocas con el optimizador Adam.

## Resultados

La red acierta el **98,6 %** de las imágenes de prueba: 355 de 360. La semilla está fija, así que el resultado se repite al ejecutarlo en la misma computadora; en otra puede variar un poco. En diez entrenamientos con otras semillas quedó entre el 97,8 % y el 99,2 %.

![Matriz de confusión de los diez dígitos](imagenes/confusion.png)

La diagonal son los aciertos. El dígito que más le cuesta es el 8: falla 3 de 30.

Al terminar, el programa muestra:

- La exactitud total, y la precisión y la exhaustividad de cada dígito.
- La predicción de una imagen, con la probabilidad de cada dígito.
- Tres ventanas, una tras otra: la comparación del principio, la imagen de la predicción y la matriz de confusión. Cierra cada una para ver la siguiente.

<img src="imagenes/prediccion.png" width="300" alt="Un 6 de prueba ampliado, que la red reconoce como 6">

## Cómo ejecutarlo

Necesitas [uv](https://docs.astral.sh/uv/getting-started/installation/), que se encarga de instalar Python 3.13 y las librerías:

```bash
git clone https://github.com/lethc/handwritten-digit-recognition-sklearn.git
cd handwritten-digit-recognition-sklearn
uv run main.py
```

La primera vez instala TensorFlow, y todo ocupa unos 2 GB en el disco. Si aparecen avisos sobre CUDA, puedes ignorarlos: solo dicen que no encontró una tarjeta gráfica de NVIDIA.

## Archivos

| Archivo | Contenido |
|---|---|
| `main.py` | Todo el programa: datos, red, entrenamiento, métricas y gráficos |
| `pyproject.toml` y `uv.lock` | Librerías y sus versiones exactas |
| `imagenes` | Capturas de este README |
