# Detección de imágenes generadas por IA con generadores no vistos

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCLIP](https://img.shields.io/badge/OpenCLIP-ViT--L%2F14-412991)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Exactitud](https://img.shields.io/badge/exactitud%20generador%20no%20visto-97%25-brightgreen)

Un detector de imágenes sintéticas suele funcionar muy bien con el generador con el que se entrenó y bastante peor con uno nuevo. En la práctica el generador nuevo es justo el que importa, así que este proyecto mide la generalización de forma explícita: se entrena con unos generadores y se evalúa con otro que el modelo no ha visto nunca.

El detector final usa **CLIP ViT-L/14 congelado** y dos sondas lineales sobre sus capas intermedias, cuyas probabilidades se promedian. Se entrena con cada imagen dos veces, tal cual y con doble compresión JPEG, para que no pueda aprender el formato del archivo en lugar del contenido. Todas las decisiones (capas, regularización, ensemble, umbral) se tomaron con una validación anidada que solo usa la partición de entrenamiento. El modelo publicado se evaluó en prueba una sola vez, al final (un intento anterior con otro criterio de recompresión queda explicado en Limitaciones).

**Resultado:** 0,970 de exactitud media en el generador no visto (dejar uno fuera, prueba 1:1, siete pliegues). Una ResNet-50 afinada da 0,912 y la sonda lineal clásica sobre el embedding final de CLIP, 0,881. Además, el detector no depende del formato del archivo: con todo recomprimido en JPEG 90 mantiene 0,968, cuando la ResNet-50 cae a 0,661.

Incluye una **interfaz web** y una **API REST** que aceptan fotos en casi cualquier formato (JPEG, PNG, WEBP, BMP, GIF, TIFF, HEIC y AVIF) y responden si la imagen parece real o generada.

![Interfaz web del detector](imagenes/interfaz.png)

## Cómo funciona

1. **Rasgos congelados por capa.** Cada imagen pasa por CLIP ViT-L/14 (pesos de OpenAI) sin entrenarlo. De cada uno de sus 24 bloques se guardan el token de clase y la media de los tokens de parche. Las capas intermedias conservan más detalle de bajo nivel que la última y generalizan mejor a generadores nuevos.
2. **Dos vistas de la imagen.**
   - `clip_L14`: el preprocesado normal de CLIP (reescalar a 224 px y recortar). Ve la imagen entera.
   - `clip_L14_recorte`: un recorte central de 224 px **sin reducir**, que conserva las huellas de alta frecuencia del generador.
3. **Sondas.**
   - Una regresión logística sobre el token de clase de la capa 13 de la primera vista.
   - Otra sobre la media de las capas 13 a 23 (clase y parches) de la segunda.
   - El detector promedia las dos probabilidades.
4. **Entrenamiento sin atajo de formato.** Cada imagen de entrenamiento entra dos veces:
   - tal cual (reales JPEG, falsas PNG);
   - con doble JPEG: cada falsa se comprime antes con una calidad tomada de la distribución medida en las reales, y después todo se recomprime en JPEG 90.

   Así el formato no está ligado a la clase en ninguna de las dos condiciones.
5. **Umbral.** Se elige en validación en lugar de fijarlo en 0,5, porque las falsas de un generador no visto reciben probabilidades más bajas que las vistas.

## Datos

[Tiny-GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) es un subconjunto de [GenImage](https://genimage-dataset.github.io) (NeurIPS 2023) con 35.000 imágenes: 17.500 reales de ImageNet y 2.500 falsas de cada uno de siete generadores (ADM, BigGAN, GLIDE, Midjourney, Stable Diffusion 1.5, VQDM y Wukong).

- La ficha del dataset anuncia también Stable Diffusion 1.4, pero ninguna imagen lleva esa etiqueta.
- La partición `train` se usa para entrenar y validar, y `validation` como prueba.
- Hay muchas más reales que falsas, así que en cada entrenamiento y en cada evaluación se toman al azar (con semilla fija) tantas reales como falsas.
- Licencia CC BY-NC-SA 4.0: uso no comercial y citando el origen. Las imágenes no se incluyen en este repositorio.

## Protocolos de evaluación

- **Dejar un generador fuera** (`logo`, protocolo principal). Se entrenan siete modelos. Cada uno usa seis generadores y se evalúa con el séptimo, que no ha visto nunca.
- **Referencia de GenImage** (`sd15`). El protocolo original entrena solo con Stable Diffusion 1.4. Como Tiny-GenImage no lo incluye, aquí se entrena solo con Stable Diffusion 1.5, su continuación directa, y se evalúa con los siete generadores.

Entrenamiento y prueba están equilibrados 1:1. Para cada generador se calculan:
- la **exactitud** (métrica principal);
- el **F1**, con la clase falsa como positiva;
- el **AUC**.

**Robustez.** Las imágenes de prueba se vuelven a evaluar:
- recomprimidas en JPEG con calidad 90, 75 y 50;
- reducidas a la mitad;
- con doble JPEG (`doble_jpeg`): las falsas, comprimidas antes con calidades como las de las reales.

La condición `doble_jpeg` es la prueba sin atajo de formato.

### Validación anidada

La partición de prueba no se usó para elegir nada. Las reales de `train` se dividen una vez en 12.000 para entrenar y 2.000 para validar. Para cada par de generadores {A, B} (21 pares):
- se entrena con los otros cinco;
- se valida con las falsas de A y de B frente a las 2.000 reales de validación.

En el pliegue de prueba "sin X" se usa la configuración (y el umbral) con mejor exactitud en las validaciones donde X no intervino. Así se elige sin haber visto nunca el generador que luego se evalúa. Cada configuración se valida en dos condiciones, doble JPEG y archivos originales, y se elige por la media. Todo está registrado en [`resultados/busqueda_validacion.csv`](resultados/busqueda_validacion.csv). El diario de la búsqueda, con las hipótesis, los tiempos y los errores, está en [`resultados/DIARIO.md`](resultados/DIARIO.md).

## Resultados

Exactitud, F1 y AUC medios en el generador excluido (protocolo dejar uno fuera, siete pliegues, prueba 1:1). Todos los métodos se entrenan con los archivos tal como vienen salvo que se indique la mezcla.

| Detector | Exactitud | F1 | AUC | JPEG 90 | JPEG 50 | Doble JPEG | Mitad |
|---|---:|---:|---:|---:|---:|---:|---:|
| Espectro de frecuencia + logística | 0,732 | 0,687 | 0,821 | 0,729 | 0,736 | - | 0,473 |
| CLIP ViT-L/14, embedding final + logística | 0,881 | 0,869 | 0,953 | 0,789 | 0,717 | - | 0,741 |
| ResNet-50 afinada | 0,912 | 0,898 | 0,987 | 0,661 | 0,510 | - | 0,556 |
| CLIP embedding final, con mezcla | 0,874 | 0,866 | 0,953 | 0,899 | 0,854 | 0,902 | 0,734 |
| Capas intermedias, con mezcla, umbral 0,5 | 0,963 | 0,961 | 0,995 | 0,952 | 0,870 | 0,960 | **0,787** |
| **Capas intermedias, con mezcla, umbral validado (elegido)** | **0,970** | **0,970** | **0,995** | **0,968** | **0,940** | **0,972** | 0,693 |

Robustez por formato del modelo elegido:

| Condición | Exactitud | Dónde se midió |
|---|---:|---|
| Archivos originales (reales JPEG, falsas PNG) | 0,970 | test |
| Doble JPEG (sin atajo de formato) | 0,972 | test |
| Todo en JPEG 90 / 75 / 50 | 0,968 / 0,970 / 0,940 | test |
| Reducida a la mitad | 0,693 | test |
| JPEG y después WEBP 80 | 0,904 | validación (umbral 0,5) |
| HEIC, AVIF | sin medir | solo ejemplos sueltos en la API |

Las columnas de la derecha de la primera tabla dan la exactitud con las imágenes de prueba recomprimidas o reducidas. Las líneas base no se evaluaron con doble JPEG porque esa condición se definió después.

Exactitud en cada generador cuando se deja fuera:

| Detector | ADM | BigGAN | GLIDE | Midjourney | SD1.5 | VQDM | Wukong |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-50 afinada | 0,876 | 0,939 | 0,986 | 0,764 | 0,983 | 0,881 | 0,957 |
| CLIP embedding final | 0,894 | 0,946 | 0,952 | 0,749 | 0,921 | 0,837 | 0,866 |
| **Elegido** | **0,949** | **0,983** | **0,980** | **0,943** | 0,980 | **0,971** | **0,982** |

**Entrenado solo con SD1.5** (referencia de GenImage, media de los seis generadores no vistos): el elegido da 0,899 de exactitud, frente a 0,742 del embedding final de CLIP, 0,706 del espectro y 0,698 de la ResNet-50. Los generadores más alejados de Stable Diffusion siguen costando: ADM 0,774, BigGAN 0,838, VQDM 0,875.

Qué aporta cada pieza, en test:
- Capas intermedias frente al embedding final, con el mismo entrenamiento: de 0,874 a 0,963.
- Umbral elegido en validación (0,30-0,40 según el pliegue) frente a 0,5: de 0,963 a 0,970. En validación había dado una mejora parecida.
- La mezcla no mejora la exactitud con los archivos originales. Lo que hace es que la exactitud no se hunda al recomprimir: el embedding final pasa de 0,789 a 0,899 en JPEG 90.

Tablas completas por generador y perturbación: [`resultados/resumen.md`](resultados/resumen.md).

## El atajo del formato

En GenImage las reales son JPEG de ImageNet y las falsas, PNG sin comprimir. Un detector puede aprender a distinguir la compresión en lugar del generador ([Grommelt et al., 2024](https://arxiv.org/abs/2403.17608)). Aquí se comprobó en cuatro pasos, cada uno destapando un atajo más sutil:

| Paso | Entrenamiento | Qué pasó |
|---|---|---|
| 1 | Archivos originales | CLIP con recorte llega a 0,952 en validación, pero cae a 0,533 si todo se recomprime en JPEG 90: casi toda la señal era "PNG = falsa". La ResNet-50 de la línea base da 0,912 en test con los originales y 0,661 en JPEG 90. |
| 2 | Todo en JPEG 90 | Las reales llevan dos compresiones (la de ImageNet y la nuestra) y las falsas una. Validando con falsas comprimidas dos veces, la exactitud baja de 0,937 a 0,852: parte de lo aprendido era la doble compresión. |
| 3 | Falsas con calidad fija 95 y después JPEG 90 | Sube a 0,961, sospechosamente alto: la secuencia exacta 95 → 90 delata a las falsas. Con calidad aleatoria 70-98 baja a 0,901. |
| 4 | Calidad aleatoria 70-98 y después JPEG 90 | En test da 0,955 con doble JPEG pero solo 0,791 con los archivos originales: las falsas sin comprimir parecen reales (Midjourney 0,08). ImageNet usa calidad 96 en dos de cada tres fotos (estimado por la tabla de cuantización), así que el modelo aprendió "más artefactos = falsa". Este fallo se vio primero en test y está anotado en el diario. |
| Final | Originales y doble JPEG mezclados, con la primera calidad de las falsas tomada de la distribución de las reales | Validación 0,961 de media, equilibrada entre las dos condiciones (0,961 y 0,962). |

La comprobación que faltaba desde el principio es validar siempre en las dos condiciones: si un detector solo acierta con los archivos originales, o solo con todo recomprimido, está usando el formato.

## Qué se probó y qué no funcionó

Cada idea se probó primero con la validación anidada y se descartó si no mejoraba. Las cifras son las de la validación en el momento de la prueba, con el criterio de recompresión de entonces (el diario da el detalle), así que solo se comparan dentro de cada fila.

| Idea | Resultado en validación | Decisión |
|---|---|---|
| Capas intermedias de CLIP en lugar del embedding final | capa 13: 0,934 frente a 0,889 (con mezcla) | Se usa |
| Recorte sin reducir (huellas de alta frecuencia) | 0,938 solo; en ensemble con la vista normal, 0,961 | Se usa |
| Regularización de la logística (C entre 0,0001 y 1) | C bajo (0,0001-0,0003) es lo mejor | Se usa |
| Umbral elegido en validación | unos +1 punto en validación | Se usa |
| MLP en lugar de logística | 0,910 frente a 0,922 | Descartada |
| Afinar los 4 últimos bloques de CLIP (2 épocas) | 0,872 frente a 0,897 de la sonda en el mismo par, 30 veces más lento | Descartado |
| DINOv2 L/14 | 0,891 frente a 0,937 de CLIP | Descartado |
| EVA02 L/14 | 0,877; en el ensemble resta (0,963 → 0,958) | Descartado |
| SigLIP SO400M | 0,903; en el ensemble resta (0,970 → 0,953) | Descartado |
| Tercera sonda en el ensemble | 0,950-0,955 | Descartada |
| Concatenar rasgos en una sola logística | 0,960 frente a 0,963 del ensemble | Descartado |
| Cinco recortes sin reducir (centro y esquinas) para ver más de las imágenes grandes | 0,958 frente a 0,961 en el ensemble; Midjourney no mejora | Descartado |
| Añadir WEBP a la mezcla | WEBP de 0,904 a 0,932, originales de 0,962 a 0,953 | No se usa en el modelo publicado |
| Entrenar solo con doble JPEG (sin mezcla) | 0,885 de media: falla con las falsas PNG sin comprimir | Sustituido por la mezcla |
CLIP ViT-H/14, SigLIP2, DINOv2-g y ViT-bigG no se llegaron a probar por tiempo: cada extractor nuevo cuesta varias extracciones de 35.000 imágenes.

## Vídeo

El detector también se probó con vídeo, en [DeepAction v1](https://huggingface.co/datasets/faridlab/deepaction_v1), que tiene 100 vídeos reales de Pexels y seis generadores: AnimateDiff, CogVideoX, Runway, Stable Diffusion, Veo y VideoPoet. Cada vídeo se reduce a 8 fotogramas con ffmpeg y la probabilidad del vídeo es la media de la de sus fotogramas.

- **Tal cual no sirve.** Marca como IA casi todos los vídeos reales: exactitud 0,505, aunque con AUC 0,86.
- **Con una sonda lineal entrenada con vídeos** sobre las mismas capas congeladas de CLIP, la exactitud llega a 0,951 y a 0,920 de media con un generador no visto. Se evalúa siempre en acciones distintas de las de entrenamiento, con reales y falsos igualados a 512 px y H.264.

Método, tablas y limitaciones en [`video/README.md`](video/README.md).

## Interfaz web y API

Arranca con doble clic en `iniciar_api.bat` (Windows). El lanzador comprueba que existen el entorno `.venv` y el modelo, y abre el navegador en `http://127.0.0.1:8000` cuando el modelo ha cargado. Si ya estaba abierto en otra ventana, solo abre el navegador. Para otro puerto, `set PUERTO=8001` antes de lanzarlo.

La interfaz permite:
- arrastrar varias imágenes, elegirlas con un clic o pegarlas con Ctrl + V;
- ver en cada tarjeta la miniatura, el veredicto, la probabilidad en un indicador con la marca del umbral, y el formato, el tamaño y las dimensiones;
- recibir un aviso de confianza baja cuando la probabilidad queda a menos de 10 puntos del umbral, y errores claros si el archivo no es una imagen o pasa de 25 MB.

Una sección plegable resume cómo decide el modelo, sus resultados y sus limitaciones. Las imágenes se analizan en el propio equipo. También funciona en el móvil:

<img src="imagenes/interfaz_movil.png" alt="Interfaz en el móvil" width="300">

La API documentada está en `http://127.0.0.1:8000/docs`. La app de Streamlit anterior sigue disponible con `iniciar_app.bat`.

En otros sistemas:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

La documentación interactiva queda en `http://127.0.0.1:8000/docs`.

| Método | Ruta | Qué hace |
|---|---|---|
| GET | `/` | Interfaz web |
| GET | `/salud` | Estado, modelo cargado, dispositivo y umbral |
| POST | `/detectar` | Analiza una imagen (campo `archivo`) |
| POST | `/detectar/lote` | Analiza hasta 32 imágenes (campo `archivos`), en el mismo orden |

```bash
curl -F "archivo=@foto.heic" http://127.0.0.1:8000/detectar
```

```json
{"veredicto": "real", "probabilidad_ia": 0.0094, "modelo": "ensemble CLIP ViT-L/14 (capas intermedias)", "umbral": 0.35, "formato": "JPEG", "dimensiones": [500, 375]}
```

Detalles:
- Admite JPEG, PNG, WEBP, BMP, GIF (primer fotograma), TIFF, HEIC/HEIF y AVIF.
- Respeta la orientación EXIF y pone las transparencias sobre fondo blanco.
- Responde 415 si el archivo no es una imagen y 413 si pasa de 25 MB.
- El modelo se carga una vez y usa la GPU si la hay.

Pruebas: `pytest tests/test_api.py -q`.

## Uso

Requisitos: Python 3.10 o superior y, recomendada, una GPU con CUDA (8 GB bastan). Instala antes `torch` y `torchvision` con CUDA desde [pytorch.org](https://pytorch.org/get-started/locally/).

```bash
pip install -r requirements.txt

python scripts/descargar_datos.py      # unos 8,4 GB en data/raw
python scripts/preparar_datos.py       # extrae las imágenes y crea data/indice.csv

# líneas base
python scripts/experimento.py --metodo frecuencia --protocolo logo
python scripts/experimento.py --metodo clip       --protocolo logo
python scripts/experimento.py --metodo resnet50   --protocolo logo

# búsqueda con validación anidada (solo train)
python scripts/buscar.py extraer clip_L14 clip_L14_recorte --jpeg fi+90
python scripts/buscar_lote.py --mezcla

# evaluación única en test con la configuración elegida en cada pliegue
python scripts/evaluar_final.py --nombre clip_capas_mezcla_umbral --anidado --umbral validado
python scripts/resumen.py

# modelo de la app y de la API (los siete generadores)
python scripts/entrenar_app.py
streamlit run app.py
```

Para probar el código sin descargar nada, `python tests/crear_datos_juguete.py data_juguete` crea un índice pequeño con imágenes sintéticas.

## Estructura

```
configs/base.yaml          hiperparámetros, generadores y perturbaciones
src/detector_ia/
  datos.py                 índice, particiones por protocolo y perturbaciones
  extractores.py           redes congeladas, rasgos por capa con caché y recompresión JPEG
  sonda.py                 regresión logística en GPU (también por lotes) y MLP
  busqueda.py              validación anidada, registro y evaluación en test
  detector.py              detector final guardado en un archivo (app y API)
  web/                     interfaz web (HTML, CSS y JS sin dependencias externas)
  afinado.py               afinado parcial de CLIP (piloto descartado)
  rasgos.py, resnet.py     líneas base: espectro de frecuencia, CLIP final y ResNet-50
  metricas.py              exactitud, F1 y AUC por generador en prueba 1:1
scripts/
  experimento.py           líneas base
  buscar.py, buscar_lote.py  búsqueda con validación anidada
  evaluar_final.py         evaluación única en test
  entrenar_app.py          entrena modelos/detector.pt
  resumen.py               tablas de resultados/resumen.md
api.py, iniciar_api.bat    API REST e interfaz web (src/detector_ia/web)
app.py                     demo en Streamlit
tests/                     pruebas de la API y datos de juguete
imagenes/                  capturas de la interfaz
resultados/                CSV por método y protocolo, registro de validación y diario
video/                     detector de vídeo: fotogramas, evaluación en DeepAction y sonda de vídeo
```

## Limitaciones

- **Reducir la imagen** sigue siendo el punto débil: a la mitad de tamaño, la exactitud baja a 0,693. Con el umbral validado, más bajo, muchas reales reducidas pasan por falsas. Con umbral 0,5 se queda en 0,787.
- **Otras compresiones.** El modelo solo se entrenó con JPEG. En validación, con las imágenes convertidas a WEBP (calidad 80), la exactitud baja de 0,96 a 0,904. Añadir WEBP al entrenamiento la sube a 0,932, pero baja los archivos originales de 0,962 a 0,953, así que no se hizo; esa variante se entrena con `python scripts/entrenar_app.py --jpeg "0|fi+w80|fi+90"`. HEIC y AVIF solo se probaron con ejemplos sueltos: una foto real de ImageNet convertida a HEIC con la calidad por defecto de `pillow-heif` llegó a 0,72 (se clasifica como IA). Una foto que ya nació en HEIC en un móvil no tiene esa doble compresión, pero no se ha medido.
- Los siete generadores son de 2022 y 2023. Un buen resultado aquí no garantiza nada con generadores actuales (Flux, Midjourney v6 o posteriores, GPT-image).
- Tiny-GenImage tiene 2.500 imágenes por generador, mucho menos que GenImage completo.
- Todas las imágenes reales vienen de ImageNet, así que el contenido y el tamaño típico de las fotos también pueden delatar la clase.
- La primera evaluación en test de un criterio anterior de recompresión (calidad 70-98) reveló un fallo con los archivos originales. Ese fallo se vio primero en test, aunque luego se confirmó y corrigió solo con validación. Está documentado en el diario y sus resultados se guardan aparte en `resultados/intento_fr/`. Las cifras de arriba son de una única evaluación posterior.

## Referencias

- Zhu et al. *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image*. NeurIPS 2023.
- Ojha, Li y Lee. *Towards Universal Fake Image Detectors that Generalize Across Generative Models*. CVPR 2023 (sonda lineal sobre CLIP).
- Wang et al. *CNN-generated images are surprisingly easy to spot... for now*. CVPR 2020.
- Grommelt et al. *Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets*. 2024.
- Koutlis y Papadopoulos. *Leveraging Representations from Intermediate Encoder-blocks for Synthetic Image Detection*. ECCV 2024 (capas intermedias de CLIP).
