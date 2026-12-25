# Detección de imágenes generadas por IA con generadores no vistos

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCLIP](https://img.shields.io/badge/OpenCLIP-ViT--L%2F14-412991)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Exactitud](https://img.shields.io/badge/exactitud%20generador%20no%20visto-97%2C4%25-brightgreen)
![F1 prueba nueva](https://img.shields.io/badge/F1%20fuentes%20y%20generadores%20nuevos-0%2C984-brightgreen)
![F1 web](https://img.shields.io/badge/F1%20degradadas%20como%20en%20la%20web-0%2C946%E2%80%930%2C960-green)
![F1 prueba 1898](https://img.shields.io/badge/F1%201.898%20im%C3%A1genes%20IA%202025--2026-0%2C821-yellowgreen)

Un detector de imágenes sintéticas suele funcionar muy bien con el generador con el que se entrenó y bastante peor con uno nuevo. En la práctica el generador nuevo es justo el que importa, así que este proyecto mide la generalización de forma explícita: se entrena con unos generadores y se evalúa con otro que el modelo no ha visto nunca.

El detector usa **CLIP ViT-L/14 congelado** y tres sondas lineales sobre sus capas intermedias, cuyas probabilidades se promedian. Se entrena con cada imagen dos veces, tal cual y con doble compresión JPEG, para que no pueda aprender el formato del archivo en lugar del contenido. Además, el 40 % de las fotos reales de entrenamiento son **fotos actuales** (Unsplash y COCO), porque con solo ImageNet el detector confundía la fotografía moderna con IA. Todas las decisiones (capas, regularización, ensemble, proporción de fotos actuales, umbral) se tomaron con una validación anidada que solo usa datos de entrenamiento. Cada versión del modelo se evaluó en prueba una sola vez (las dos consultas, y un intento anterior con otro criterio de recompresión, están en el [diario](resultados/DIARIO.md)).

**Resultado:** 0,974 de exactitud media en el generador no visto (dejar uno fuera, prueba 1:1, siete pliegues). Una ResNet-50 afinada da 0,912 y la sonda lineal clásica sobre el embedding final de CLIP, 0,881. El detector no depende del formato del archivo: con todo recomprimido en JPEG 90 da 0,952, cuando la ResNet-50 cae a 0,661. Con **19 generadores de 2024-2025** que nunca vio ([OpenFake](eval_modernos/README.md): Flux, Midjourney 6, DALL-E 3, Imagen 4, GPT Image 1...) acierta el 85,8 %, y reconoce como reales el 97,6 % de las fotos actuales de prueba.

**Tercera versión:** entrenada también con 31.951 imágenes de más de 60 generadores de 2024-2026, 28.000 fotos reales más (Open Images y Unsplash) y una degradación que imita a las imágenes descargadas de internet. Distingue fotos reales actuales de imágenes de 2024-2026 con 0,985 de exactitud (0,928 con las imágenes reducidas y recomprimidas como en la web), y detecta el 98,5 % de las imágenes de cuatro familias de generadores que nunca vio. A cambio pierde algo en el protocolo de Tiny-GenImage (0,956 frente a 0,974). Detalle en [Tercera versión](#tercera-versión-imágenes-descargadas-de-la-web).

**Cuarta versión:** añade reales más variadas (ilustraciones, mapas y escaneos de Wikipedia y capturas de apps) y se elige con fuentes de reales que el modelo nunca ve, dando más peso a no marcar reales como IA. Con fotos reales de una fuente no vista (objetos del Met) acierta el 93,7 % de las reales en archivo original y el 72,0 % degradadas como en la web (antes 91,7 % y 64,8 %); en OpenFake sube del 71 % al 77,5 % de reales bien. A cambio detecta algo menos de falsas (97,4 % en web frente a 98,7 %). Detalle en [Cuarta versión](#cuarta-versión-menos-falsas-alarmas-con-fotos-reales).

**Quinta versión:** busca el mayor F1 (clase positiva: IA, siempre con tantas reales como falsas). Cambia las tres regresiones lineales por tres redes pequeñas (MLP) sobre las mismas capas de CLIP y les suma un CLIP afinado con LoRA que se entrena con la degradación web. Con una prueba nueva de fuentes y generadores que nunca había visto (Flickr30k y WikiArt frente a Kandinsky 2.2 y 3, Würstchen y Kolors) el F1 pasa de 0,886 a **0,984** con el archivo original y de 0,862 a **0,948** degradada como en la web. A cambio detecta menos falsas de algunos generadores recientes (Qwen-Image, Seedream 4, Flux 1.1 Pro) y deja más imágenes como dudosas. Detalle en [Quinta versión](#quinta-versión-más-f1-con-mlp-y-lora).

**Sexta versión, la que usa la app:** reentrena las MLP y la LoRA con unas 3.900 imágenes de IA de 2025-2026 (paisajes, producto, estudio e ilustración) y reales del mismo tipo. En una prueba nueva de 1.898 imágenes con generadores de 2025-2026 y el formato igualado entre clases, el F1 pasa de 0,805 a **0,821**: acierta más reales (89,5 % frente a 85,6 %) con la misma detección de IA (77 %) y menos dudosas. Con los archivos originales el F1 queda igual (0,802 frente a 0,805). Detalle en [Sexta versión](#sexta-versión-ia-de-2025-2026-y-una-prueba-de-1898-imágenes).

Incluye una **interfaz web** y una **API REST** que aceptan fotos en casi cualquier formato (JPEG, PNG, WEBP, BMP, GIF, TIFF, HEIC y AVIF) y responden si la imagen parece real o generada.

![Interfaz web del detector](imagenes/interfaz.png)

Imágenes de ejemplo de las capturas: un cuenco y una moneda del Met y una rana de PD12M (CC0), y una imagen de Midjourney 6 y otra de DALL-E 3 de datasets con licencia MIT.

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

## Segunda versión: fotos reales actuales

La [prueba con generadores recientes](eval_modernos/README.md) destapó un fallo que Tiny-GenImage no podía mostrar: el primer modelo detectaba el 95 % de las falsas de 2024-2025, pero solo reconocía como reales el 15 % de las fotos de stock de Pexels. Todas sus reales eran de ImageNet, y la fotografía actual, limpia y bien iluminada, se le parecía más a una imagen generada.

**Datos.** Se añadieron 14.000 fotos reales actuales, de fuentes distintas de las de esa prueba, para que siga siendo externa:
- 8.998 de [Unsplash](https://unsplash.com/data) (Lite Dataset, cuya licencia permite usarlas para entrenar modelos). Solo fotos con datos de cámara en el EXIF, a 1536 px.
- Las 5.000 de [COCO 2017](https://cocodataset.org) val (Flickr, licencias Creative Commons).

`scripts/descargar_reales_modernas.py` las vuelve a bajar; no se suben al repositorio. Se reparten de forma fija por el nombre del archivo: 70 % para entrenar, 15 % para validar y 15 % de prueba, que no se usó para elegir nada.

**Cómo se eligió.** En la validación anidada de 21 pares, una parte de las reales de entrenamiento se sustituye por fotos actuales, de modo que el entrenamiento sigue 1:1. Se mide la exactitud frente a los generadores no vistos con reales de ImageNet y con reales actuales, y se elige por la media de las dos.

| Validación | Exactitud (reales ImageNet) | Exactitud (reales actuales) | Fotos de Unsplash bien |
|---|---:|---:|---:|
| Sin fotos actuales | 0,975 | 0,671 | 5 % |
| 20 % de fotos actuales | 0,963 | 0,946 | 91 % |
| **40 % de fotos actuales (elegido, con una sonda más)** | 0,963 | 0,970 | 97 % |
| 60 % de fotos actuales | 0,950 | 0,965 | 98 % |

También se corrigió la activación de CLIP: los pesos de OpenAI usan QuickGELU, y open_clip cargaba el modelo con GELU. Con la activación correcta, la validación del ensemble sube de 0,961 a 0,965. Una tercera sonda, sobre las capas 8 a 12 del recorte, aporta medio punto más.

**Resultados en prueba** (segunda y última consulta del test, anotada antes en el diario):

| | Primer modelo | **Modelo general** |
|---|---:|---:|
| Tiny-GenImage, generador no visto (exactitud / F1 / AUC) | 0,970 / 0,970 / 0,995 | **0,974 / 0,974 / 0,997** |
| JPEG 90 / 75 / 50 | 0,968 / 0,970 / 0,940 | 0,952 / 0,955 / 0,916 |
| Doble JPEG / mitad | 0,972 / 0,693 | 0,963 / 0,668 |
| Entrenado solo con SD 1.5 | **0,899** | 0,838 |
| Fotos actuales de prueba reconocidas como reales (2.100) | sin medir (5 % de Unsplash en validación) | **97,6 %** (Unsplash 97,0 %, COCO 98,8 %) |
| OpenFake, 19 generadores de 2024-2025: exactitud / AUC | 0,776 / 0,896 | **0,858 / 0,939** |
| OpenFake: reales de Pexels bien | 15 % | **75 %** |
| OpenFake: falsas detectadas | **95 %** | 86 % |
| OpenFake solo con reales de LAION | **0,922** | 0,897 |

El modelo general gana donde más importa para la API: falla mucho menos con fotos reales actuales. A cambio, pierde 1-2 puntos con JPEG fuerte y en el protocolo de un solo generador, y detecta algo menos de falsas recientes. Los que más se le escapan son Midjourney 6 (47 % detectadas), Seedream 4 (40 %), GPT Image 1 (65 %) y DALL-E 3 (71 %). Fue el modelo de la API y la interfaz hasta la tercera versión. El primero se puede volver a entrenar con `python scripts/entrenar_app.py` sin `--modernas`.

## Tercera versión: imágenes descargadas de la web

Probado con imágenes de Google, el modelo general fallaba mucho. Dos causas, las dos visibles en validación:
- Las imágenes de la web llegan **reducidas, recortadas y recomprimidas** (miniaturas de 200-500 px, JPEG o WEBP de calidad media). A mitad de tamaño la exactitud ya caía a 0,668.
- Los **generadores de 2024-2025** se le escapaban: tras la degradación web solo detectaba entre el 25 % y el 38 % de sus imágenes.

**Degradación web.** `cadena_web` (en `src/detector_ia/ampliado.py`) simula una imagen descargada: a veces un recorte, reescalado del lado corto a 150-1024 px o miniatura de 200-500 px, JPEG o WEBP de calidad 50-95 (a veces dos veces) y a veces bordes. Hay dos variantes con semillas distintas: `web2` solo para entrenar y `web1` solo para validar y para la prueba.

**Datos nuevos** (descargados por los scripts de `scripts/`, no se suben al repositorio):

| Fuente | Tipo | Imágenes | Licencia |
|---|---|---:|---|
| [Rapidata text-to-image benchmark](https://huggingface.co/datasets/Rapidata/text-to-image-human-feedback-benchmark) | generadas por 61 modelos de 2024-2026 | 19.951 | CC BY 4.0 |
| [midjourney-v6-recap](https://huggingface.co/datasets/Photoroom/midjourney-v6-recap) (Photoroom) | Midjourney 6 | 6.000 | MIT |
| [DALL-E 3](https://huggingface.co/datasets/ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions) (ProGamerGov) | DALL-E 3 | 6.000 | MIT |
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) | fotos reales de Flickr | 15.000 | CC BY 2.0 |
| [Unsplash Lite](https://unsplash.com/data), segunda tanda | fotos reales | 13.128 | Unsplash Lite |

OpenFake y Pexels no se usan para entrenar, para que la prueba externa siga siendo externa.

**Particiones.** Las falsas nuevas se reparten por familia de generador: grok, seedream, reve y hunyuan solo aparecen en la prueba; ideogram, recraft, wan, luma y kling, solo en validación. El resto de familias se reparte 75/12,5/12,5 por imagen. Las reales nuevas se reparten 70/15/15 por el nombre del archivo. Todo sigue 1:1 entre reales y falsas.

**Cómo se eligió.** Validación anidada de 21 pares de generadores en cuatro condiciones (doble JPEG, web, mitad y originales), con la media de la exactitud en Tiny-GenImage, en reales actuales y en falsas recientes de familias vistas y no vistas. Se compararon la proporción de reales actuales (15 %, 25 % y 35 % de cada fuente) y la regularización. Ganó 35 % Unsplash/COCO y 35 % Open Images, con C tres veces mayor (0,939 en validación). En validación también se eligieron el umbral (0,35), una calibración de Platt para la probabilidad que se muestra y una **franja dudosa** (0,22-0,60), la que deja como mucho un 10 % de imágenes sin veredicto con la mejor exactitud fuera de ella. La elección se anotó en el [diario](resultados/DIARIO.md) antes de abrir la prueba, y la prueba se ejecutó una vez.

**Resultados en prueba, modelo de la app.** 6.300 fotos reales actuales (Unsplash, COCO y Open Images) y 7.308 falsas recientes, de las que 4.346 son de las cuatro familias que nunca vio:

| Condición | Exactitud 1:1 | Reales bien | Falsas bien | Familias nunca vistas | Dudosas | Reales bien fuera de la franja | Falsas bien fuera de la franja |
|---|---:|---:|---:|---:|---:|---:|---:|
| Archivo original | **0,985** | 0,974 | 0,996 | 0,994 | 4,2 % | 0,993 | 0,999 |
| Degradada como en la web | **0,928** | 0,869 | 0,987 | 0,985 | 14,1 % | 0,955 | 0,995 |

Reales bien con la degradación web, por fuente: Unsplash 0,871, COCO 0,911, Open Images 0,851.

**Tiny-GenImage, generador no visto** (dejar uno fuera, siete pliegues, umbral 0,35):

| Condición | Exactitud | Reales bien | Falsas bien | AUC | Modelo general anterior |
|---|---:|---:|---:|---:|---:|
| Archivos originales | 0,956 | 0,985 | 0,927 | 0,993 | **0,974** |
| Doble JPEG | 0,959 | 0,972 | 0,949 | 0,992 | **0,963** |
| JPEG 90 / 75 / 50 | 0,922 / 0,950 / **0,943** | | | | **0,952** / **0,955** / 0,916 |
| Mitad | **0,946** | 0,957 | 0,942 | 0,986 | 0,668 |
| Degradada como en la web | 0,858 | 0,887 | 0,839 | 0,938 | sin medir |

**Prueba externa con OpenFake** (19 generadores de 2024-2025 y reales de LAION y Pexels, ver [`eval_modernos`](eval_modernos/README.md)). Ojo: varias de sus familias (Midjourney 6, DALL-E 3, Flux, Imagen, GPT Image, Qwen) ya están en el entrenamiento de esta versión, así que para las falsas deja de ser una prueba de generador no visto. Las reales siguen siendo externas.

| | Modelo general | **Tercera versión** |
|---|---:|---:|
| Exactitud 1:1 / AUC | **0,858** / 0,939 | 0,832 / **0,942** |
| Falsas detectadas | 85,7 % | **95,1 %** |
| Reales bien (LAION y Pexels) | **85,8 %** | 71,3 % (Pexels 68,5 %) |
| Reales en la franja dudosa / tomadas por IA con seguridad (p >= 0,60) | | 33,4 % / 9,5 % |
| Midjourney 6 / Seedream 4 / GPT Image 1 detectadas | 47 % / 40 % / 65 % | **96 % / 83 % / 94 %** |
| Todo en JPEG 90: exactitud | | 0,756 |

**Qué empeora.**
- En el protocolo de Tiny-GenImage con los archivos originales baja de 0,974 a 0,956, y en JPEG 90 de 0,952 a 0,922. Los que más pierden son VQDM en JPEG 90 (solo detecta el 65 % de sus falsas) y ADM con los originales (76 %).
- Las fotos reales degradadas siguen siendo el punto débil: con la cadena web el 13 % supera el umbral. Con la franja dudosa, de las que reciben veredicto se toma por IA el 4,5 %.
- **Las reales de OpenFake** (LAION, imágenes de la web, y fotos de stock de Pexels): reconoce como reales el 71,3 %, frente al 85,8 % del modelo general. Un tercio cae en la franja dudosa y el 9,5 % se toma por IA con seguridad. Es la regresión más importante para usarlo con imágenes de internet: el modelo nuevo detecta muchas más falsas, pero desconfía más de las reales que no se parecen a las de su entrenamiento.
- En validación, los reales que más fallan son ilustraciones (0,61 de acierto), fotos editadas o HDR (0,79), capturas de pantalla con texto (0,81) y retratos (0,84).

Fue el modelo de la API y la interfaz hasta la cuarta versión; se conserva como `modelos/detector_ampliado.pt`. El modelo general se conserva como `modelos/detector_general.pt`.

## Cuarta versión: menos falsas alarmas con fotos reales

La tercera versión detectaba casi todas las imágenes generadas, pero desconfiaba de las fotos reales de fuentes que no había visto: en OpenFake solo reconocía como reales el 71 % de sus fotos reales. La validación no lo mostraba porque sus reales venían de las mismas fuentes que las de entrenamiento. Por eso esta versión hace dos cambios:

- **Fuentes enteras reservadas.** La validación usa fuentes que el modelo no ve nunca (PD12M y capturas de webs) y la prueba, otra distinta (el Met).
- **Reales más variadas para entrenar.** Se añaden ilustraciones, mapas, escaneos, diagramas y capturas de pantalla.

**Datos nuevos** (`scripts/descargar_reales_variadas.py`, bytes originales, no se suben al repositorio). Todos son de antes de los generadores actuales o tienen autoría humana conocida:

| Fuente | Contenido | Imágenes | Licencia | Uso |
|---|---|---:|---|---|
| [WIT](https://huggingface.co/datasets/wikimedia/wit_base) (Wikipedia, antes de 2021) | fotos, ilustraciones, mapas, escaneos, diagramas; miniaturas de 300 px | 7.000 | CC BY-SA | entrenamiento |
| [Rico](https://huggingface.co/datasets/creative-graphic-design/Rico) (2017) | capturas de apps Android | 3.000 | CC BY 4.0 | entrenamiento |
| [PD12M](https://huggingface.co/datasets/Spawning/PD12M), sin Wikimedia ni el Met | fotos de iNaturalist, museos y archivos | 1.500 | dominio público / CC0 | solo validación |
| [Capturas de webs](https://huggingface.co/datasets/silatus/1k_Website_Screenshots_and_Metadata) | páginas web completas | 298 | CC BY-NC-SA 4.0 | solo validación |
| [Met Museum Open Access](https://huggingface.co/datasets/metmuseum/openaccess) | The American Wing e Islamic Art | 3.000 | CC0 | solo prueba |

FiveK (fotos retocadas por expertos) se descartó porque son 600 GB en TIFF.

**Cómo se eligió.** Validación de 21 pares con las mismas cuatro condiciones de la tercera versión. El criterio da el doble de peso a las reales: (2 × reales bien + falsas bien) / 3, donde las reales son la media de las fuentes reservadas y de las reales actuales de validación. Además se exige detectar al menos el 95 % de las falsas recientes degradadas como en la web.

| Configuración | Criterio | Reales reservadas bien (web / original) | Falsas recientes web |
|---|---:|---:|---:|
| Modelo de la tercera versión | 0,889 | 0,664 / 0,785 | 0,960 |
| **25 % de reales variadas (elegida)** | **0,924** | **0,790 / 0,882** | 0,958 |

En validación se eligieron también el umbral (0,40), la calibración y la franja dudosa (0,29-0,62). La elección se anotó en el [diario](resultados/DIARIO.md) antes de abrir la prueba.

**Resultados en prueba** (una consulta). Las falsas son las 7.308 recientes de prueba; cada modelo usa su propio umbral y su franja:

| Condición | Modelo | Reales del Met bien | Reales actuales bien | Falsas bien | Familias nunca vistas bien |
|---|---|---:|---:|---:|---:|
| Archivo original | **cuarta versión** | **0,937** | **0,980** | 0,990 | 0,987 |
| | tercera versión | 0,917 | 0,974 | **0,996** | **0,994** |
| | modelo general | 0,924 | 0,874 | 0,548 | 0,411 |
| Degradada como en la web | **cuarta versión** | 0,720 | **0,881** | 0,974 | 0,969 |
| | tercera versión | 0,648 | 0,869 | **0,987** | **0,985** |
| | modelo general | **0,733** | 0,795 | 0,256 | 0,222 |

**OpenFake** (prueba externa, reales de LAION y Pexels; varias de sus familias de falsas ya están en el entrenamiento):

| Modelo | Exactitud / AUC | Reales bien (LAION / Pexels) | Falsas bien |
|---|---:|---:|---:|
| Modelo general | **0,858** / 0,939 | **85,8 %** (92,5 % / 75,0 %) | 85,7 % |
| Tercera versión | 0,832 / 0,942 | 71,3 % (73,0 % / 68,5 %) | **95,1 %** |
| **Cuarta versión** | 0,850 / **0,943** | 77,5 % (80,7 % / 72,4 %) | 92,5 % |

Con la franja dudosa, el 7,5 % de las reales de OpenFake se toma por IA con seguridad (antes el 9,5 %) y una de cada cuatro sale como dudosa.

**Qué empeora.** Detecta algo menos de falsas: con la degradación web pasa del 98,7 % al 97,4 % (del 98,5 % al 96,9 % en las familias que nunca vio) y en OpenFake del 95,1 % al 92,5 %; las que más se escapan son Seedream 4 (74 %), Flux 1.1 Pro (79 %) e Ideogram 3 (82 %). Con las reales de OpenFake recupera la mitad de lo perdido, pero sigue por debajo del modelo general. Las fotos del Met degradadas siguen costando: el 28 % supera el umbral, aunque buena parte cae en la franja dudosa (fuera de ella acierta el 84 % de las reales, frente al 79 % de la tercera versión).

Fue el modelo de la API y la interfaz hasta la quinta versión; se conserva como `modelos/detector_variadas.pt`. La tercera versión se conserva como `modelos/detector_ampliado.pt`.

## Quinta versión: más F1 con MLP y LoRA

El objetivo de esta ronda era subir el **F1** (clase positiva: IA, conjuntos 1:1), sobre todo con imágenes degradadas como en la web y con reales de fuentes que el modelo no ha visto.

**Modelo.**
- **Tres MLP** en lugar de las tres regresiones logísticas, sobre los mismos rasgos congelados de CLIP ViT-L/14: token de clase de la capa 13, media de las capas 13-23 del recorte sin reducir y media de las capas 8-12 del recorte. Son tres variantes (oculta de 512 con dropout 0,5; oculta de 1024; la primera con otra semilla), con épocas fijas y sin parada temprana.
- **CLIP afinado con LoRA** (rango 16 en los bloques desde el 6, cabeza sobre la capa 13), entrenado 2 épocas con todas las imágenes de entrenamiento. A cada imagen se le aplica al azar una de las condiciones (original, doble JPEG o la cadena web) y un volteo horizontal.
- Probabilidad final: 0,75 × media de las MLP + 0,25 × LoRA. Umbral 0,58, calibración de Platt y franja dudosa [0,19, 0,84), elegidos en validación.

**Cómo se eligió.** Una sola partición de validación con reales de fuentes reservadas (PD12M y capturas de webs) y reales actuales de validación, frente a falsas recientes de validación de familias vistas y no vistas, en original y con la cadena web. El criterio es el F1 medio de las dos condiciones; también se mira el peor corte (fuente de reales × familia de falsas × condición). Como las variantes y el umbral se eligen con esos mismos datos, la elección se hizo con la mitad A de cada grupo y se informa con la otra mitad:

| Modelo | F1 validación | Peor corte | F1 mitad B | Peor corte mitad B |
|---|---:|---:|---:|---:|
| Configuración anterior (lineal), reentrenada sin validación | 0,936 | 0,884 | 0,935 | 0,880 |
| MLP (512) | 0,965 | 0,924 | | |
| MLP grande (1024) | 0,966 | 0,925 | | |
| LoRA solo | 0,958 | 0,905 | | |
| **3 MLP + LoRA (elegido)** | **0,969** | **0,928** | **0,969** | **0,924** |

Para no recalcular los 110 GB de rasgos por capa se usa una caché compacta en float16 con solo las capas que usan los modelos (6,4 GB, `cache/seleccion`). Se comprobó que reproduce las predicciones del modelo anterior: diferencia máxima 0,0005 en unas 50.000 imágenes y un solo veredicto distinto.

**Prueba nueva** (`scripts/descargar_test_nuevo.py`), reservada antes de entrenar y consultada una sola vez. Ningún generador está entre los 63 recientes del entrenamiento ni en Tiny-GenImage. Se quitaron las reales que se parecen (dHash, distancia de 6 o menos) a alguna real de entrenamiento o validación (`scripts/duplicados_test_nuevo.py`): 45 de Flickr30k y 55 de WikiArt.

| Fuente | Tipo | Imágenes | Licencia |
|---|---|---:|---|
| [Flickr30k](https://huggingface.co/datasets/nlphuji/flickr30k) | fotos reales | 1.155 | términos de Flickr30k: investigación no comercial |
| [WikiArt](https://huggingface.co/datasets/huggan/wikiart) | pinturas y dibujos | 1.077 | sin licencia declarada en la ficha |
| [Kandinsky 2.2](https://huggingface.co/datasets/diffusers-parti-prompts/kandinsky-2-2) y [Würstchen](https://huggingface.co/datasets/diffusers-parti-prompts/wuerstchen) (Parti Prompts) | generadas | 1.632 + 1.632 | sin licencia declarada en la ficha |
| [Kandinsky 3](https://huggingface.co/datasets/Kyleyee/fake_kandinsky3_12k) | generadas | 280 | sin licencia declarada en la ficha |
| [Kolors](https://huggingface.co/datasets/krishnakalyan3/kolors-20k) | generadas | 160 | sin licencia declarada en la ficha |

Solo se usan para evaluar y no se suben al repositorio. Las falsas son PNG y las reales JPEG, así que en "original" las falsas pasan por doble JPEG, como en las pruebas anteriores.

**Resultados en prueba.** F1 y exactitud con tantas reales como falsas (cada fuente de reales pesa lo mismo); cada modelo usa su umbral:

| Prueba | Condición | F1 cuarta → quinta | Exactitud cuarta → quinta | Reales bien | Falsas bien |
|---|---|---:|---:|---:|---:|
| Anterior: Met y fotos actuales frente a 7.308 falsas recientes | original | 0,975 → **0,985** | 0,975 → **0,985** | 95,9 → **98,0 %** | 99,0 → 99,0 % |
| | web | 0,897 → **0,952** | 0,888 → **0,951** | 80,1 → **92,9 %** | 97,4 → 97,3 % |
| Solo fotos del Met (fuente no vista) | original | 0,965 → **0,976** | 0,964 → **0,976** | 93,7 → **96,2 %** | 99,0 → 99,0 % |
| | web | 0,864 → **0,927** | 0,847 → **0,923** | 72,0 → **87,3 %** | 97,4 → 97,3 % |
| Nueva: Flickr30k y WikiArt frente a 4 generadores nuevos | original | 0,886 → **0,984** | 0,872 → **0,984** | 74,5 → **97,4 %** | **99,8** → 99,4 % |
| | web | 0,862 → **0,948** | 0,843 → **0,949** | 70,4 → **96,7 %** | **98,1** → 93,1 % |

El cambio más grande está en las pinturas de WikiArt: el modelo anterior solo reconocía como reales el 49 % (45 % en web) y el nuevo, el 95 % (94 %). En Flickr30k los dos pasan del 99 % con el archivo original (99,6 % frente a 95,8 % en web). El modelo general de la segunda versión da 0,917 y 0,760 en la prueba nueva.

**OpenFake** (19 generadores de 2024-2025, reales de LAION y Pexels; varias de sus familias ya están en el entrenamiento):

| Condición | Modelo | F1 | Exactitud | AUC | Reales bien | Falsas bien |
|---|---|---:|---:|---:|---:|---:|
| Original | cuarta versión | 0,861 | 0,850 | 0,943 | 77,5 % | **92,5 %** |
| | **quinta versión** | **0,867** | **0,877** | **0,961** | **95,8 %** | 79,7 % |
| Todo en JPEG 90 | cuarta versión | 0,782 | 0,760 | 0,872 | 65,8 % | **86,1 %** |
| | **quinta versión** | **0,835** | **0,850** | **0,924** | **93,7 %** | 76,2 % |

**Qué empeora.**
- **Detecta menos falsas de algunos generadores.** En OpenFake solo detecta el 39 % de Qwen-Image, el 52 % de Seedream 4, el 58 % de Flux 1.1 Pro y el 65 % de Ideogram 3. En la prueba nueva degradada como en la web baja a 91,9 % en Kandinsky 2.2 y 93,0 % en Würstchen (antes 97,2 % y 98,7 %).
- **Más dudosas.** La franja dudosa es más ancha: con la degradación web queda sin veredicto claro el 17 % de la prueba anterior y el 26 % de la nueva (antes el 16 % y el 17 %). A cambio casi nunca toma una real por IA con seguridad: el 2,2 % en web, antes el 7,6 %.
- **Muchas dudosas en OpenFake.** Cae en la franja dudosa el 29 % de sus reales y el 38 % de sus falsas (38 % y 36 % en JPEG 90). Solo el 0,9 % de las reales se toma por IA con seguridad.
- **Más lento.** Además de CLIP congelado pasa por el CLIP con LoRA: 61 ms por imagen suelta en una RTX 4060 Laptop, frente a 38 ms (35 y 24 ms en lotes de 32).

**Cuántas veces se ha consultado cada prueba.** La prueba nueva, una vez (esta). Las fotos actuales y las falsas recientes de prueba, tres veces (tercera, cuarta y quinta versión); las del Met, dos. OpenFake, cinco. La prueba de Tiny-GenImage no se ha vuelto a consultar desde la tercera versión. Las pruebas que ya se habían consultado no se usaron para elegir nada en esta ronda.

Fue el modelo de la API y la interfaz hasta la sexta versión; se conserva como `modelos/detector_quinta.pt` (47 MB, con los pesos de LoRA dentro). La cuarta versión se conserva como `modelos/detector_variadas.pt`.

## Sexta versión: IA de 2025-2026 y una prueba de 1.898 imágenes

La prueba con 200 imágenes de la web (F1 0,832) mostró que fallaba con IA reciente en paisajes fotorrealistas, fotos de producto y estudio e ilustraciones. Esta ronda hace una prueba mucho más grande y reentrena con IA de 2025-2026 de esos tipos.

**Prueba de 1.898 imágenes** (`scripts/test2000.py`, fuera del repositorio):
- 949 reales y 949 generadas, cerradas con semilla fija antes de predecir.
- Reales de siete fuentes: Flickr2K, DOCCI, Fashionpedia, Amazon Berkeley Objects, Street View, Danbooru anterior a 2021 y capturas de ScreenSpot.
- Generadas de seis fuentes y unos doce generadores de 2025-2026: FLUX.2 klein, Z-Image Turbo, Nano Banana Pro, Gemini 3.1 Flash Image o GPT Image 2, GPT Image 1 en anime, y GPT-4o, Imagen 4 Ultra, Reve, Aurora, Ideogram, Runway Frames y HunyuanImage 2.1 de Rapidata.
- Nueve tipos de contenido (personas, calle, comida, producto, animales, paisajes, estudio, ilustración y capturas) en la misma proporción en las dos clases.
- Fuera todo lo que se parece (dHash, distancia de 6 o menos) a cualquier imagen de entrenamiento, validación o pruebas anteriores. Fuera también el posible contenido no apto, detectado con CLIP.
- Ninguna fuente pasa de 200 por clase.
- Origen y licencia de cada imagen en `origen.csv`.

No llegó a 2.000: no había más candidatas válidas con los tipos igualados.

Como el formato del archivo podría delatar la clase, se mide también una **copia igualada**: las dos clases con la misma mezcla de formatos (60 % JPEG, 25 % WEBP, 15 % PNG), la misma recompresión (calidad 70-95) y un lado máximo de 1024 px. La copia igualada es la cifra principal.

**Datos nuevos de entrenamiento** (`scripts/sexta_datos.py`), unas 3.900 imágenes después de quitar duplicados y contenido no apto:
- IA: FLUX.2, FLUX.2 klein 9B, Qwen-Image-2512, GPT Image 1, GPT-4o, Midjourney 6.1, Nano Banana Pro, Persona-Fluxed, ilustraciones en blanco y negro, Lumina y Recraft.
- Reales del mismo tipo: DIV2K, FFHQ, Lamoda, productos de Amazon e ImageNet-R (dibujos, pinturas y cómics).
- Qwen-Image-2512 y Lamoda quedan enteras para validación.
- Las dos clases pasan por la misma recompresión.

Las fuentes de la prueba, OpenFake y las 200 imágenes de la web no se usan para entrenar.

**Cómo se eligió** (`scripts/sexta_ronda.py`). Se compararon, de lo más barato a lo más caro, cuatro opciones:
- solo cambiar el umbral;
- reentrenar las tres MLP con los datos nuevos;
- añadir además una LoRA reentrenada una época desde la anterior;
- la misma LoRA con más peso.

El criterio fue la media del F1 medio y del peor grupo en validación, original y degradada como en la web. Los umbrales se eligieron en la mitad A y se informa con la mitad B. Además, las reales de la validación web debían acertarse al menos en un 95 %.

| Modelo | Umbral | F1 mitad A | Peor grupo A | F1 mitad B | Peor grupo B | Reales bien, web (B) |
|---|---:|---:|---:|---:|---:|---:|
| Quinta versión | 0,58 | 0,942 | 0,857 | 0,946 | 0,864 | 93,8 % |
| Quinta versión con otro umbral | 0,68 | 0,942 | 0,874 | 0,942 | 0,851 | 95,9 % |
| MLP nuevas + LoRA anterior | 0,62 | 0,967 | 0,918 | 0,964 | 0,911 | 96,3 % |
| **MLP nuevas + LoRA nueva (elegido)** | **0,62** | **0,968** | **0,924** | **0,966** | **0,920** | **96,5 %** |
| Lo mismo con LoRA al 40 % | 0,57 | 0,969 | 0,919 | 0,971 | 0,927 | 95,6 % |

Calibración de Platt y franja dudosa [0,20, 0,83) se eligieron con toda la validación. En validación las dudosas bajan mucho con las reales nuevas: del 39 % al 17 % en original y del 46 % al 23 % en web.

**Resultados en la prueba de 1.898**, consultada una vez con cada modelo. Entre paréntesis, el IC del 95 % por remuestreo.

| Archivos | Modelo | F1 | Exactitud | Reales bien | IA bien | Dudosas reales / IA |
|---|---|---:|---:|---:|---:|---:|
| Igualados | quinta versión | 0,805 (0,785-0,823) | 0,813 | 85,6 % | 77,0 % | 43 % / 44 % |
| | **sexta versión** | **0,821** (0,803-0,840) | **0,832** | **89,5 %** | 77,0 % | **39 % / 36 %** |
| Originales | quinta versión | **0,805** (0,785-0,826) | 0,821 | 90,5 % | **73,8 %** | 35 % / 47 % |
| | sexta versión | 0,802 (0,782-0,822) | **0,823** | **93,0 %** | 71,5 % | **32 % / 40 %** |

La mejora principal está en las reales:
- Producto: de 83 % a 92 % de aciertos.
- Ilustraciones de Danbooru y fotos de DOCCI: aciertan más.
- Las ilustraciones generadas se detectan mejor: 90 % → 99 %.

Lo que más se escapa con los dos modelos:
- Paisajes generados: solo se detecta un 52 %.
- FLUX.2 klein 4B: 58 %.
- Producto de Gemini 3.1 Flash Image o GPT Image 2: 76 % → 69 %, empeora.
- Las IA grandes (lado de 1281 a 2048 px) en original: 84 % → 73 %.

Desglose completo en `resultados/sexta/fallos_prueba_1898.csv`.

**Pruebas anteriores** con el nuevo modelo (umbral de cada uno):

| Prueba | Condición | F1 quinta → sexta | Reales bien | Falsas bien | Dudosas |
|---|---|---:|---:|---:|---:|
| Anterior (Met, fotos actuales y falsas recientes) | original | 0,985 → **0,986** | 98,0 → **98,4 %** | **99,0** → 98,8 % | 6,5 → **6,1 %** |
| | web | 0,952 → **0,960** | 92,9 → **95,2 %** | **97,3** → 96,7 % | 17,3 → **15,9 %** |
| Nueva (Flickr30k y WikiArt frente a 4 generadores) | original | 0,984 → **0,987** | 97,4 → **98,2 %** | **99,4** → 99,2 % | 16,8 → **15,8 %** |
| | web | **0,948** → 0,946 | 96,7 → **97,6 %** | **93,1** → 91,9 % | 25,8 → **23,7 %** |
| OpenFake | original | 0,867 → **0,868** | 95,8 → **96,5 %** | **79,7** → 79,4 % | |
| | JPEG 90 | 0,835 → **0,843** | 93,7 → **94,7 %** | 76,2 → **76,7 %** | |
| 200 imágenes de la web (no independiente) | original | 0,832 → **0,859** | 99 → 99 % | 72 → **76 %** | |

Las 200 imágenes de la web guiaron qué tipos se reforzaron en esta ronda, así que no cuentan como prueba independiente.

**Qué empeora.**
- **Con los archivos originales de la prueba grande, detecta algo menos de IA:** 73,8 % → 71,5 %. Empeora sobre todo en las imágenes grandes y en las fotos de producto de Gemini y GPT Image 2. El F1 queda igual (0,805 → 0,802).
- **En OpenFake** detecta menos Qwen-Image (39 % → 32 %), Seedream 4 (52 % → 48 %) y Flux 1.1 Pro en JPEG 90 (79 % → 70 %). A cambio, GPT Image 1 sube de 79 % a 92 %.
- **Sigue habiendo muchas dudosas** con imágenes de la web: entre un tercio y dos quintos de la prueba grande.

**Cuántas veces se ha consultado cada prueba.**
- La prueba de 1.898: una vez con cada modelo.
- La prueba nueva de la quinta versión: dos veces.
- Las fotos actuales y falsas recientes: cuatro veces.
- Las fotos del Met: tres veces.
- OpenFake: seis veces.

Es el modelo que usan la API y la interfaz (`modelos/detector.pt`). La quinta versión se conserva como `modelos/detector_quinta.pt` (idéntica a `detector_f1.pt`). Para volver a ella basta copiarla sobre `modelos/detector.pt`.

## Séptima ronda: redes más grandes (piloto, no se escala)

**Lección de la sexta versión.** En validación el criterio subió de 0,944 a 0,967. En la prueba de 1.898 imágenes, en cambio, el F1 solo pasó de 0,805 a 0,821. La validación construida con los datos de entrenamiento no representa bien las imágenes reales de internet.

Por eso, desde esta ronda la prueba de 1.898 deja de ser una prueba y pasa a ser **desarrollo**:
- ya se miraron sus fallos;
- sirve para comparar y elegir umbrales, nunca para entrenar pesos;
- se elige en la mitad A y se informa en la mitad B.

Se añade también una validación con fuentes enteras fuera del entrenamiento: Qwen-Image-2512, Lamoda, PD12M, webs y familias de falsas de validación.

**Prueba final nueva** (`scripts/septima_prueba.py`), cerrada antes de predecir y todavía sin consultar:
- 688 imágenes, 344 reales y 344 generadas, de fuentes que no se habían usado en nada.
- Reales: publicaciones de Reddit, Tumblr y Bluesky (So-Fake-OOD) y fotos de Flickr (KonIQ-10k).
- Generadas: 15 generadores de 2024-2026 de So-Fake-OOD (FLUX.2, GPT Image 1.5 y 2, Nano Banana 2, Seedream 4.5, Imagen 4, HiDream, Recraft v3, Ideogram 2 y 3 y otros) y CivitAI.
- Los mismos controles que la de 1.898: duplicados, contenido no apto, tipos igualados y copia con formatos igualados.
- No llegó a 1.000 porque había pocas reales de fuentes nuevas. KonIQ y Reddit aportan 150 de las 344 reales cada una.

**Piloto** (`scripts/septima_piloto.py`, `resultados/septima/piloto.csv`). La receta es la misma para todas las redes:
- 3.000 imágenes de entrenamiento, en doble JPEG y con la cadena web;
- token de clase y media de parches en cuatro profundidades;
- regresión logística sobre esos rasgos;
- recorte sin reducir (las teselas usan cinco recortes).

F1 en la mitad B de desarrollo con el formato igualado:

| Extractor | Sonda sola | Modelo actual + sonda | Reales bien (sonda) | IA bien (sonda) | AUC fuera, web |
|---|---:|---:|---:|---:|---:|
| CLIP ViT-L/14 de OpenAI (el actual) | 0,798 | 0,845 | 80,1 % | 80,2 % | 0,963 |
| EVA02-L/14 CLIP | 0,788 | 0,845 | 70,8 % | 84,9 % | 0,956 |
| CLIP actual con cinco teselas sin reducir | 0,813 | 0,838 | 74,8 % | 86,6 % | 0,964 |
| DINOv2 ViT-L/14 con registros | 0,723 | 0,809 | 57,4 % | 81,9 % | 0,940 |
| SigLIP2 SO400M a 512 px | 0,707 | 0,813 | 46,2 % | 85,5 % | 0,895 |
| *Modelo actual completo (sexta versión)* | *0,833* | | *84,6 %* | *83,0 %* | |

**Conclusión: no se escala.** La condición era ganar al menos 0,02 de F1 en desarrollo, y ninguna red la cumple:
- La mejor son las cinco teselas: +0,015 frente al mismo CLIP con un solo recorte.
- Las redes más grandes o distintas (SigLIP2, DINOv2, EVA02) quedan por debajo. Detectan igual o más IA, sobre todo paisajes y FLUX.2 klein, pero toman muchas más reales por IA.
- Mezclar el modelo actual con una sonda sube el F1 de 0,833 a 0,845, pero esa misma subida se consigue con la sonda del extractor actual: no viene de una red más grande.

La prueba final queda cerrada y sin consultar para una ronda que sí cambie el modelo.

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
| MLP en lugar de logística | 0,910 frente a 0,922 con Tiny-GenImage; con todos los datos de la quinta versión, F1 0,965 frente a 0,936 | Descartada al principio; se usa desde la quinta versión |
| Afinar los 4 últimos bloques de CLIP (2 épocas) | 0,872 frente a 0,897 de la sonda en el mismo par, 30 veces más lento | Descartado |
| Afinar CLIP con LoRA y la cadena web (quinta versión) | F1 0,958 solo; sumado a las MLP con peso 0,25, de 0,966 a 0,969 | Se usa |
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
{"veredicto": "real", "probabilidad_ia": 0.0016, "puntuacion": 0.0188, "modelo": "CLIP ViT-L/14: cabezas MLP sobre capas intermedias + afinado LoRA", "umbral": 0.62, "umbral_probabilidad": 0.6282, "franja_dudosa": [0.2, 0.83], "formato": "HEIF", "dimensiones": [500, 333]}
```

Detalles:
- Admite JPEG, PNG, WEBP, BMP, GIF (primer fotograma), TIFF, HEIC/HEIF y AVIF.
- Respeta la orientación EXIF y pone las transparencias sobre fondo blanco.
- Responde 415 si el archivo no es una imagen y 413 si pasa de 25 MB.
- El modelo se carga una vez y usa la GPU si la hay.
- Tiempo por imagen en una RTX 4060 Laptop: el modelo hace 61 ms por imagen suelta y 35 ms por imagen en lotes de 32 (la cuarta versión, 38 y 24 ms). Por HTTP son unos 0,08 s por petición; la primera tarda más (1,2 s). `umbral` y `franja_dudosa` van en la escala de la puntuación; `umbral_probabilidad` es el mismo umbral en la probabilidad calibrada que se muestra.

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

# modelo general: fotos reales actuales en el entrenamiento
python scripts/descargar_reales_modernas.py
python scripts/evaluar_general.py --nombre general_modernas --modernas 0.4 --umbral 0.3 --config "clip_L14q:c13 [{\"C\": 0.0003, \"tipo\": \"logistica\"}] || clip_L14q_recorte:cp13-23m [{\"C\": 0.001, \"tipo\": \"logistica\"}] || clip_L14q_recorte:cp8-12m [{\"C\": 0.001, \"tipo\": \"logistica\"}]"

# modelo general anterior (los siete generadores; misma --config)
python scripts/entrenar_app.py --modernas 0.4 --umbral 0.3 --config "..." --destino modelos/detector_general.pt

# tercera versión: falsas de 2024-2026, más reales y degradación web
python scripts/descargar_falsas_modernas.py --ficheros 24
python scripts/descargar_mj_dalle.py
python scripts/descargar_openimages.py
python scripts/descargar_reales_modernas.py --desde 9000 --carpeta unsplash2
python scripts/evaluar_ampliado.py --nombre ampliado --umbral 0.35 --franja 0.22 0.60 --frac-mod 0.35 --frac-oi 0.35 --config "clip_L14q:c13 [{\"C\": 0.0009, \"max_iter\": 100}] || clip_L14q_recorte:cp13-23m [{\"C\": 0.003, \"max_iter\": 100}] || clip_L14q_recorte:cp8-12m [{\"C\": 0.003, \"max_iter\": 100}]"
python scripts/entrenar_ampliado.py --umbral 0.35 --frac-mod 0.35 --frac-oi 0.35 --platt 1.6406 0.8612 --franja 0.22 0.60 --destino modelos/detector.pt --config "clip_L14q:c13 [{\"C\": 0.0009, \"max_iter\": 100}] || clip_L14q_recorte:cp13-23m [{\"C\": 0.003, \"max_iter\": 100}] || clip_L14q_recorte:cp8-12m [{\"C\": 0.003, \"max_iter\": 100}]"
python scripts/evaluar_openfake.py --modelo modelos/detector_ampliado.pt --nombre ampliado

# cuarta versión: reales variadas y fuentes reservadas (valida, prueba una vez y guarda modelos/detector_variadas.pt)
python scripts/descargar_reales_variadas.py
python scripts/evaluar_variadas.py --nombre variadas --umbral 0.40 --franja 0.29 0.62 --platt 1.6250 0.4120 --frac-mod 0.30 --frac-oi 0.30 --frac-var 0.25 --config "clip_L14q:c13 [{\"C\": 0.0009, \"max_iter\": 100}] || clip_L14q_recorte:cp13-23m [{\"C\": 0.003, \"max_iter\": 100}] || clip_L14q_recorte:cp8-12m [{\"C\": 0.003, \"max_iter\": 100}]"
python scripts/evaluar_openfake.py --modelo modelos/detector.pt --nombre variadas

# quinta versión: MLP + LoRA elegidos por F1 y prueba nueva (guarda modelos/detector_f1.pt)
python scripts/descargar_test_nuevo.py      # Flickr30k, WikiArt, Kandinsky 2.2/3, Würstchen y Kolors en data/test_nuevo
python scripts/duplicados_test_nuevo.py     # quita las reales que se parecen a las de entrenamiento
python scripts/f1_validacion.py log mlp mlp_grande mlp_s1                # cabezas, validación de una partición
python scripts/piloto_lora_web.py --n 200000 --epocas 2 --nombre lora_total   # CLIP con LoRA con todo el entrenamiento
python scripts/f1_validacion.py --puntuar --mitades log mlp lora_total
python scripts/evaluar_f1.py                # elige en la mitad A, guarda el modelo y consulta la prueba una vez
python scripts/evaluar_openfake.py --modelo modelos/detector_f1.pt --nombre f1

# sexta versión: prueba de 1.898 y reentreno con IA de 2025-2026 (guarda modelos/detector_sexta.pt)
python scripts/test2000.py pool; python scripts/test2000.py tipos; python scripts/test2000.py elegir; python scripts/test2000.py igualar
python scripts/test2000.py evaluar actual; python scripts/test2000.py global actual 0.58   # con la API en marcha
python scripts/sexta_datos.py bajar; python scripts/sexta_datos.py indice
python scripts/sexta_ronda.py rasgos; python scripts/sexta_ronda.py actual; python scripts/sexta_ronda.py mlp; python scripts/sexta_ronda.py lora; python scripts/sexta_ronda.py elegir
python scripts/sexta_tests_anteriores.py; python scripts/sexta_fallos.py
python scripts/evaluar_openfake.py --modelo modelos/detector_sexta.pt --nombre sexta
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
  modernas.py              fotos reales actuales (Unsplash y COCO) en entrenamiento y validación
  ampliado.py              tercera y cuarta versión: falsas de 2024-2026, Open Images, reales variadas, degradación web y particiones
  lora.py                  CLIP con LoRA y cabeza sobre la capa 13 (quinta versión)
  web/                     interfaz web (HTML, CSS y JS sin dependencias externas)
  afinado.py               afinado parcial de CLIP (piloto descartado)
  rasgos.py, resnet.py     líneas base: espectro de frecuencia, CLIP final y ResNet-50
  metricas.py              exactitud, F1 y AUC por generador en prueba 1:1
scripts/
  experimento.py           líneas base
  buscar.py, buscar_lote.py  búsqueda con validación anidada
  evaluar_final.py         evaluación única en test
  entrenar_app.py          entrena el primer modelo y el general (--modernas 0.4 para el modelo general)
  entrenar_ampliado.py     entrena el modelo de la tercera versión
  evaluar_variadas.py      cuarta versión: entrena el modelo de la app y lo compara en prueba con los anteriores
  evaluar_ampliado.py      prueba única de la tercera versión (Tiny-GenImage y reales/falsas actuales, con degradación web)
  descargar_reales_modernas.py  baja las fotos de Unsplash y COCO
  descargar_falsas_modernas.py, descargar_mj_dalle.py, descargar_openimages.py  datos de la tercera versión
  descargar_reales_variadas.py  reales variadas y fuentes reservadas de la cuarta versión
  evaluar_general.py       evaluación única en test del modelo general
  evaluar_openfake.py      mide un modelo guardado con OpenFake (funciones de eval_modernos)
  descargar_test_nuevo.py, duplicados_test_nuevo.py  prueba nueva de la quinta versión y control de duplicados
  f1_validacion.py         validación por F1 de las cabezas (lineal y MLP), con mitades A y B
  piloto_lora_web.py       entrena el CLIP con LoRA con la cadena web
  evaluar_f1.py            quinta versión: elección, modelo de la app y prueba única
  web_prueba.py, web_*.py  prueba con 200 imágenes de la web
  test2000.py              sexta versión: prueba de 1.898 imágenes, copia igualada y cifras globales
  sexta_datos.py           datos de entrenamiento de IA 2025-2026 y reales del mismo tipo
  sexta_ronda.py           rasgos, MLP, LoRA y elección en validación de la sexta versión
  sexta_tests_anteriores.py, sexta_fallos.py  pruebas anteriores y análisis de fallos
  septima_prueba.py, septima_piloto.py  prueba final nueva y piloto de extractores más grandes
  resumen.py               tablas de resultados/resumen.md
api.py, iniciar_api.bat    API REST e interfaz web (src/detector_ia/web)
app.py                     demo en Streamlit
tests/                     pruebas de la API y datos de juguete
imagenes/                  capturas de la interfaz
resultados/                CSV por método y protocolo, registro de validación y diario
video/                     detector de vídeo: fotogramas, evaluación en DeepAction y sonda de vídeo
```

## Limitaciones

- **Fotos reales degradadas.** Con la reducción y la recompresión típicas de la web, el 1,5 % de las fotos reales actuales de prueba y el 12,7 % de las del Met (fuente no vista) superan el umbral; con seguridad (por encima de la franja dudosa) se toma por IA el 0,3 % y el 4,0 %. Ilustraciones, capturas de pantalla con texto, fotos con HDR o filtros y retratos son los reales más difíciles. Con los modelos anteriores, reducir la imagen a la mitad bajaba la exactitud a 0,668; la tercera versión la deja en 0,946.
- **Otras compresiones.** La degradación web incluye WEBP, pero HEIC y AVIF solo se probaron con ejemplos sueltos: una foto real de ImageNet convertida a HEIC con la calidad por defecto de `pillow-heif` llegó a 0,72 con el modelo general. Una foto que ya nació en HEIC en un móvil no tiene esa doble compresión, pero no se ha medido.
- **Generadores que se le escapan.** En la prueba de 1.898 imágenes de 2025-2026 detecta el 77 % de la IA con el formato igualado; se le escapan sobre todo los paisajes fotorrealistas (52 %) y FLUX.2 klein (58 %). En OpenFake el F1 es 0,868 (0,843 en JPEG 90): reconoce como reales el 96,5 % de las de LAION y Pexels, pero solo detecta el 79,4 % de las falsas de 2024-2025. Las que más se le escapan son Qwen-Image (32 %), Seedream 4 (48 %), Flux 1.1 Pro (57 %) e Ideogram 3 (64 %).
- **Muchas dudosas con imágenes de la web.** Con la degradación web queda en la franja dudosa entre el 16 % y el 24 % de las pruebas anteriores, y entre un tercio y dos quintos de la prueba de 1.898; para esas el veredicto es poco fiable y conviene buscar otra pista.
- Tiny-GenImage tiene 2.500 imágenes por generador, mucho menos que GenImage completo.
- Las reales de entrenamiento son de ImageNet, Unsplash, COCO y Open Images. Móviles recientes con procesado agresivo y escaneos no se han medido aparte.
- Las falsas recientes son de benchmarks públicos: un generador nuevo o una imagen retocada después de generarla pueden comportarse peor que en la prueba.
- La primera evaluación en test de un criterio anterior de recompresión (calidad 70-98) reveló un fallo con los archivos originales. Ese fallo se vio primero en test, aunque luego se confirmó y corrigió solo con validación. Está documentado en el diario y sus resultados se guardan aparte en `resultados/intento_fr/`. Las cifras de arriba son de una única evaluación posterior.

## Referencias

- Zhu et al. *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image*. NeurIPS 2023.
- Ojha, Li y Lee. *Towards Universal Fake Image Detectors that Generalize Across Generative Models*. CVPR 2023 (sonda lineal sobre CLIP).
- Wang et al. *CNN-generated images are surprisingly easy to spot... for now*. CVPR 2020.
- Grommelt et al. *Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets*. 2024.
- Koutlis y Papadopoulos. *Leveraging Representations from Intermediate Encoder-blocks for Synthetic Image Detection*. ECCV 2024 (capas intermedias de CLIP).
