# Detección de vídeos generados por IA

Extensión del detector de imágenes a vídeo. Cada vídeo se reduce a 8 fotogramas repartidos uniformemente (ffmpeg, en PNG sin pérdidas), cada fotograma se puntúa y las puntuaciones se agregan por vídeo. El detector de imágenes (`modelos/detector.pt`) no se modifica.

**Resultado principal:** el detector de imágenes tal cual **no sirve para vídeo**: marca como IA el 99 % de los vídeos reales y su exactitud es 0,505. Sin embargo, sus rasgos sí separan bien las dos clases (AUC 0,86-0,89). Con una sonda lineal nueva entrenada con vídeos, sobre esas mismas capas congeladas de CLIP, la exactitud sube a **0,951** en el conjunto y a **0,920 de media con un generador no visto**, siempre en acciones que no se usaron para entrenar.

## Datos

[DeepAction v1](https://huggingface.co/datasets/faridlab/deepaction_v1) (Bohacek y Farid, 2024): personas haciendo 100 acciones cotidianas.

- Falsos: seis generadores de texto a vídeo (AnimateDiff Lightning, CogVideoX-5B, Runway, Stable Diffusion, Veo y VideoPoet), con licencia CC BY 4.0.
- Reales: 100 vídeos de Pexels, uno por acción, con la licencia de Pexels.
- Los vídeos no se incluyen en el repositorio. Se descargan a `data/video/deepaction` (unos 6 GB).

Muestra fija (semilla 0): los 100 reales y 100 vídeos al azar de cada generador, 700 en total (`resultados/muestra.csv`). Toda prueba es 1:1.

## Dos condiciones

Los formatos delatan la clase. Los reales son 4K a 25 fps y 36 s, y los falsos van de 512 px a 2048 px, con 7 a 30 fps. Por eso cada medida se repite en dos condiciones:

- **original**: los fotogramas tal como vienen.
- **igualado**: todo vídeo pasa a un recorte cuadrado central de 512 × 512, recodificado en H.264 con CRF 23. Reales y falsos quedan con la misma resolución, el mismo códec y la misma compresión. Es la condición de referencia.

## Resultados

### 1. Detector de imágenes tal cual

Agregación fijada de antemano: media de las probabilidades de los fotogramas, con el umbral del detector (0,35).

| Generador | Exactitud (original) | AUC (original) | Exactitud (igualado) | AUC (igualado) |
|---|---:|---:|---:|---:|
| AnimateDiff Lightning | 0,505 | 0,888 | 0,505 | 0,905 |
| CogVideoX-5B | 0,505 | 0,589 | 0,505 | 0,869 |
| Runway | 0,505 | 0,885 | 0,505 | 0,830 |
| Stable Diffusion | 0,505 | 0,911 | 0,505 | 0,973 |
| Veo | 0,505 | 0,956 | 0,505 | 0,845 |
| VideoPoet | 0,505 | 0,843 | 0,505 | 0,916 |
| **Conjunto** | **0,505** | **0,819** | **0,505** | **0,860** |

Todos los falsos se detectan, pero solo 1 de cada 100 reales se reconoce como real, y el F1 es 0,669. La probabilidad media de un vídeo real es 0,79 en la condición original y 0,74 en la igualada. El detector se entrenó con fotos JPEG de ImageNet, y un fotograma de vídeo comprimido con H.264 le resulta tan extraño como una imagen generada. Cambiar la agregación (mediana, media de logits, máximo, voto) no lo arregla (`resultados/metricas_*.csv`).

### 2. Adaptado a vídeo, sin fugas (condición igualada)

Las 100 acciones se reparten al azar en dos mitades. Se calibra o se entrena con una mitad y se evalúa con la otra, en los dos sentidos, con 10 repartos distintos (20 evaluaciones promediadas). En cada fila de generador, ese generador no se usa nunca para calibrar ni para entrenar.

- **Umbral recalibrado:** la misma probabilidad del detector de imágenes, con el umbral que maximiza la exactitud en la mitad de calibración.
- **Sonda de vídeo:** las mismas capas de CLIP que el detector (`clip_L14:c13` y `clip_L14_recorte:cp13-23m`), promediadas sobre los fotogramas. Encima va una regresión logística nueva por vista, con C elegido por validación cruzada agrupada por acción dentro de la mitad de entrenamiento. Las dos probabilidades se promedian y el umbral es 0,5.

| Generador no visto | Detector de imágenes (0,35) | Umbral recalibrado | **Sonda de vídeo** | F1 sonda | AUC sonda |
|---|---:|---:|---:|---:|---:|
| AnimateDiff Lightning | 0,505 | 0,825 | **0,864** | 0,845 | 0,976 |
| CogVideoX-5B | 0,505 | 0,798 | **0,932** | 0,929 | 0,985 |
| Runway | 0,505 | 0,754 | **0,794** | 0,739 | 0,962 |
| Stable Diffusion | 0,505 | 0,880 | **0,982** | 0,982 | 0,998 |
| Veo | 0,505 | 0,775 | **0,966** | 0,966 | 0,996 |
| VideoPoet | 0,505 | 0,859 | **0,979** | 0,979 | 0,998 |
| **Media** | 0,505 | 0,815 | **0,920** | 0,907 | 0,986 |
| Conjunto (todos los generadores vistos) | 0,505 | 0,824 | **0,951** | 0,950 | 0,992 |

Runway y AnimateDiff son los más difíciles de detectar sin haberlos visto: la sonda acierta el 97-99 % de los reales, pero solo el 60 % y el 76 % de esos falsos. Su AUC (0,96-0,98) indica que el problema es sobre todo del umbral. Detalle por reparto: `resultados/adaptacion_detalle.csv`.

## Limitaciones

- **Los reales vienen de una sola fuente.** Son 100 vídeos de stock de Pexels, rodados con cámaras buenas, y la sonda podría aprender "estilo Pexels" además de "real". Hacen falta reales de otras fuentes (móvil, webcam, televisión) para saber cuánto generaliza.
- **Todavía quedan diferencias de escala.** Igualar a 512 px reduce los reales 4K y amplía algunos falsos (CogVideoX tiene 480 px de lado corto). La nitidez puede seguir delatando la clase. La AUC del detector de imágenes, que no se entrenó con estos vídeos, ya es 0,86, lo que sugiere que la señal no es solo eso.
- **La muestra es pequeña.** Cada prueba tiene unos 50 reales y 50 falsos, y la desviación típica de la exactitud entre evaluaciones va de 1,4 a 5,4 puntos según el generador.
- **Sin audio ni movimiento.** Solo se miran fotogramas sueltos, no la coherencia temporal.

## Uso

Necesita `ffmpeg` y `ffprobe` en el PATH, o la variable `FFMPEG_DIR` con su carpeta `bin`.

```powershell
python video/evaluar.py --condicion original
python video/evaluar.py --condicion igualado
python video/adaptar.py
python video/adaptar.py --guardar
python video/detectar_video.py mi_video.mp4
```

- `evaluar.py` puntúa la muestra y guarda en caché las probabilidades por fotograma (unos 30 minutos por condición en una RTX 4060, sobre todo por decodificar el 4K).
- `adaptar.py` ejecuta los dos métodos de adaptación, con la partición por acción y el generador no visto.
- `adaptar.py --guardar` entrena la sonda final con los 700 vídeos y la guarda en `modelos/sonda_video.joblib`.
- `detectar_video.py` usa esa sonda si existe. Con `--modo imagen` usa el detector de imágenes tal cual.

La sonda guardada se entrenó con todos los vídeos de la muestra, así que probarla con esos mismos vídeos no mide nada. Las cifras válidas son las de la tabla 2.
