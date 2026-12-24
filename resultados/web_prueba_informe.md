# Prueba con imágenes de la web (24 de diciembre)

Prueba del modelo de la app (quinta versión, `modelos/detector.pt`) con 200 imágenes nuevas: 100 reales y 100 generadas por IA. No se entrenó ni se ajustó nada: umbral 0,58 y franja dudosa [0,19, 0,84) de la validación. Las imágenes pasaron por la API real una sola vez.

**No es una muestra de lo que sale en Google.** Wikimedia Commons, la fuente prevista, empezó a rechazar las descargas por límite de ritmo y Openverse agotó su cuota diaria. Las imágenes salen de conjuntos públicos que guardan los archivos tal como se publicaron. Las reales son fotos de la web anteriores a 2021 y algunos archivos de organismos públicos. Las de IA vienen de galerías con el generador indicado. Ninguna fuente aporta más de un tercio de su clase.

## Cómo se eligieron

- **Lista cerrada antes de ver ninguna predicción.** Orden aleatorio fijo (semilla 0) dentro de cada fuente, con una cuota por fuente. Lo hace `scripts/web_fuentes.py` (descarga) y `scripts/web_prueba.py elegir2` (elección).
- **Duplicados fuera.** Se quitaron 31 imágenes que se parecen (dHash, distancia de 6 o menos) a alguna de las 133.525 ya usadas en entrenamiento, validación, pruebas u OpenFake. 22 de ellas eran de Nano Banana (bitmind), que coinciden con imágenes del entrenamiento. También se quitaron las repetidas dentro de la muestra.
- **Primer intento corregido antes de predecir.** En las páginas de Rapidata cada imagen aparece en varias comparaciones, y Food-101, mascotas y coches vienen ordenados por clase. El primer intento salía con imágenes repetidas y de una sola clase, así que esas cuatro fuentes se volvieron a bajar.
- **Contenido revisado.** Todas se revisaron a mano antes de predecir; no hubo que quitar ninguna por contenido.

| Clase | Fuente | Imágenes | Formato | Fecha | Notas |
|---|---|---:|---|---|---|
| IA | Rapidata (Imagen 4, Seedream 3, Flux 2 Pro, HiDream I1, Recraft v3) | 25 | JPEG, WEBP, PNG | 2025 | CDLA-Permissive-2.0 |
| IA | bitmind/nano-banana | 25 | PNG | 2025 | MIT |
| IA | winrisef/gpt-generated-image-collection (GPT Image) | 25 | JPEG | 2025-2026 | copias JPEG del autor: ya procesadas |
| IA | ash12321/seedream-4.5-generated-2k | 25 | PNG 2048 px | 2025 | sin licencia declarada |
| Real | Food-101 (foodspotting.com) | 17 | JPEG | 2014 | reducidas a 512 px por el conjunto |
| Real | Oxford-IIIT Pet | 17 | JPEG | 2012 | |
| Real | Stanford Cars | 16 | JPEG | 2013 | |
| Real | WIDER FACE (personas, prensa y web) | 17 | JPEG | 2015 | |
| Real | NASA Image Library (tamaño de su web) | 11 | JPEG | hasta 2020 | dominio público |
| Real | Library of Congress | 11 | JPEG | archivo | |
| Real | Art Institute of Chicago (843 px) | 11 | JPEG | dominio público | |

Las reales son todas JPEG y las de IA son en su mayoría PNG o WEBP. El modelo se entrenó para no fiarse del formato, pero en esta muestra el formato no está igualado.

## Resultados

| | Valor | IC 95 % (bootstrap) |
|---|---:|---|
| F1 (IA = positiva) | **0,832** | 0,764-0,889 |
| Exactitud (1:1) | 0,855 | 0,805-0,900 |
| Reales bien | 99 % | 97-100 % |
| IA bien | 72 % | 63-80 % |
| Dudosas | reales 9 %, IA 49 % | |
| Errores con seguridad | 1 real tomada por IA (1 %), 3 IA tomadas por reales (3 %) | |

**Por fuente.**
- **Reales:** acierta todas salvo una pintura del Art Institute (un autorretrato de Van Gogh, con puntuación 0,87).
- **IA, porcentaje detectado:** Rapidata 92 %, Nano Banana 76 %, GPT Image 68 % y Seedream 4.5 52 %.
- **Veredictos de la API:** de las 100 de IA, 48 salen como IA, 49 como dudosas y 3 como reales.

**Generador visto o no visto.** Todas las familias de estos generadores ya estaban en el entrenamiento.
- Versiones que no había visto (Seedream 3, HiDream I1, Recraft v3): 93 % detectadas (n = 14).
- Versiones vistas: 69 % (n = 86).
- La diferencia se debe a la fuente, no a la versión: las no vistas son todas de Rapidata, la fuente más fácil.

## Patrones de los fallos

28 imágenes de IA quedan por debajo del umbral. Casi todas caen en la franja dudosa (puntuación entre 0,2 y 0,57), no en "real con seguridad".

1. **Paisajes fotorrealistas.** Los 6 fallos de Nano Banana son paisajes de montaña y lago, y entre los fallos de Seedream 4.5 hay amaneceres, bosques con niebla y vistas aéreas. El modelo los ve como fotos de naturaleza.
2. **Ilustraciones y anime de IA.** Los 8 fallos de GPT Image son ilustraciones, anime y fantasía. Desde la cuarta versión el modelo se entrenó para aceptar ilustraciones humanas como reales, y estas quedan en la franja dudosa.
3. **Fotos de producto y de estudio de Seedream 4.5.** Un retrato de médico, un anillo, engranajes, una modelo con ropa deportiva y una flor con gotas.
4. **Pintura al óleo real.** El autorretrato de Van Gogh sale como IA, probablemente por la textura de las pinceladas.

**El tamaño no explica los fallos.** Las imágenes de más de 1300 px fallan más (60 % frente a 84 %), pero son justo las de Seedream 4.5 y GPT. Reducidas a 1024 px como diagnóstico, la detección casi no cambia: Seedream 4.5 pasa del 52 % al 48 % y GPT del 68 % al 72 % (`web_prueba_diag_1024.csv`).

## Qué mejoraría

- **Más ejemplos difíciles en el entrenamiento** de los generadores de 2025-2026: paisajes y naturaleza fotorrealistas, fotos de producto y de estudio, e ilustraciones y anime de IA. Así podría aprender a separarlas de las ilustraciones humanas que ya acepta como reales.
- **Revisar el umbral y la franja dudosa en validación** con esos tipos de imagen. Muchas falsas quedan entre 0,2 y 0,58 mientras que las reales están casi todas por debajo de 0,11, así que hay margen. Hay que elegirlo en validación, no en esta prueba.
- **Repetir esta prueba con Wikimedia Commons** cuando permita descargar. La lista de candidatas ya está hecha (`scripts/web_candidatos.py`).

Archivos: `resultados/web_prueba.csv` (una fila por imagen) y `resultados/web_prueba_informe.txt` (desgloses). Las imágenes están en `pruebas_web/`, fuera de git.
