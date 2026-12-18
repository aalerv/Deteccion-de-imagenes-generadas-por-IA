# Prueba con generadores recientes (OpenFake)

El detector publicado (`modelos/detector.pt`, umbral 0,35) se entrenó con Tiny-GenImage: reales de ImageNet y siete generadores de 2021-2023. Esta carpeta lo mide, sin reentrenar nada, con 19 generadores más recientes, casi todos de 2024-2025.

## Datos

[OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) (Livernoche et al., 2025, [arXiv:2509.09495](https://arxiv.org/abs/2509.09495)), revisión `v2.0`, partición `core/validation`. Licencia **CC BY-NC 4.0**: uso no comercial citando el origen, la misma condición que ya impone Tiny-GenImage. Las imágenes no se suben al repositorio; `descargar.py` las vuelve a bajar y `indice.csv` guarda el identificador y el SHA-256 de cada una.

- **Falsas:** 100 por generador, 1.900 en total. DALL-E 3, Midjourney 6, Flux 1.1 Pro, Flux.1 dev, Flux.1 schnell, SDXL, SD 3.5, Imagen 3, Imagen 4, GPT Image 1, Ideogram 3, Grok 2 Image, Playground v2.5, Kolors, HiDream I1, Qwen-Image, Seedream 4 y Chroma. SD 1.5 se añade como referencia, porque es la familia que el modelo sí vio al entrenar.
- **Reales:** 1.900, las que trae la misma partición: 1.173 de LAION (fotos de la web, mediana 600 x 528 px) y 727 de Pexels (fotos de stock, mediana 4000 x 4176 px, hasta 65 MP).
- **1:1:** cada generador se mide con sus 100 falsas frente a 100 reales (la misma permutación fija para todos, como en `src/detector_ia/metricas.py`). La fila TODOS compara las 1.900 falsas con las 1.900 reales.
- Los archivos se guardan tal cual, sin recomprimir. Las reales son casi todas JPEG; las falsas mezclan PNG, JPEG y WEBP según el generador.

## Condiciones

- `original`: los archivos como vienen.
- `jpeg90`: todo recomprimido en JPEG 90, para que el formato no delate la clase.
- `max1mp`: toda imagen de más de 1,5 MP se reduce a 1 MP antes de detectar (diagnóstico; la regla depende solo del tamaño, no de la clase).

## Resultados

Exactitud, F1 (clase falsa positiva) y AUC con el umbral guardado en el modelo (0,35).

| Reales | Condición | Exactitud | F1 | AUC | Reales bien | Falsas bien |
|---|---|---:|---:|---:|---:|---:|
| LAION + Pexels | original | 0,776 | 0,810 | 0,896 | 0,598 | 0,953 |
| LAION + Pexels | JPEG 90 | 0,744 | 0,782 | 0,842 | 0,572 | 0,916 |
| LAION + Pexels | máx. 1 MP | 0,775 | 0,808 | 0,900 | 0,603 | 0,947 |
| Solo LAION | original | **0,922** | **0,925** | **0,977** | 0,879 | 0,964 |
| Solo LAION | JPEG 90 | 0,888 | 0,891 | 0,961 | 0,858 | 0,917 |
| Solo LAION | máx. 1 MP | 0,920 | 0,923 | 0,977 | 0,882 | 0,957 |

Por generador (originales, reales LAION + Pexels), el AUC va de 0,99 (SD 1.5, SDXL, Kolors) a 0,82 (DALL-E 3, Midjourney 6) y 0,71 (Grok 2). La tabla completa, con las dos mezclas de reales y las tres condiciones, está en [`resultados.csv`](resultados.csv), y la probabilidad de cada imagen en [`probabilidades.csv`](probabilidades.csv).

## Qué dice

1. **Las falsas recientes se detectan bien.** El 95 % de las 1.900 se marca como IA, aunque el modelo no ha visto ninguno de estos generadores. Los más difíciles son Grok 2 (72 % detectadas), DALL-E 3 (85 %), GPT Image 1 (88 %) y Midjourney 6 (90 %).
2. **El fallo está en las reales de Pexels.** Solo el 15 % se reconoce como real. Con las reales de LAION el detector llega a 0,922 de exactitud y 0,977 de AUC, cerca del 0,970 que da en GenImage.
3. **No es la resolución.** Reducir las fotos de Pexels a 1 MP apenas cambia nada (del 14,6 % al 15,1 % bien). El problema parece el estilo: fotografía de stock limpia, iluminada y con fondo desenfocado, que se parece más a una imagen generada que a las fotos de ImageNet con las que se entrenó.
4. **El JPEG 90 cuesta unos 3 puntos**, sobre todo en Imagen 3 e Ideogram 3 (que vienen en PNG), pero no hay atajo de formato: la caída es pequeña y el AUC global sigue en 0,96 con reales de LAION.

En resumen, el detector generaliza a los generadores de 2024-2025, pero confunde la fotografía profesional con IA. Para corregirlo haría falta añadir reales de ese tipo (Pexels u otra fuente de stock) al entrenamiento, no más falsas.

## Reproducir

```powershell
python eval_modernos/descargar.py --por-generador 100
```

```powershell
python eval_modernos/evaluar.py
```

La descarga lee solo los grupos de filas de parquet necesarios (unos 15 GB de tráfico, 4,4 GB en disco) y tarda unos 8 minutos. La evaluación son unos 5 minutos por condición en GPU o 12 en CPU; las probabilidades ya calculadas se reutilizan.
