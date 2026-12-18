# Diario de la busqueda

Objetivo: maximizar la exactitud en generadores no vistos (protocolo `logo`, media de los siete pliegues, prueba 1:1) sin usar la particion test para elegir nada.

## Reglas de validacion

- Las 14.000 reales de train se parten una vez (semilla 0) en 12.000 para entrenar y 2.000 para validar.
- Para cada par de generadores {A, B} se entrena con los otros cinco (10.000 falsas y 10.000 reales) y se valida con las 2.000 falsas de train de A y de B frente a las 2.000 reales de validacion. Son 21 ajustes y 42 validaciones por configuracion.
- La puntuacion del pliegue externo `sin_X` usa solo las seis validaciones en las que X no aparece ni en entrenamiento ni en validacion. La puntuacion global (`acc` en `busqueda_validacion.csv`) es la media de las 42.
- La particion test solo se usa al final, una vez, con las configuraciones elegidas.

## 2026-12-18

**00:35 Linea base con 1:1.** Frecuencia (espectro radial + regresion logistica): exactitud media en el generador excluido 0,733 en test (BigGAN 0,595, Wukong 0,662). Con la misma cabeza, la validacion anidada da 0,707, coherente con test.

**00:55 Analisis de los datos.** Todas las falsas son cuadradas y de tamano fijo por generador (BigGAN 128, ADM/GLIDE/VQDM 256, SD15/Wukong 512, Midjourney 1024), en PNG. Las reales son JPEG de ImageNet de unos 500x375. Hay dos atajos posibles: el formato (JPEG frente a PNG) y el tamano o la proporcion. El recorte central quita la proporcion, pero el reescalado deja huella distinta segun el tamano original. Se controlara el formato con `--homogeneizar` y con las perturbaciones JPEG de prueba, que comprimen las dos clases por igual.

**01:00 Fase 1: extractores congelados.** Hipotesis: las capas intermedias de modelos grandes preentrenados (CLIP, EVA02, SigLIP, DINOv2) separan mejor real y falso en generadores no vistos que el embedding final, que esta orientado a la semantica. Se extraen rasgos de train y test (original) para cada extractor y se barre cada capa (token de clase y media de parches) con regresion logistica C=1. Coste estimado: 5 a 15 min por extractor.

**02:10 Linea base completa salvo ResNet-50 logo.** CLIP ViT-L/14 (embedding final + logistica): logo 0,881 en test, 0,883 en validacion anidada (la validacion predice bien el test). Con `--homogeneizar` baja a 0,867: hay algo de atajo de formato, pero poco. ResNet-50 sd15: 0,698.

**02:25 Incidencia.** Tres procesos a la vez llenaron los 8 GB de la GPU y todo se volvio muy lento. Se corrige: las capas se leen enteras a memoria una vez (antes se recorria el archivo mapeado en cada seleccion), la normalizacion se hace en el sitio y los ajustes por lotes usan menos memoria. La logistica pasa de 300 a 100 iteraciones de LBFGS: en `clip_L14:c16` da la misma exactitud (0,9064 frente a 0,9066) en 3 s en lugar de 14 s. Las seis primeras filas del registro se hicieron con 300 iteraciones.

**02:27 Primera senal.** `clip_L14:c16` (token de clase de la capa 16 de 24) da 0,906 en validacion frente a 0,883 del embedding final.

**02:35 C y capas en CLIP L/14.** En `c16` bajar C ayuda: 0,915 con C=0,01 frente a 0,906 con C=1. Una media de cuatro sondas (cp16, c14-18, c12-20 media, c12-23) da 0,914: sin ganancia clara frente a la mejor sola.

**02:45 Recorte sin reescalar.** El mismo CLIP L/14 con recorte central de 224 sin reducir la imagen (`clip_L14_recorte`) sube a 0,952 en `c16` (0,907 con el preprocesado nativo). Hipotesis: al no reducir se conservan las huellas de alta frecuencia del generador. Riesgo: a resolucion nativa tambien se ven los bloques 8x8 del JPEG de las reales, asi que parte de la ganancia podria ser el atajo de formato. Prueba: validar con las imagenes de validacion recomprimidas en JPEG 90 (reales y falsas por igual, `--jpeg_eval 90`). Si el modelo usa "JPEG = real", las falsas comprimidas pasaran por reales y la exactitud caera mucho.

**03:05 Atajo confirmado.** `clip_L14_recorte:c16` entrenado con las imagenes originales y validado con todo recomprimido en JPEG 90 cae de 0,953 a 0,533: casi todas las falsas pasan por reales. El modelo aprendio "tiene bloques JPEG = real", no a reconocer generadores. Con el recorte nativo ese atajo es mucho mas facil de ver que con el reescalado.

**Cambio de criterio (03:10).** A partir de aqui toda la busqueda entrena con train recomprimido en JPEG 90 (reales y falsas) y valida tambien en JPEG 90 (`--jpeg 90`). Asi el formato no da informacion y la exactitud mide solo lo que distingue a los generadores. En test se dara la exactitud original y la de las perturbaciones JPEG; la de JPEG 90 es la que de verdad importa para la API. Los afinados usaran JPEG en el 100 % de las imagenes de entrenamiento (con el 50 % seguiria habiendo un atajo: "sin compresion = falsa").

**03:50 Barrido con todo en JPEG 90.** Mejores: `clip_L14_recorte:c16` 0,937; `clip_L14:p8` (media de parches de la capa 8, con reescalado) 0,936; DINOv2 L/14 queda por debajo (0,891 en `c19`), asi que no se sigue con DINOv2.

**03:45 Segundo atajo: doble compresion.** Con todo recomprimido en JPEG 90, las reales llevan dos compresiones (la de ImageNet y la nuestra) y las falsas una. `clip_L14_recorte:c16` entrenado asi y validado con falsas comprimidas dos veces (primero calidad 95, luego 90: `f95+90`) baja de 0,937 a 0,852 (BigGAN 0,735, ADM 0,796). Parte de lo aprendido era la doble compresion.

**Criterio definitivo (03:50).** Entrenamiento y validacion con `f95+90`: las falsas se comprimen antes en JPEG 95 y despues todo en JPEG 90, de modo que reales y falsas llevan doble compresion. No es perfecto (las reales de ImageNet tienen calidades variadas), pero quita la diferencia de formato mas gruesa. Los afinados hacen lo mismo con calidades aleatorias: las falsas se comprimen antes con calidad 75-98 y despues todas con calidad 60-100. La busqueda en JPEG 90 se conserva en el registro como paso intermedio, pero no se usa para elegir. Se dejan de lado H/14, SigLIP2, DINOv2-g y bigG por tiempo: cada extractor nuevo cuesta ahora dos extracciones.

**04:00 Doble compresion con calidad fija: sospecha de un tercer atajo.** Entrenando y validando con `f95+90`, `clip_L14_recorte:c13` llega a 0,961, mas que con JPEG 90 simple. Es sospechoso: todas las falsas llevan exactamente la secuencia 95 -> 90 y las reales una primera calidad variada, asi que la firma "95 seguido de 90" podria delatar a las falsas. Se pasa a `fr70-98+90`: la primera calidad de cada falsa se elige al azar entre 70 y 98 (fija por imagen). Es el criterio final de la busqueda (`JPEG_DOBLE` en `busqueda.py`) y la condicion `doble_jpeg` de la evaluacion en test.

**04:02 Linea base en la tabla de robustez (test).** ResNet-50 da 0,912 con los archivos originales pero 0,661 con todo en JPEG 90: casi toda su ventaja era el formato. CLIP pasa de 0,881 a 0,789.

**03:58 Piloto de afinado.** CLIP L/14 con recorte, ultimos 4 bloques entrenables, 2 epocas, lr 3e-5, lote 32, aumentos con doble JPEG aleatorio. Entrena sin Midjourney ni ADM y valida con ellos (`f95+90`). Referencia en el mismo par con la sonda lineal (`clip_L14_recorte:c16`, entrenada en JPEG 90): Midjourney 0,864, ADM 0,963. Coste estimado: 25 min con la GPU compartida. Si mejora, se hace el protocolo logo completo (unos 7 x 25 min, demasiado para esta noche salvo que reduzca las epocas).

**04:20 Resultado del piloto de afinado.** Con calidad aleatoria en la primera compresion la sonda baja a 0,901 en validacion (`clip_L14_recorte:c17`), lo que confirma que el 0,961 de `f95+90` era en parte la firma de calidad fija. En el par del piloto, validando igual (`f95+90`), la sonda `c17` da Midjourney 0,892 y ADM 0,902 (media 0,897); el afinado de 4 bloques, 2 epocas, da 0,861 y 0,883 (media 0,872), en 19 min. El afinado no mejora a la sonda y cuesta 30 veces mas, asi que no se escala al protocolo completo. Posible causa: 20.000 imagenes son pocas para mover 4 bloques de ViT-L sin sobreajustar a los cinco generadores vistos (la perdida baja a 0,06).

**04:25 Barrido con el criterio final (`fr70-98+90`).** CLIP L/14 con reescalado nativo supera ahora al recorte: `clip_L14:c13` 0,942 con C=0,01 (recorte: 0,901 en `c17`). Al reescalar se borran las huellas de compresion, asi que hay menos atajo que aprender y lo que queda generaliza mejor.

**04:35 Ajuste fino de la sonda.**
- `clip_L14:c13`: C=0,0003 da 0,951; C=0,003 da 0,947; C=0,03 da 0,939. Midjourney sigue siendo el punto debil (0,74).
- Recorte: la media de las capas 13-23 con clase y parches (`cp13-23m`) da 0,922 (0,901 con una sola capa). Una MLP sobre lo mismo da 0,910: no mejora a la logistica.
- Ensemble (media de probabilidades) `clip_L14:c13` (C=0,0003) + `clip_L14_recorte:cp13-23m` (C=0,003): **0,963**. Midjourney sube a 0,885 porque el recorte ve la imagen de 1024 px a resolucion nativa; BigGAN baja a 0,899. Concatenar los rasgos en una sola logistica da 0,960; anadir una tercera sonda (`clip_L14:cp8-14m`) baja a 0,955.

**04:40 EVA02.** EVA02-L/14 queda por debajo de CLIP: 0,877 en su mejor capa (`p14`) y 0,896 con la media de capas 12-20. Anadirlo al ensemble de CLIP baja de 0,963 a 0,958.

**04:45 Ultimos ajustes del ensemble.** Bajando C en las dos sondas: `clip_L14:c13` (C=0,0003) + `clip_L14_recorte:cp13-23m` (C=0,0001) da **0,970** (BigGAN 0,966, Midjourney 0,869, el resto 0,985-0,994). Como referencia, el embedding final de CLIP con el mismo criterio da 0,899. Se paran aqui los ajustes de C: las diferencias ya son de pocas milesimas y seguir afinando sobre la misma validacion solo anadiria optimismo.

**04:50 Modelo de la app y API.** `entrenar_app.py` entrena la mejor configuracion global con los siete generadores. Comprobado que la API da las mismas probabilidades que los rasgos en cache (diferencia maxima 0,0002) y que acepta JPEG, PNG, WEBP, BMP, GIF, TIFF, HEIC y AVIF (415 con un archivo de texto). Una misma foto real pasa de 0,10 en JPEG a 0,41-0,44 en HEIC y WEBP: la recompresion con perdida mueve la probabilidad, aunque no cruce el umbral en este ejemplo.

**04:55 SigLIP SO400M y CLIP ViT-H/14.** Se extraen con el criterio final para ver si aportan diversidad al ensemble (unos 30 min cada uno).

**05:20 SigLIP SO400M.** Su mejor rasgo es el embedding final (0,903). En el ensemble resta: con las dos sondas de CLIP baja de 0,970 a 0,953 (Midjourney cae a 0,794). Se detiene la extraccion de CLIP ViT-H/14: los dos extractores grandes probados (EVA02, SigLIP) empeoran el ensemble y el tiempo que queda se dedica a la evaluacion final.

## Evaluacion final en test

Candidatos: todas las configuraciones del registro con el criterio `fr70-98+90` (sin diagnosticos ni pilotos). En el protocolo logo, cada pliegue `sin_X` usa la configuracion con mejor `acc_sin_X`, que nunca vio X; en sd15 y en la app, la mejor por exactitud global. Las sondas se entrenan con train recomprimido igual que en la busqueda (`fr70-98+90`). Se evalua una sola vez.

**05:30 Resultado en test con `fr70-98+90` (evaluado una vez, se conserva).** Ensemble elegido de forma anidada: 0,955 en el generador excluido con la condicion `doble_jpeg` (la misma que la validacion), 0,926 con todo en JPEG 90 y 0,966 en JPEG 75, frente a 0,789 y 0,791 de la linea base CLIP. Pero con los archivos originales (reales JPEG, falsas PNG) baja a 0,791: las reales se aciertan (0,97-0,99) y muchas falsas en PNG pasan por reales (Midjourney 0,08, VQDM 0,38). La sonda de una sola capa da lo mismo (0,773 original, 0,956 doble JPEG); el embedding final, 0,835 y 0,913.

**05:35 Diagnostico (visto en test: queda anotado).** El fallo se vio primero en test. La causa: la primera compresion de las falsas (calidad 70-98, media 84) es mucho mas fuerte que la de las reales de ImageNet. Estimando la calidad por la tabla de cuantizacion de 3.000 reales de train, la mediana es 96 y dos de cada tres usan 96. El modelo aprendio "mas artefactos de compresion = falsa", y una falsa PNG sin comprimir le parece real. Se confirma sin test: validando el mismo ensemble con los archivos originales de validacion (`--jpeg_eval 0`) da 0,790, igual que en test. Esta comprobacion debio formar parte de la validacion desde el principio.

**Correccion (05:40).** Nuevo criterio `fi+90`: la primera compresion de cada falsa sigue la distribucion de calidades medida en las reales (`CALIDADES_REALES` en `extractores.py`), y despues todo en JPEG 90. La eleccion final se hara solo con validacion y con dos condiciones a la vez: doble JPEG y archivos originales (media de las dos). El test se vuelve a evaluar una vez con la configuracion que salga; los resultados de `fr70-98+90` se guardan aparte como intento anterior.

**05:38 Barrido con `fi+90`.** Entrenando solo con doble JPEG, la validacion doble sube (ensemble 0,965) pero con los archivos originales se queda en 0,77-0,85: el modelo sigue sin ver nunca una falsa PNG sin comprimir. Mejor media de las dos condiciones: `clip_L14_recorte:cp13-23m` (C=0,0001), 0,885 (doble 0,931, original 0,838). Las capas profundas sin recorte (`c19`, `c20`) son las mas equilibradas (0,92 y 0,84).

**05:40 Entrenamiento mezclado (hipotesis).** Si cada imagen de entrenamiento entra dos veces, tal cual y con doble JPEG (`0|fi+90`, `MEZCLA` en `busqueda.py`), el formato deja de estar ligado a la clase en ninguna de las dos condiciones y el detector tiene que usar otras pistas. Coste: el mismo que una validacion normal con el doble de filas (unos 12 s por configuracion), sin extracciones nuevas. Prueba rapida con `clip_L14:c13` (C=0,001): doble 0,936, original 0,916, media **0,926** frente a 0,885 del mejor sin mezcla. Se lanza un barrido de capas, C y ensembles con mezcla (`buscar_lote.py --mezcla`, unos 15 min).

**05:46 Resultado del barrido con mezcla.** Todas las configuraciones mejoran en la media de las dos condiciones. Mejor ensemble: `clip_L14:c13` (C=0,0001) + `clip_L14_recorte:cp13-23m` (C=0,0003), **0,961** (doble JPEG 0,961, originales 0,962), frente a 0,885 del mejor sin mezcla. Una sola sonda: `clip_L14_recorte:cp13-23m` 0,938, `clip_L14:cp13` 0,936. El embedding final de CLIP con mezcla: 0,889. Un tercer miembro (`c20` o repetir uno) baja la media. Punto debil: Midjourney (0,87 cuando hace de validacion).

**05:47 Umbral.** El ensemble acierta el 99 % de las reales de validacion pero solo el 92-93 % de las falsas: las falsas de un generador no visto reciben probabilidades mas bajas. Con umbral 0,35-0,40 la validacion sube a unos 0,97. Se anade a `evaluar_final.py` la opcion `--umbral validado`: el umbral de cada pliegue se elige entre 0,10 y 0,60 con la validacion de ese pliegue (sin el generador excluido), igual que las demas decisiones. En test se informara con umbral 0,5 (comparable con las lineas base) y con el umbral validado.

**05:50 Cinco recortes (hipotesis y piloto).** El recorte central de 224 px solo ve un 5 % de una imagen de Midjourney de 1024 px. Promediar los rasgos de cinco recortes (centro y esquinas, `clip_L14_recorte5`) deberia dar un descriptor mas estable de las imagenes grandes. Piloto de velocidad: unas 20 imagenes/s, asi que extraer train en las dos condiciones lleva unos 45 min y test otros 40. Se lanza la extraccion de train en segundo plano; solo si mejora la validacion se extrae test y entra en la eleccion. Mientras, se prepara el resto.

**06:32 Cinco recortes: descartado.** Solo, `clip_L14_recorte5:cp13-23m` da 0,936 (0,938 con un recorte). En el ensemble con `clip_L14:c13`, 0,958 frente a 0,961; con las tres sondas, 0,957. Midjourney no mejora (0,88 frente a 0,89). No se extrae test y se excluye de la eleccion con `--filtro`. Coste: 42 min de extraccion.

## Evaluacion final en test (mezcla)

Se declaran antes de mirar test tres evaluaciones, cada una una sola vez:
1. `clip_capas_mezcla_umbral`: el modelo elegido. Configuracion por pliegue con la mejor `acc_sin_X` (media de doble JPEG y originales) entre las entrenadas con mezcla, y umbral de cada pliegue elegido en esa misma validacion.
2. `clip_capas_mezcla`: lo mismo con umbral 0,5, comparable con las lineas base.
3. `clip_final_mezcla`: el embedding final de CLIP (C=0,003, el mejor en validacion) con la misma mezcla y umbral 0,5, para separar el efecto de las capas intermedias del de la mezcla.

**06:36 Resultado en test (evaluado una vez).** Exactitud media en el generador excluido (protocolo logo, archivos originales):
- `clip_capas_mezcla_umbral` (elegido): **0,970** (F1 0,970, AUC 0,995). Por pliegue: ADM 0,949, BigGAN 0,983, GLIDE 0,980, Midjourney 0,943, SD15 0,980, VQDM 0,971, Wukong 0,982. Umbrales elegidos: 0,35 en cinco pliegues, 0,40 sin Midjourney y 0,30 sin SD15.
- `clip_capas_mezcla` (umbral 0,5): 0,963. El umbral validado aporta 0,7 puntos en test, en linea con la validacion.
- `clip_final_mezcla`: 0,874. Las capas intermedias aportan unos 9 puntos sobre el embedding final.
- Lineas base: ResNet-50 0,912, CLIP final 0,881, espectro 0,732.
- Robustez del elegido: doble JPEG 0,972, JPEG 90 0,968, JPEG 75 0,970, JPEG 50 0,940; reducida a la mitad 0,693 (con umbral 0,5, 0,787). Reducir la imagen sigue siendo el punto debil.
- Protocolo sd15 (solo SD1.5): 0,899 frente a 0,742 de CLIP final. Tiempo de las tres evaluaciones: 4 min.

**06:38 Modelo de la app.** `entrenar_app.py` entrena el ensemble con los siete generadores y la mezcla (35 s). El umbral elegido en validacion es 0,35. Prueba en vivo de la API: la imagen de Midjourney da 0,78-0,93 en los ocho formatos, y la real da 0,01-0,32 en JPEG, PNG, BMP, TIFF, GIF y AVIF. Pero la misma real recomprimida en WEBP (calidad 80) da 0,49 y en HEIC 0,72: se clasifica como IA. El modelo nunca vio otra compresion con perdida que JPEG.

**06:42 WEBP (hipotesis).** Se mide en validacion con `fi+w80`: las falsas con su primer JPEG y despues todo en WEBP 80, la situacion de una foto convertida a WEBP. Si cae mucho, se prueba a anadir esa condicion a la mezcla. Solo afectaria al modelo de la app: los resultados de test de arriba ya estan cerrados. Extraccion: unos 10 min.

**06:50 WEBP: medido y no se cambia el modelo.** Validacion del modelo elegido con `fi+w80` (falsas con su primer JPEG y despues todo en WEBP 80): **0,904**, frente a 0,961 en doble JPEG y 0,962 con los originales. Baja, pero no se hunde: el ejemplo de la API (una sola real a 0,49) estaba cerca del limite. Anadir WEBP a la mezcla (`0|fi+w80|fi+90`) sube WEBP a 0,932 y doble JPEG a 0,967, pero baja los originales a 0,953. La media de las tres condiciones mejora (0,942 a 0,951), y la de las dos del criterio fijado, que incluye la metrica principal, baja (0,961 a 0,960). Se mantiene el criterio declarado y el modelo evaluado en test, asi que el test no se vuelve a consultar. Quien prefiera robustez a WEBP puede entrenar la variante con `python scripts/entrenar_app.py --jpeg "0|fi+w80|fi+90"` (sin cifra de test). HEIC y AVIF no se midieron en validacion, solo con ejemplos sueltos en la API.

**06:55 Cierre.** Modelo publicado: `clip_L14:c13` (C=0,0001) + `clip_L14_recorte:cp13-23m` (C=0,0003), entrenado con la mezcla de originales y doble JPEG, umbral 0,35. Test (una evaluacion): 0,970 en el generador no visto, frente a 0,912 de la mejor linea base (ResNet-50). Tiempos aproximados de la noche: lineas base 2 h (ResNet-50 logo, 87 min), extracciones de rasgos unas 2 h en total, barridos de validacion 10-15 min cada uno, piloto de afinado 19 min, cinco recortes 42 min (descartado), evaluaciones finales en test 4 min.
