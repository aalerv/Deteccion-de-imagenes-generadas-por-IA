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

## Segunda ronda (18 de diciembre, mañana)

Ale pide exprimir mas el modelo y una interfaz bonita. Reglas que siguen igual: todo se elige con la validacion anidada; el test ya se consulto una vez con el modelo publicado, asi que cualquier nueva evaluacion en test se anota aqui y el README dara todas las cifras consultadas.

**10:12 La API "no se abre".** Lanzando `iniciar_api.bat` como con doble clic, el servidor arranca bien, pero no abria el navegador, la raiz daba "Not Found" (la interfaz estaba en `/docs`) y una segunda ejecucion fallaba con el puerto ocupado y la ventana se cerraba. Arreglado: comprobaciones de `.venv` y modelo, apertura del navegador, deteccion de una API ya abierta y `pause` si falla.

**10:25 Interfaz web.** Pagina propia en `/` con el estilo de Match Lab (arrastrar y soltar, indicador circular con la marca del umbral, aviso de confianza baja, seccion "Sobre el modelo"). Probada con capturas sin ventana en escritorio y movil.

**10:15 QuickGELU (hipotesis).** open_clip avisaba al cargar CLIP ViT-L/14 de OpenAI de que el modelo usa GELU mientras los pesos se entrenaron con QuickGELU. Las activaciones intermedias, que son justo las que usa el detector, se desvian algo de las originales. Con `force_quick_gelu` (extractores `clip_L14q` y `clip_L14q_recorte`) deberian ser mas fieles y quiza mejores. Coste: extraer train en las dos condiciones de la mezcla, unos 25 min. Si mejora en validacion, hay que extraer tambien test.

**10:35 Tabla de robustez en validacion (metodo).** `Banco.robustez` entrena igual que la validacion (21 pares) y mide la exactitud en 12 condiciones: original, doble JPEG, JPEG 90/75/50, WEBP 80, AVIF 60, HEIC 60, mitad, cuarto, recorte del 60 % central y desenfoque. Usa las 2.000 reales de validacion y las primeras 1.000 falsas de cada generador, para extraer solo 9.000 imagenes por condicion. En las condiciones de compresion las falsas llevan antes un JPEG como el de las reales, para no medir el formato.

**10:42 QuickGELU: mejora.** Con la misma mezcla, el mejor ensemble pasa de 0,961 a **0,965** (`clip_L14q:c13` C=0,0001 + `clip_L14q_recorte:cp13-23m` C=0,0003; doble JPEG 0,967, originales 0,964). La capa 13 sigue siendo la mejor (0,941 sola, frente a 0,934 sin QuickGELU). Se adoptan los extractores con QuickGELU. Siguiente: aumentos de reduccion y WEBP en entrenamiento y tabla de robustez (80 min de extraccion en segundo plano).

**11:15 Prioridad nueva: reales modernas.** La prueba con generadores recientes (`eval_modernos`, OpenFake) muestra que el modelo detecta el 95 % de las falsas nuevas pero solo reconoce el 15 % de las fotos reales de stock de Pexels: llama IA a casi cualquier foto profesional actual. Causa probable: todas las reales de entrenamiento son de ImageNet. Esto pesa mas que cualquier decima en Tiny-GenImage.

**11:30 Reales modernas descargadas.** 8.998 fotos de Unsplash (Lite Dataset, cuya licencia permite usarlas para entrenar modelos; solo fotos con camara en el EXIF, a 1536 px y JPEG 85) y las 5.000 fotos de COCO 2017 val (Flickr, Creative Commons). Ninguna es de OpenFake ni de Pexels, para que esa prueba siga siendo externa. Reparto fijo por nombre de archivo: 70 % entrenamiento (9.839), 15 % validacion (2.058) y 15 % prueba (2.100, no se usa para elegir nada). En la validacion de 21 pares, una fraccion de las reales de entrenamiento pasa a ser moderna (el entrenamiento sigue 1:1) y se mide la exactitud frente a los generadores no vistos con reales de ImageNet y con reales modernas. Se elige por la media de las dos.

**12:30 Validacion con reales modernas.** Con el ensemble actual (QuickGELU, sin modernas), las fotos de Unsplash de validacion solo se reconocen como reales en el 5 % de los casos (umbral 0,35), y las de COCO en el 97 %: se reproduce el fallo de Pexels. Si el 40 % de las reales de entrenamiento son modernas (el entrenamiento sigue 1:1), las de Unsplash pasan al 95-97 % y la exactitud con reales modernas frente a generadores no vistos sube de 0,67 a 0,96. El coste es de unos 2 puntos con reales de ImageNet (de 0,976 a 0,955-0,960). Con el 20 % el arreglo es menor (Unsplash al 89-93 %), y con el 60 % se pierde mas en ImageNet.

**12:50 Busqueda con reales modernas (validacion, media de doble JPEG y originales, umbral elegido en la rejilla).** Mejor: `clip_L14q:c13` (C=0,0003) + `clip_L14q_recorte:cp13-23m` (C=0,001) + `clip_L14q_recorte:cp8-12m` (C=0,001), 40 % de reales modernas, umbral 0,30: puntuacion 0,967 (0,963 con reales de ImageNet, 0,970 con modernas, 97 % de las fotos de Unsplash bien). Las capas 8-12 del recorte aportan medio punto; con el 30 % o el 50 % de modernas, o anadiendo la capa 16, sale peor o igual. Una segunda ronda (capas 4-8, mas C) quedo a medias porque la GPU se lleno (los trabajos se atascan si coinciden con el entrenamiento de planos).

**14:30 Evaluacion en test declarada (segunda consulta del test).** Se evalua una vez el modelo general anterior, sin cambiarlo despues, con `scripts/evaluar_general.py`: protocolos logo y sd15 de Tiny-GenImage test, y las 2.100 reales modernas de la parte de prueba frente a las falsas de test del generador no visto. Despues se medira con OpenFake (`eval_modernos`). Si OpenFake mejora mucho a costa de algo de Tiny-GenImage, se prefiere el modelo general. El README dara las dos cifras de test (0,970 del modelo de la manana y la de este).

**14:40 Resultado en test del modelo general (consulta unica).** Protocolo logo, generador no visto, reales de ImageNet: **0,974** (F1 0,974, AUC 0,997), frente a 0,970 del modelo de la manana. Reales modernas de la parte de prueba: el 97,6 % se reconoce como real (Unsplash 97,0 %, COCO 98,8 %), y la exactitud 1:1 contra las falsas no vistas es 0,973. Robustez: JPEG 90 0,952, JPEG 75 0,955, JPEG 50 0,916, doble JPEG 0,963 y mitad 0,668. Las tres primeras son 1-2 puntos peores que por la manana; la mitad sigue siendo el punto debil. Protocolo sd15 (entrenar solo con SD 1.5): 0,838, frente a 0,899. Con un solo generador, las reales modernas pesan mas y el modelo se vuelve mas prudente. Se adopta el modelo general: mejora la cifra principal y corrige el fallo con fotos actuales.

**15:05 OpenFake con el modelo general (archivos originales, una vez).** Es la evaluacion externa de `eval_modernos`, con las mismas funciones. Exactitud 0,858 y AUC 0,939, frente a 0,776 y 0,896 del primer modelo. Reales de Pexels bien: del 15 % al 75 %; todas las reales, del 60 % al 86 %. Falsas detectadas: del 95 % al 86 %. Solo con reales de LAION: 0,897, frente a 0,922. Los que mas se escapan son Midjourney 6 (47 %), Seedream 4 (40 %), GPT Image 1 (65 %) y DALL-E 3 (71 %). Se adopta el modelo general para la API y la interfaz (`modelos/detector.pt`); el anterior queda en `modelos/detector_v1_imagenet.pt`.

**15:20 Error con la GPU.** Lance la evaluacion en test, el entrenamiento de las sondas y OpenFake "en CPU" con `CUDA_VISIBLE_DEVICES=""`. En Windows, una variable vacia no oculta la tarjeta y usaron la GPU durante la reserva para planos (poco, de 0,3 a 1 GB). Se corrige con `CUDA_VISIBLE_DEVICES=-1`. Ademas, la inferencia en CPU iba en fp16, que es lentisimo; ahora usa fp32 en CPU (unas 10 veces mas rapido). Los resultados no cambian.

**16:05 Aumento de reduccion (validacion, sin reales modernas, CPU).** Se entrena tambien con cada imagen reducida a la mitad (`0|fi+90|mitad@0`). Validada con imagenes reducidas a la mitad, la exactitud pasa de 0,743 a **0,961** con umbral 0,30. Con los originales queda en 0,975 (0,976 sin el aumento) y con doble JPEG en 0,979 (0,978): no cuesta nada. Anadir tambien la mitad con doble JPEG no aporta mas (0,962 / 0,972 / 0,981). Siguiente: extraer las reales modernas reducidas y validar el aumento junto con ellas.

## Tercera ronda (21 de diciembre): imagenes de la web

Ale prueba el detector con imagenes de Google y falla bastante; sospecha de la resolucion. Ale pide ampliar los datos sin esperar a sus imagenes. Regla nueva: commits solo en local, sin push hasta que Ale lo diga.

**13:40 Cadena web.** `perturbar(im, "webK")` simula el camino de una imagen descargada de la web, con una variante fija por imagen y por K, y se aplica igual a reales y falsas. Pasos:
- a veces un recorte o bordes de captura;
- reescalado a un lado menor de 150 a 1024 px (1 de cada 4, miniatura de 200-500 px) con un filtro al azar;
- JPEG o WEBP de calidad 50-95 (a veces dos veces) o PNG.

La variante web1 se reserva para validar y prueba, y web2 se usa para entrenar.

**14:00 Datos nuevos (ninguno de OpenFake, Pexels ni LAION):**
- Falsas de unos 60 modelos de 2024-2026 de Rapidata/text-to-image-human-feedback-benchmark (CC BY 4.0). Casi todas en WEBP, asi que nunca se entrenan tal cual: solo con doble JPEG, reducidas o con la cadena web.
- 6.000 de Midjourney 6 (Photoroom/midjourney-v6-recap, MIT).
- 6.000 de DALL-E 3 (ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions, MIT).
- 15.000 reales de Open Images V4 (Flickr, CC BY 2.0).

Reparto por familia (`src/detector_ia/ampliado.py`):
- Grok, Seedream, Reve y Hunyuan solo para la prueba final.
- Ideogram, Recraft, Wan, Luma y Kling solo para validar (generadores recientes no vistos).
- El resto, 75/12,5/12,5 por imagen.

**14:20 Pausa de GPU.** El portatil va con bateria: la GPU baja a 210 MHz y la bateria cae un 1 % por minuto. Las descargas siguen.

**18:25 Disco lleno.** Con 11 GB libres falla la extraccion de las falsas recientes. Borro las caches de rasgos de `clip_L14`, `clip_L14_recorte` y `clip_L14_recorte5` (47 GB). Son de experimentos anteriores a QuickGELU, el modelo actual no las usa y se pueden regenerar desde las imagenes.

**19:30 Primeras validaciones (red 1 sola, 7 de los 21 pares, umbral 0,3).** Puntuacion = media de exactitudes con originales, doble JPEG, mitad y cadena web, frente a reales de ImageNet y actuales.

| configuracion | puntuacion | web: Tiny | web: falsas recientes vistas | web: nunca vistas |
|---|---|---|---|---|
| modelo actual | 0,756 | 0,709 | 0,582 | 0,557 |
| + mitad y web2 | 0,798 | 0,850 | 0,701 | 0,648 |
| + Open Images | 0,810 | 0,840 | 0,726 | 0,673 |
| + falsas recientes | 0,910 | 0,846 | 0,910 | 0,896 |

Con la cadena web, el modelo actual solo detecta el 25-38 % de las falsas recientes en cualquier tamano. Con todo, detecta el 94-97 %, tambien por debajo de 224 px. Lo que empeora es Tiny-GenImage con archivos originales: 0,923 baja a 0,881.

**Reales que fallan** (`resultados/analisis_validacion.csv`; tipo de contenido por CLIP zero-shot, aproximado). Con la cadena web se reconocen como reales:
- Unsplash 0,82, Open Images 0,88, COCO 0,91, ImageNet 0,92;
- por tipo: ilustraciones 0,61, fotos editadas o HDR 0,79, capturas y texto 0,81, retratos 0,84.

Las familias de validacion nunca vistas con peor deteccion web son Luma (0,79) y Pruna (0,82).

**Cambios:**
- Bajo otras 13.128 fotos de Unsplash Lite (las que tienen EXIF de camara y no estaban ya), que entran con Open Images.
- La API distingue un tercer veredicto, "dudosa", para la franja de probabilidad donde mas falla, y devuelve la probabilidad calibrada (Platt). Las dos cosas se ajustaran en validacion.

**20:10 Disco otra vez casi lleno (6 GB libres).** Borro mas caches regenerables:
- los rasgos de Open Images sin las fotos nuevas de Unsplash (14 GB), que ya no sirven porque el grupo cambia;
- los rasgos de EVA02, DINOv2 y SigLIP de la primera ronda (19 GB), que no usa ningun modelo actual.

**22-dic 02:10 Pausa por orden de Ale.** Paro todo lo mio: no queda ningun proceso de Python ni de GPU del detector. Caches y rasgos intactos.

Por que se alargo: la pasada "original" de la red 2 con las reales nuevas tardo 6,2 h en vez de 10 min. Otro proyecto (un entrenamiento resnet34 de YT) compartia la GPU y llenaba la VRAM (7,8 GB de 8), asi que la memoria se desbordaba a RAM.

**Ya hecho:**
- Rasgos de las dos redes para Tiny-GenImage, Unsplash/COCO y las 31.951 falsas recientes, en todas las condiciones, y del test con la cadena web.
- Reales adicionales (28.127: Open Images + 13.128 Unsplash): red 1 completa; red 2 con mitad y original.
- Validacion con la red 1 sola, 7 pares: puntuacion 0,756 (modelo actual) a 0,912 (todo, C x3). Con las Unsplash nuevas, las fotos de Unsplash bien tras la cadena web pasan de 0,82 a 0,86.

**Para retomar, en orden y con la GPU libre (mirar nvidia-smi y GPU_TURNOS.md):**
1. Faltan 3 pasadas de la red 2 (fi+90, web1, web2): `python logs/extraer_ampliado.py oi`. Las ya hechas se saltan solas; el `.tmp` a medias se sobrescribe.
2. Validacion completa (21 pares, 3 cabezas), que elige umbral, calibracion de Platt y franja dudosa: `python logs/elegir_final.py todo_C3,todo_C3_f35,todo`. Escribe en `resultados/validacion_final.jsonl`.
3. Anotar aqui la eleccion y lanzar una sola vez el test: `python scripts/evaluar_ampliado.py --config "..." --umbral U --franja BAJO ALTO`.
4. Modelo de la app: `python scripts/entrenar_ampliado.py ...`, y despues anadir la calibracion y la franja con `Detector.guardar`. Copiarlo a `modelos/detector.pt`, revisar API e interfaz, actualizar el README y hacer commit local (sin push).

**23-dic 03:20-03:30.** Retomo con el portatil en bateria. La red 2 avanza a 1,5-3 s por lote. Ale pide parar porque aun no puede enchufarlo. Paro sin completar ninguna pasada nueva: la de doble JPEG iba al 55 % y se repetira entera. El punto de parada y los pasos para retomar son los mismos que el 22-dic. Antes de retomar, comprobar que el portatil esta enchufado.

## 23-dic 00:15: eleccion final en validacion (antes de abrir el test)

Validacion completa (21 pares de generadores, 3 redes, condiciones doble/web/mitad/orig, reales:falsas 1:1):

| config | puntuacion | web reales | web falsas |
|---|---|---|---|
| todo | 0,9346 | 0,869 | 0,917 |
| todo_C3 | 0,9371 | 0,879 | 0,918 |
| todo_C3_f35 | 0,9388 | 0,881 | 0,921 |

Elegida: todo_C3_f35. Miembros clip_L14q:c13 (C=9e-4), clip_L14q_recorte:cp13-23m y cp8-12m (C=3e-3),
max_iter 100; 35 % de las reales de Unsplash/COCO y 35 % de Open Images/unsplash2, el resto ImageNet.
Umbral 0,35. Calibracion Platt a=1,6406, b=0,8612. Franja dudosa [0,22, 0,60): 10 % de imagenes
dudosas en validacion, exactitud equilibrada 0,980 fuera de ella. El test se ejecuta una sola vez con esto.

## 23-dic 01:00: test final del modelo ampliado (unica consulta)

`scripts/evaluar_ampliado.py` con la eleccion de arriba. Resultados en `resultados/ampliado_test.csv`.

Tiny-GenImage, dejar un generador fuera (media de 7 pliegues, 1:1, umbral 0,35):

| condicion | exactitud | reales bien | falsas bien | AUC | modelo general anterior |
|---|---|---|---|---|---|
| original | 0,956 | 0,985 | 0,927 | 0,993 | 0,974 |
| doble JPEG | 0,959 | 0,972 | 0,949 | 0,992 | 0,963 |
| JPEG 90 / 75 / 50 | 0,922 / 0,950 / 0,943 | | | | 0,952 / 0,955 / 0,916 |
| mitad | 0,946 | 0,957 | 0,942 | 0,986 | 0,668 |
| web1 | 0,858 | 0,887 | 0,839 | 0,938 | sin medir |

Empeora: originales (0,974 -> 0,956) y JPEG 90 (0,952 -> 0,922), sobre todo VQDM en JPEG 90 (0,652 de falsas)
y ADM y Midjourney en originales. Mejora mucho: mitad (0,668 -> 0,946) y JPEG 50.

Modelo de la app (todos los datos de entrenamiento) contra la prueba de reales actuales (6.300: Unsplash, COCO,
Open Images) y falsas recientes de prueba (7.308, de ellas 4.346 de familias que nunca vio: grok, seedream, reve, hunyuan):

| condicion | exactitud 1:1 | reales bien | falsas bien | dudosas | reales bien fuera de franja | falsas bien fuera de franja |
|---|---|---|---|---|---|---|
| original | 0,985 | 0,974 | 0,996 | 4,2 % | 0,993 | 0,999 |
| web1 | 0,928 | 0,869 | 0,987 | 14,1 % | 0,955 | 0,995 |

Por fuente en web1, reales bien: Unsplash 0,871, COCO 0,911, Open Images 0,851. Falsas de familias nunca vistas en web1: 0,985.
El punto debil sigue siendo la foto real degradada como en la web: 13 % de reales tomadas por IA; de las que no caen en la franja dudosa, el 4,5 %.

## 23-dic 01:45: modelo de la app y OpenFake

`scripts/entrenar_ampliado.py` con la eleccion de la validacion (umbral 0,35, Platt a=1,6406 b=0,8612, franja 0,22-0,60).
Guardado en `modelos/detector_ampliado.pt` y copiado a `modelos/detector.pt` (el modelo general sigue en `modelos/detector_general.pt`).

OpenFake (19 generadores, 1.900 falsas, reales LAION + Pexels). Aviso: varias de sus familias estan ya en el entrenamiento.
- Exactitud 0,832 (general 0,858), AUC 0,942 (0,939). JPEG 90: 0,756.
- Falsas detectadas 95,1 % (general 85,7 %). Midjourney 6 96 %, Seedream 4 83 %, GPT Image 1 94 %.
- Reales bien 71,3 % (general 85,8 %); Pexels 68,5 %, LAION 73,0 %. Con la franja: 57,2 % reales seguras, 33,4 % dudosas, 9,5 % IA con p >= 0,60.
Es la regresion principal: el modelo desconfia mas de las reales de fuentes que no vio. No se ha ajustado nada con estos datos.

## 23-dic 07:25: cuarta ronda (menos falsas alarmas con reales), espacio en disco

Disco con 5 GB libres. Borrado, todo reconstruible: `data/raw/data` (parquets de Tiny-GenImage, 7,8 GB; ya extraidos en
`data/imagenes`, se rebajan con `scripts/descargar_datos.py`) y de la cache de Hugging Face los pesos de SigLIP SO400M,
DINOv2 L/14 y CLIP ViT-H/14 (extractores descartados, 8,2 GB).

Plan de la cuarta ronda (anotado antes de validar):
- Reales variadas (`scripts/descargar_reales_variadas.py`, bytes originales): WIT de Wikipedia (CC BY-SA, antes de 2021)
  y capturas de apps de Rico (2017, CC BY 4.0) para entrenar; PD12M sin Wikimedia ni el Met (dominio publico: iNaturalist,
  museos y archivos) y capturas de webs (silatus, CC BY-NC-SA) solo para validar, como fuentes enteras no vistas;
  Met Museum Open Access (CC0) solo para la prueba. Nada de OpenFake, Pexels ni LAION. La red va a 1,2 MB/s, asi que
  son unas 7.000 de WIT, 3.000 de Rico, 1.500 de PD12M, 300 webs y 3.000 del Met.
- Validacion (`logs/elegir_variadas.py`): 21 pares, 3 redes, condiciones doble/web/mitad/orig. Criterio =
  (2 x reales + falsas) / 3, reales = media de reales reservadas (rv) y reales actuales de validacion bien clasificadas,
  falsas = falsas recientes de validacion detectadas; con la restriccion de detectar al menos el 95 % de las falsas
  recientes en la condicion web. Configuraciones: base (la actual), var10, var20, var25 y var20 con C/3.
  Se elige umbral (0,15-0,75), calibracion de Platt y franja dudosa en validacion.
- El modelo nuevo va a la API solo si mejora el criterio de validacion de la configuracion actual.
- Prueba (`scripts/evaluar_variadas.py`, una vez): reales del Met y de prueba de Unsplash/COCO/Open Images frente a
  falsas recientes de prueba, original y web, comparando el nuevo con el actual y con detector_general.pt.
  Sera la segunda consulta de las falsas recientes de prueba (antes: tercera version), la tercera de las reales
  actuales de prueba (modelo general y tercera version) y la
  primera del Met. OpenFake se consulta una vez al final (seria su cuarta consulta: primer modelo, general, ampliado).

23-dic 08:10. Descarga hecha (indice en `data/reales_variadas/indice.csv`). Notas:
- WIT de `wit_base` viene en miniaturas de 300 px de ancho (ya recomprimidas por Wikimedia); el Met de `openaccess`,
  a unos 550 px, y el primer fragmento es casi todo del departamento "The American Wing", asi que se baja otro
  fragmento (00060) para que la prueba tenga mas variedad.
- Linea base en validacion (configuracion actual, umbral elegido 0,40): reales reservadas bien 0,716 doble / 0,664 web /
  0,758 mitad / 0,785 original; reales actuales de validacion 0,91-0,98; falsas recientes 0,96-0,99. Criterio 0,889.
  Confirma lo que vio OpenFake: con fuentes no vistas, un cuarto o un tercio de las reales sale como IA.
- Mantengo el equipo despierto mientras trabajo (permiso de la app, sin tocar el plan de energia); Ale ha bloqueado el PC.
- 08:30: el Met de prueba queda en 1.500 de The American Wing y 1.500 de Islamic Art (fragmentos 00000 y 00030).

## 23-dic 08:45: eleccion de la cuarta ronda en validacion (antes de abrir el test)

`resultados/validacion_variadas.jsonl`. Criterio = (2 x reales + falsas) / 3 con falsas recientes en web >= 0,95:

| config | umbral | criterio | reales | falsas | reales reservadas web / original | reales actuales web | falsas web |
|---|---|---|---|---|---|---|---|
| base (modelo actual) | 0,40 | 0,889 | 0,843 | 0,982 | 0,664 / 0,785 | 0,906 | 0,960 |
| var10 | 0,40 | 0,920 | 0,890 | 0,981 | 0,768 / 0,870 | 0,897 | 0,958 |
| var20 | 0,40 | 0,923 | 0,894 | 0,981 | 0,793 / 0,880 | 0,885 | 0,959 |
| **var25** | 0,40 | **0,924** | 0,895 | 0,980 | 0,790 / 0,882 | 0,888 | 0,958 |
| var20 con C/3 | 0,40 | 0,920 | 0,890 | 0,981 | 0,790 / 0,878 | 0,876 | 0,958 |

Elegida var25: mismos miembros y C que el modelo actual (c13 C=9e-4; cp13-23m y cp8-12m C=3e-3), reales 30 % Unsplash/COCO,
30 % Open Images/unsplash2, 25 % WIT+Rico y 15 % ImageNet. Umbral 0,40 (con 0,45 las falsas web bajan a 0,946, por debajo
de 0,95). Platt a=1,6250, b=0,4120. Franja dudosa [0,29, 0,62): 9,9 % dudosas, 0,973 fuera. Mejora el criterio del modelo
actual (0,889 a 0,924), asi que ira a la API. Empeora un poco: reales actuales en web (0,906 a 0,888) y la puntuacion
antigua apenas cambia (0,937).
- 08:55: el primer intento del test se paro antes de medir nada (cargaba las redes CLIP de los tres modelos y llenaba la GPU); se relanza solo con las cabezas. No se vio ningun resultado.

## 23-dic 09:00: test de la cuarta ronda (unica consulta)

`scripts/evaluar_variadas.py`, resultados en `resultados/variadas_test.csv`. Consultas: primera del Met, segunda de las
falsas recientes de prueba, tercera de las reales actuales de prueba. Cada modelo con su umbral y su franja
(nuevo 0,40 y 0,29-0,62; actual 0,35 y 0,22-0,60; general 0,30 sin franja). Falsas: 7.308 recientes de prueba.

| condicion | modelo | Met bien | actuales bien | falsas bien | familias reservadas bien | dudosas, media de reales y falsas (Met / actuales) |
|---|---|---|---|---|---|---|
| original | nuevo | **0,937** | **0,980** | 0,990 | 0,987 | 6,2 % / 3,6 % |
| original | actual | 0,917 | 0,974 | **0,996** | **0,994** | 9,1 % / 4,2 % |
| original | general | 0,924 | 0,874 | 0,548 | 0,411 | sin franja |
| web | nuevo | 0,720 | **0,881** | 0,974 | 0,969 | 18,5 % / 12,6 % |
| web | actual | 0,648 | 0,869 | **0,987** | **0,985** | 22,7 % / 14,1 % |
| web | general | **0,733** | 0,795 | 0,256 | 0,222 | sin franja |

Fuera de la franja (Met, web): reales bien 0,838 nuevo frente a 0,788 actual; falsas bien 0,988 frente a 0,995.
Mejora moderada y en la direccion buscada: menos reales tomadas por IA, sobre todo en fuentes no vistas, con las falsas
web aun por encima del 95 %. El Met degradado sigue siendo dificil (28 % de reales por encima del umbral).
El modelo nuevo pasa a `modelos/detector.pt`; el anterior sigue en `modelos/detector_ampliado.pt` (identico, comprobado).

## 23-dic 09:10: OpenFake con el modelo de la cuarta ronda (unica consulta; cuarta de OpenFake en total)

| modelo | exactitud | AUC | reales bien (LAION / Pexels) | falsas bien | JPEG 90 exactitud |
|---|---|---|---|---|---|
| general | **0,858** | 0,939 | **0,858** (0,925 / 0,750) | 0,857 | 0,760 |
| tercera version | 0,832 | 0,942 | 0,713 (0,730 / 0,685) | **0,951** | 0,756 |
| cuarta version | 0,850 | **0,943** | 0,775 (0,807 / 0,724) | 0,925 | 0,760 |

Con la franja 0,29-0,62: reales 66,8 % seguras, 25,7 % dudosas, 7,5 % IA con seguridad (antes 9,5 %). Las falsas que mas
se escapan: Seedream 4 (74 %), Flux 1.1 Pro (79 %), Ideogram 3 (82 %). Recupera la mitad de lo perdido en reales,
a cambio de 2,6 puntos de falsas. No se ha elegido nada con estos datos.

## 23-dic 20:10: ronda F1, plan y limpieza

Objetivo de Ale: más F1 (positiva = IA, conjuntos 1:1), sobre todo degradado como en la web y con reales de fuentes no vistas.

- Caché: borrados 11,3 GB de `cache/rasgos` que ya no usa ninguna parte del proyecto (lista en `logs/cache_sobrante.txt`, generada por `logs/claves_en_uso.py`). Nueva caché compacta `cache/seleccion` (6 GB) con solo las capas que usan los modelos; comprobado que reproduce las predicciones del modelo de la API (diferencia máxima 0,0005 en 50.000 imágenes, un veredicto distinto, justo en el umbral).
- Validación nueva, una sola partición: se entrena solo con la parte de entrenamiento de cada grupo y se mide con reales reservadas (PD12M y webs) y reales actuales de validación frente a las falsas recientes de validación (familias vistas y nuevas), en original y con la cadena web. Criterio: F1 medio de original y web (reales: media de reservadas y actuales); se informa también del peor corte (fuente de reales × familia de falsas × condición).
- Test y OpenFake anteriores ya consultados varias veces: no se usan para decidir. Test nuevo reservado antes de entrenar nada (ver abajo).

## 23-dic 21:00-22:50: pilotos en validación

| modelo | F1 criterio | peor corte | original | web |
|---|---:|---:|---:|---:|
| lineal (configuración actual, reentrenada sin validación) | 0,936 | 0,884 | 0,961 | 0,911 |
| MLP (512, dropout 0,5) | 0,965 | 0,924 | 0,980 | 0,950 |
| MLP grande (1024) | 0,966 | 0,925 | 0,981 | 0,952 |
| MLP fuerte (256, más regularización) | 0,965 | 0,925 | 0,980 | 0,950 |
| LoRA piloto (24.000 por clase, 1 época) | 0,947 | 0,890 | 0,972 | 0,922 |
| LoRA completo (2 épocas, cadena web en el entrenamiento) | 0,958 | 0,905 | 0,979 | 0,935 |
| 3 MLP + LoRA (peso 0,25) | 0,969 | 0,928 | 0,984 | 0,953 |

Las MLP usan épocas fijas, sin parada temprana. Como las variantes y el umbral se eligen en esta validación, la elección final se hace en la mitad A de cada grupo (filas pares) y se informa en la mitad B: lineal 0,935 (peor 0,880), 3 MLP 0,965 (0,921), 3 MLP + LoRA 0,969 (0,924).

## 23-dic 22:55: elección, antes del test

Elegido en la mitad A: 3 MLP + LoRA con peso 0,25, umbral 0,58, Platt a=1,555 b=-0,252, franja dudosa [0,19, 0,84) (como mucho un 10 % de dudosas en validación). Modelo: `modelos/detector_f1.pt`.

Test nuevo (`data/test_nuevo`, `scripts/descargar_test_nuevo.py`), con fuentes y generadores que no se han usado nunca:
- reales: 1.200 fotos de Flickr30k y 1.132 obras de WikiArt; se quitan 45 y 55 que se parecen (dHash, distancia ≤ 6) a alguna real de entrenamiento o validación (`logs/duplicados_test_nuevo.py`);
- falsas: Kandinsky 2.2 (1.632), Würstchen (1.632), Kandinsky 3 (280) y Kolors (160); ninguno está entre los 63 generadores recientes ni en Tiny-GenImage.
Las falsas son PNG y las reales JPEG: en "original" las falsas pasan por doble JPEG, como en los test anteriores. Se consulta una vez, con el modelo nuevo, el actual y el general. Consultas del test anterior (Met y actuales): 2; OpenFake: 5 tras esta ronda.

## 23-dic 23:30: test de la ronda F1 (consulta única)

F1 con tantas reales como falsas (cada fuente de reales pesa lo mismo), umbral de cada modelo. Original: falsas con doble JPEG.

| prueba | condición | nuevo | actual (cuarta versión) | general |
|---|---|---:|---:|---:|
| test anterior (Met y actuales frente a falsas recientes) | original | 0,985 | 0,975 | 0,665 |
| test anterior | web | 0,952 | 0,897 | 0,343 |
| test nuevo (Flickr30k y WikiArt frente a Kandinsky 2.2/3, Würstchen, Kolors) | original | 0,984 | 0,886 | 0,917 |
| test nuevo | web | 0,948 | 0,862 | 0,760 |

Reales bien (nuevo / actual): Met 96,2 / 93,7 % en original y 87,3 / 72,0 % en web; actuales 99,9 / 98,0 % y 98,5 / 88,1 %; Flickr30k 100 / 99,9 % y 99,6 / 95,8 %; WikiArt 94,8 / 49,1 % y 93,8 / 45,0 %.
Falsas bien (nuevo / actual): recientes 99,0 / 99,0 % y 97,3 / 97,4 %; test nuevo 99,4 / 99,8 % y 93,1 / 98,1 % (Kandinsky 2.2 91,9 / 97,2 %, Würstchen 93,0 / 98,7 % en web).
Lo que empeora: detecta menos falsas del test nuevo degradadas como en la web, y la franja dudosa es más ancha (17 % de dudosas en el test anterior en web y 26 % en el nuevo, frente al 16 % y 17 %); a cambio casi no toma reales por IA con seguridad (2,2 % en el test anterior en web, antes 7,6 %).

## 24-dic 00:00: OpenFake con el modelo de la ronda F1 (quinta consulta) y parada hasta mañana

| condición | modelo | F1 | exactitud | reales bien | falsas bien |
|---|---|---:|---:|---:|---:|
| original | nuevo | 0,867 | 0,877 | 95,8 % | 79,7 % |
| original | cuarta versión | 0,861 | 0,850 | 77,5 % | 92,5 % |
| JPEG 90 | nuevo | 0,835 | 0,850 | 93,7 % | 76,2 % |
| JPEG 90 | cuarta versión | 0,782 | 0,760 | 65,8 % | 86,1 % |

Empeora la detección de falsas de OpenFake: Qwen-Image 39 %, Seedream 4 52 %, Flux 1.1 Pro 58 %, Ideogram 3 65 %.

Estado al parar (orden de Ale: terminar OpenFake y dejar el resto para mañana):
- `modelos/detector.pt` ya es el modelo nuevo (copia de `modelos/detector_f1.pt`); el anterior está en `modelos/detector_variadas.pt` (comprobado idéntico con cmp antes de copiar). Para volver atrás: `cp modelos/detector_variadas.pt modelos/detector.pt`.
- Pesos LoRA en `modelos/lora_total.pt`; cabezas en `resultados/f1/*_cabezas.pt`; probabilidades de validación y test en `resultados/f1/`; test en `resultados/f1_test.csv`; OpenFake en `resultados/openfake/f1_*.csv`.
- Pendiente mañana (unos 45 min, sin GPU salvo una prueba corta): README e interfaz con las cifras; `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe -m pytest -q`; prueba de humo de `Detector.cargar("modelos/detector.pt")` con una real y una falsa; commit local como aale21 (detector.py, extractores.py, busqueda.py, scripts nuevos `descargar_test_nuevo.py`, `piloto_lora_web.py`, `evaluar_f1.py`, logs `f1_validacion.py`, resultados); borrar `cache/rasgos` (unos 110 GB, la caché compacta `cache/seleccion` basta) y `modelos/lora_piloto.pt`; reiniciar la API con `iniciar_api.bat`.

## 24-dic 09:00-09:50: cierre de la ronda F1

- Caché: borrada `cache/rasgos` entera (188 archivos, 117,9 GB; comprobado antes que la ruta está dentro del proyecto y sin enlaces). Se conservan `cache/seleccion` (6,4 GB, la que usan los modelos), `cache/clip` y `cache/frecuencia` (0,3 GB, líneas base). Quedan 115 GB libres. `modelos/lora_piloto.pt` se conserva.
- `logs/f1_validacion.py` y `logs/duplicados_test_nuevo.py` pasan a `scripts/` (la carpeta `logs/` no está en git); `evaluar_f1.py` ya no depende de `logs/`: la calibración de Platt y la franja dudosa están copiadas en `scripts/f1_validacion.py`.
- README e interfaz con las cifras de la quinta versión.
- Pruebas: 15 de 15 bien. API con el modelo nuevo: una foto de Flickr30k sale real (0,0 %), una imagen de Kandinsky 2.2 sale IA (100 %) y la misma foto en HEIC sale real (0,2 %). Tiempo con la GPU: 61 ms por imagen suelta y 35 ms en lotes de 32 (cuarta versión: 38 y 24 ms).

## 24-dic 10:00-13:15: capturas nuevas y prueba con imágenes de la web

- Capturas de la interfaz rehechas con el modelo de la quinta versión y ejemplos de licencia libre (Met y PD12M en CC0; Midjourney 6 y DALL-E 3 de conjuntos MIT). Commit local fbbe228.
- Prueba con imágenes de la web, sin entrenar ni ajustar nada (informe en `resultados/web_prueba_informe.md`). Wikimedia Commons dejó de servir descargas (429) y Openverse agotó su cuota diaria; se usaron conjuntos públicos con los archivos tal como se publicaron (4 fuentes de IA y 7 de reales, máximo un tercio por fuente). Lista cerrada con semilla 0 antes de predecir; 31 duplicados con imágenes ya usadas fuera. Antes de predecir se rehicieron 4 fuentes que salían repetidas (Rapidata) o de una sola clase (Food-101, mascotas, coches).
- Resultado: F1 0,832 (IC 95 % 0,764-0,889), exactitud 0,855; reales bien 99 %, IA bien 72 %; 49 % de las IA en la franja dudosa. Fallos: paisajes fotorrealistas (Nano Banana, Seedream 4.5), ilustraciones y anime de GPT Image, fotos de estudio de Seedream 4.5; una pintura de Van Gogh tomada por IA. Reducir las imágenes grandes a 1024 px no cambia la detección.

## 25-dic 00:40-04:20: sexta ronda (prueba de 1.898 y reentreno con IA 2025-2026), parada a medias

Prueba nueva en `pruebas_web_2000/` (fuera de git; origen y licencias en `origen.csv`, columna `elegida`). Lista cerrada con semilla 2000 antes de predecir: 949 reales (7 fuentes) y 949 IA (6 fuentes, unos 12 generadores), tipos en la misma proporción en las dos clases, duplicados con todo lo usado antes fuera (dHash, Hamming <= 6). No llega a 2.000: no había más candidatas válidas con los tipos igualados. Las fuentes más grandes tienen 200 por clase (21 %, algo por encima del tope del 20 %). Copia igualada en `igualadas/` (misma mezcla JPEG/WEBP/PNG en las dos clases, calidad 70-95, lado máximo 1024).

| prueba | modelo | F1 | exactitud | reales bien | IA bien | dudosas reales / IA |
|---|---|---:|---:|---:|---:|---:|
| igualada | actual (0,58) | 0,805 | 0,813 | 85,6 % | 77,0 % | 43 % / 44 % |
| igualada | sexta (0,62) | 0,821 | 0,832 | 89,5 % | 77,0 % | 39 % / 36 % |
| original | actual (0,58) | 0,805 | 0,821 | 90,5 % | 73,8 % | 35 % / 47 % |
| original | sexta (0,62) | 0,802 | 0,823 | 93,0 % | 71,5 % | 32 % / 40 % |
| pruebas_web (200) | actual | 0,832 | | 99 % | 72 % | |
| pruebas_web (200) | sexta | 0,859 | | 99 % | 76 % | |

pruebas_web ya guió esta ronda (tipos débiles), así que no es independiente.

Entrenamiento: datos en `data/sexta/` (índice `indice.csv`; 1.415 IA y 1.025 reales de entrenamiento; Qwen-Image-2512 y Lamoda solo en validación). Elegido en validación MLP nuevas + LoRA nueva (umbral 0,62, Platt a=1,626 b=-0,271, franja 0,20-0,83): criterio 0,967 y peor grupo 0,922, frente a 0,944 y 0,861 del actual; reales en validación web 96,7 %. Guardado en `modelos/detector_sexta.pt` (LoRA en `modelos/lora_sexta.pt`; cabezas en `resultados/sexta/s6_*_cabezas.pt`). `modelos/detector.pt` NO se ha cambiado.

Parada (orden de Ale, 04:10 UTC): se cortó `sexta_tests_anteriores.py` a medias (no escribió resultados). No queda ningún proceso ni la API abierta. Pendiente para mañana, en este orden:
1. Tests anteriores (unos 25 min, GPU): `.venv/Scripts/python.exe -u scripts/sexta_tests_anteriores.py`
2. OpenFake, sexta consulta (unos 20 min, GPU): `.venv/Scripts/python.exe scripts/evaluar_openfake.py --modelo modelos/detector_sexta.pt --nombre sexta`
3. Análisis de fallos por tipo, generador, fuente y tamaño de los dos modelos en la prueba de 1.898 (unos 15 min, sin GPU): predicciones en `pruebas_web_2000/pred_{actual,sexta}_{original,igualada}.csv`.
4. Si se confirma: `cp modelos/detector.pt modelos/detector_quinta.pt` y `cp modelos/detector_sexta.pt modelos/detector.pt`; README, interfaz y `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe -m pytest -q` (unos 30 min).
5. Commit local y borrar la caché temporal de esta ronda (`cache/rasgos`, anotando tamaño) (unos 10 min).

## 25-dic 09:50-11:00 (hora local): cierre de la sexta ronda

- Pruebas anteriores con el modelo nuevo (`resultados/sexta/tests_anteriores.csv`): F1 0,985 → 0,986 y 0,952 → 0,960 en la anterior (original y web), 0,984 → 0,987 y 0,948 → 0,946 en la nueva. Dudosas algo menos en todas. Cuarta consulta de las fotos actuales, tercera del Met y segunda de la prueba nueva.
- OpenFake (sexta consulta): F1 0,867 → 0,868 original y 0,835 → 0,843 en JPEG 90; reales bien 96,5 %, falsas 79,4 %. Empeoran Qwen-Image (39 → 32 %) y Seedream 4 (52 → 48 %); mejora GPT Image 1 (79 → 92 %).
- Fallos en la prueba de 1.898 (`scripts/sexta_fallos.py`, `resultados/sexta/fallos_prueba_1898.csv`): lo peor para los dos modelos son los paisajes generados (52 %) y FLUX.2 klein (58 %); el nuevo empeora en producto de Gemini 3.1 Flash Image / GPT Image 2 y en IA grande en original, y mejora en reales de producto, DOCCI y Danbooru y en ilustraciones generadas.
- Como el nuevo gana en validación, pasa a ser el de la API: `modelos/detector.pt` = `detector_sexta.pt` (comprobado con cmp); la quinta queda en `modelos/detector_quinta.pt` (idéntica a `detector_f1.pt`). README e interfaz actualizados; pruebas 15 de 15 bien.
- Caché: borrada `cache/rasgos` (2 carpetas, 2,7 GB, toda de esta ronda; la de rondas anteriores ya se había borrado). Se conservan `cache/seleccion` (6,5 GB), `data/sexta` y `pruebas_web_2000`.

## 25-dic 15:15-19:10 (hora local): sexta versión en GitHub y séptima ronda (piloto de redes más grandes)

- Push de main a aalerv: afbd747 → 8b3e7f4 (4 commits de aale21, sin pesos ni datos).
- Lección: la validación de la sexta subió 0,944 → 0,967 y la prueba de 1.898 solo 0,805 → 0,821. Desde ahora la de 1.898 es desarrollo (mitad A para elegir, mitad B para informar), más una validación con fuentes enteras fuera.
- Prueba final nueva (`pruebas_final/`, fuera de git; `scripts/septima_prueba.py`, semilla 7000): 688 imágenes (344 + 344) de So-Fake-OOD (reales de Reddit, Tumblr y Bluesky; 15 generadores), CivitAI y KonIQ-10k. Cerrada antes de predecir y SIN consultar. No llega a 1.000 por falta de reales de fuentes nuevas; el tope por fuente se subió de 100 a 150 antes de predecir nada, y KonIQ y Reddit dan 150 reales cada una.
- Piloto (`scripts/septima_piloto.py`, `resultados/septima/piloto.csv`): sonda con 3.000 imágenes. F1 mitad B igualada: CLIP actual 0,798; EVA02 0,788; teselas 0,813; DINOv2 0,723; SigLIP2 a 512 0,707. Modelo actual 0,833; actual + sonda 0,845 (también con la sonda del CLIP actual). Ninguna llega a +0,02: no se escala y el modelo de la app no cambia.
- DINOv3 no se probó: sus pesos piden aceptar condiciones con una cuenta.
- Pesos de SigLIP2 y DINOv2 bajados con curl a `modelos/externos` (5,8 GB, fuera de git); la descarga de huggingface_hub se colgaba. Borradas dos descargas a medias mías de DINOv2 en la caché de Hugging Face (0,8 GB) y `cache/rasgos` del piloto (5 carpetas, 6,3 GB).
