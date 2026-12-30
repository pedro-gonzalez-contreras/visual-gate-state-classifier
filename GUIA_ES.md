# Guía de uso

El proyecto compara la clasificación abierta/cerrada de barreras de acceso. La entrada debe mostrar una barrera o su recorte. No localiza automáticamente todas las puertas de una escena.

## Ver la demostración

Abre `results/gallery.html` para ver los veinte recortes y filtrar los errores sin instalar Python ni descargar los pesos.

ResNet18 acierta 13 de los 20 recortes (65%), frente a 11/20 de una regla que siempre responde «cerrada». Solo detecta 2 de las 9 abiertas. La red pequeña acierta 6/20 y el método geométrico 11/20. Los recortes ya se usaron durante el desarrollo.

## Ejecutar una predicción

Instala Python 3.11 y sigue los pasos de instalación del README. Necesitas un checkpoint compatible guardado localmente; los pesos no se incluyen en la carpeta pública.

```bash
python demo.py --image "PhotosInTheWild/open/gate_12.jpg" --weights models/resnet18_cv_best_fold_state.pth --output outputs/ejemplo
```

Se generan `outputs/ejemplo.png` y `outputs/ejemplo.json`. Para la red pequeña, utiliza `models/smallgatecnn_cv_best_fold_state.pth`. La arquitectura se reconoce automáticamente. Puedes añadir `--crop izquierda arriba derecha abajo` con cuatro números en píxeles de la imagen orientada. Las puntuaciones no son probabilidades calibradas de acierto.

## Repetir la evaluación

```bash
python evaluate_photos.py --photos PhotosInTheWild --weights models/resnet18_cv_best_fold_state.pth models/smallgatecnn_cv_best_fold_state.pth --geometry --output outputs/photos_evaluation.json
python gallery.py --photos PhotosInTheWild --results outputs/photos_evaluation.json --output outputs/gallery.html
```

El método geométrico utiliza imágenes de hasta 640 píxeles de lado mayor en esta comparación. Los dos modelos utilizan el preprocesado en gris del cuaderno. No se realiza entrenamiento ni ajuste de umbrales durante la evaluación.

## Qué se puede publicar

Solo se incluyen 20 recortes autorizados de PhotosInTheWild, sin metadatos de captura. Las fotos mantienen sus derechos de autor. La licencia MIT se aplica al código.

## Qué falta mejorar

La caída de rendimiento entre los datos de desarrollo y las fotos propias indica un problema de generalización. Antes de ofrecer una aplicación fiable, hacen falta más escenas, separación por escena/sesión, reentrenamiento con estados guardados correctamente y una evaluación nueva. Las correcciones del código no cambian retroactivamente los pesos recuperados.
