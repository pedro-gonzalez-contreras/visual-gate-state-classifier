# Guía de uso

Para comparar los tres métodos, recorté mis fotos de forma que en cada imagen se viera una sola puerta. Si tu foto contiene varias, selecciona una con la opción `--crop`.

## Explorar los resultados

Abre `results/gallery.html` en el navegador. Puedes filtrar las fotos en las que falló al menos un método sin instalar Python ni descargar los pesos.

Te recomiendo empezar por `gate_14`. La puerta está abierta, pero ResNet18 le asignó una puntuación del 98 % a «cerrada». En el [mapa de Grad-CAM](assets/gradcam/open_gates.png) puedes comparar las zonas que más influyeron en esa predicción con las de `gate_12`, que sí clasificó bien.

Usé estas 20 fotos durante el desarrollo. Para evaluar el rendimiento en lugares nuevos tendría que repetir la prueba con fotos de otras ubicaciones.

## Ejecutar una predicción

Sigue los pasos de instalación del [README](README.md) con Python 3.11. Necesitas un archivo de pesos compatible para ejecutar la red. Los pesos se guardan por separado y no están incluidos en el repositorio.

```bash
python demo.py --image "PhotosInTheWild/open/gate_12.jpg" --weights models/resnet18_cv_best_fold_state.pth --output outputs/ejemplo
```

Se generan `outputs/ejemplo.png` y `outputs/ejemplo.json`. Para la red pequeña, utiliza `models/smallgatecnn_cv_best_fold_state.pth`. La arquitectura se reconoce automáticamente. Puedes añadir `--crop izquierda arriba derecha abajo` con cuatro números en píxeles de la imagen orientada. Las puntuaciones no son probabilidades calibradas de acierto.

## Repetir la evaluación

```bash
python evaluate_photos.py --photos PhotosInTheWild --weights models/resnet18_cv_best_fold_state.pth models/smallgatecnn_cv_best_fold_state.pth --geometry --output outputs/photos_evaluation.json
python gallery.py --photos PhotosInTheWild --results outputs/photos_evaluation.json --output outputs/gallery.html
```

En esta comparación limité el lado mayor de las imágenes a 640 píxeles para el método geométrico. Para las dos redes usé imágenes en escala de grises. La evaluación mantiene fijos los pesos y los umbrales.

## Probar el método geométrico sin pesos

```bash
python geometry_gap.py --data-root PhotosInTheWild --output-root outputs/geometry --limit 1
```

Este comando usa la resolución original. El resultado puede variar con la escala.
