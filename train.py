
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt

from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess
from tensorflow.keras.applications.convnext import preprocess_input as conv_preprocess

model = tf.keras.models.load_model("/content/best_pneumonia_model.keras")
print("Model Loaded Successfully")

img_path = "/content/dataset/val/PNEUMONIA/00000573_008.png"

img = cv2.imread(img_path)
img = cv2.resize(img,(224,224))

img1 = np.expand_dims(img, axis=0)
img2 = np.expand_dims(img, axis=0)

img1 = eff_preprocess(img1)
img2 = conv_preprocess(img2)

# Use an earlier layer instead of top_conv
target_layer_name = None

for layer in model.layers:
    if "block6" in layer.name and isinstance(layer, tf.keras.layers.Conv2D):
        target_layer_name = layer.name
        break

# fallback
if target_layer_name is None:
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            target_layer_name = layer.name
            break

last_conv_layer = model.get_layer(target_layer_name)

print("Using Conv Layer:", last_conv_layer.name)

grad_model = tf.keras.models.Model(
    inputs=model.inputs,
    outputs=[last_conv_layer.output, model.output]
)

with tf.GradientTape() as tape:

    conv_outputs, predictions = grad_model([img1, img2])
    loss = predictions[:,0]

grads = tape.gradient(loss, conv_outputs)
pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

conv_outputs = conv_outputs[0]

heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
heatmap = tf.squeeze(heatmap)

heatmap = tf.maximum(heatmap,0) / tf.reduce_max(heatmap)
heatmap = heatmap.numpy()


img_original = cv2.imread(img_path)

heatmap = cv2.resize(heatmap, (img_original.shape[1], img_original.shape[0]))

# keep only strongest activations
threshold = np.percentile(heatmap, 80)
heatmap_filtered = np.where(heatmap >= threshold, heatmap, 0)

heatmap_filtered = heatmap_filtered / np.max(heatmap_filtered + 1e-8)

heatmap_filtered = np.uint8(255 * heatmap_filtered)
heatmap_filtered = cv2.applyColorMap(heatmap_filtered, cv2.COLORMAP_JET)

overlay = cv2.addWeighted(img_original, 0.7, heatmap_filtered, 0.3, 0)


plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.title("Original X-ray")
plt.imshow(cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(1,3,2)
plt.title("Filtered Grad-CAM")
plt.imshow(heatmap_filtered)
plt.axis("off")

plt.subplot(1,3,3)
plt.title("Overlay (Important Regions)")
plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.show()
