import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# ===============================================
# a. Load Dataset (CIFAR-10) - contains 10 object classes
# ===============================================
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Normalize pixel values
x_train, x_test = x_train / 255.0, x_test / 255.0

# Class labels in CIFAR-10
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# ===============================================
# b. Load Pre-trained Model (MobileNetV2)
# ===============================================
base_model = MobileNetV2(input_shape=(96, 96, 3), include_top=False, weights='imagenet')

# Freeze lower convolutional layers
for layer in base_model.layers:
    layer.trainable = False

# ===============================================
# c. Add a Custom Classifier Head
# ===============================================
model = models.Sequential([
    tf.keras.layers.Resizing(96, 96),          # Resize CIFAR images to MobileNet input
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(10, activation='softmax')     # CIFAR-10 has 10 classes
])

# ===============================================
# d. Compile and Train the Model
# ===============================================
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(x_train, y_train, epochs=2, validation_data=(x_test, y_test))

# ===============================================
# e. Fine-tune the Model (Unfreeze last few layers)
# ===============================================
for layer in base_model.layers[-30:]:   # Unfreeze last 30 layers
    layer.trainable = True

model.compile(optimizer=Adam(learning_rate=1e-5),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

fine_tune_history = model.fit(x_train, y_train, epochs=3, validation_data=(x_test, y_test))

# ===============================================
# Evaluate Model
# ===============================================
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"\n✅ Test Accuracy: {test_acc:.4f}")

# ===============================================
# Plot Training Curves
# ===============================================
plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'] + fine_tune_history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'] + fine_tune_history.history['val_accuracy'], label='Val Acc')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# ===============================================
# Predict a few samples
# ===============================================
import numpy as np
predictions = model.predict(x_test[:10])
pred_labels = np.argmax(predictions, axis=1)

plt.figure(figsize=(10,3))
for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(x_test[i])
    plt.title(f"Pred: {class_names[pred_labels[i]]}")
    plt.axis('off')
plt.show()