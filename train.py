"""
Train a fruit/vegetable image classifier from a folder-based dataset.

Expected dataset layout (Keras image_dataset_from_directory format):
dataset/
  Apple/
    image1.jpg
  Banana/
    image2.jpg
  ...

If your downloaded dataset has train/ and test/ folders, set DATA_DIR to the
train folder below. The script creates model.keras and labels.txt.
"""
from pathlib import Path
import json
import tensorflow as tf

DATA_DIR = Path("dataset")  # Change to "dataset/train" if your archive has train/test folders.
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
SEED = 123

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Dataset folder '{DATA_DIR}' not found. Extract the provided dataset "
        "into a folder named 'dataset' beside train.py."
    )

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
)

class_names = train_ds.class_names
Path("labels.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# Transfer learning with MobileNetV2; preprocessing is included in the model.
base = tf.keras.applications.MobileNetV2(
    input_shape=IMAGE_SIZE + (3,),
    include_top=False,
    weights="imagenet",
)
base.trainable = False

inputs = tf.keras.Input(shape=IMAGE_SIZE + (3,))
x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint("model.keras", save_best_only=True),
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

model.save("model.keras")
Path("training_summary.json").write_text(
    json.dumps({
        "classes": class_names,
        "image_size": IMAGE_SIZE,
        "best_val_accuracy": max(history.history.get("val_accuracy", [0.0])),
    }, indent=2),
    encoding="utf-8",
)
print("Training complete. Created model.keras and labels.txt")
