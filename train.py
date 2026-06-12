import pickle
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.applications import MobileNetV2

from tensorflow.keras.layers import (
    Dense,
    Dropout,
    GlobalAveragePooling2D
)

from tensorflow.keras.models import Model

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

IMG_SIZE = (224, 224)

BATCH_SIZE = 32

# =====================================
# DATA AUGMENTATION
# =====================================

train_datagen = ImageDataGenerator(

    rescale=1./255,

    validation_split=0.2,

    rotation_range=25,

    zoom_range=0.25,

    width_shift_range=0.25,

    height_shift_range=0.25,

    shear_range=0.2,

    horizontal_flip=True
)

train_generator = train_datagen.flow_from_directory(

    "data/Multi-class Weather Dataset",

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="categorical",

    subset="training",

    shuffle=True
)

val_generator = train_datagen.flow_from_directory(

    "data/Multi-class Weather Dataset",

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="categorical",

    subset="validation",

    shuffle=False
)

# =====================================
# SAVE CLASS NAMES
# =====================================

class_names = list(
    train_generator.class_indices.keys()
)

with open(
    "models/class_names.pkl",
    "wb"
) as f:

    pickle.dump(class_names, f)

# =====================================
# MOBILENETV2
# =====================================

base_model = MobileNetV2(

    weights="imagenet",

    include_top=False,

    input_shape=(224,224,3)
)

base_model.trainable = False

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dense(
    128,
    activation="relu"
)(x)

x = Dropout(0.3)(x)

outputs = Dense(
    len(class_names),
    activation="softmax"
)(x)

model = Model(
    inputs=base_model.input,
    outputs=outputs
)

model.compile(

    optimizer="adam",

    loss="categorical_crossentropy",

    metrics=["accuracy"]
)

# =====================================
# CALLBACKS
# =====================================

early_stop = EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=2,

    verbose=1
)

checkpoint = ModelCheckpoint(

    "models/best_weather_model.keras",

    monitor="val_accuracy",

    save_best_only=True,

    verbose=1
)

# =====================================
# TRAIN PHASE 1
# =====================================

history = model.fit(

    train_generator,

    validation_data=val_generator,

    epochs=20,

    callbacks=[
        early_stop,
        reduce_lr,
        checkpoint
    ]
)

# =====================================
# FINE TUNING
# =====================================

base_model.trainable = True

for layer in base_model.layers[:-30]:

    layer.trainable = False

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        1e-5
    ),

    loss="categorical_crossentropy",

    metrics=["accuracy"]
)

history_fine = model.fit(

    train_generator,

    validation_data=val_generator,

    epochs=5
)

model.save(
    "models/final_weather_model.keras"
)

print(
    "Training Completed"
)