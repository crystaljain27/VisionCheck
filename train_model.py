import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print("--- Script Started ---")

# --- 1. Define paths for the FULL dataset ---
train_dir = 'dataset/train'
validation_dir = 'dataset/validation'

print(f"Checking for training data in: {os.path.abspath(train_dir)}")
print(f"Checking for validation data in: {os.path.abspath(validation_dir)}")

if not os.path.exists(train_dir) or not os.path.exists(validation_dir):
    print("\\n!!! ERROR: The 'dataset/train' or 'dataset/validation' directory was not found.")
    print("Please make sure your folder structure is correct. Exiting. !!!")
    exit()

# --- 2. Set up Data Generators (with augmentation disabled for now) ---
print("--- Setting up Data Generators ---")
IMG_WIDTH, IMG_HEIGHT = 224, 224
BATCH_SIZE = 32

# No data augmentation for this test, only rescaling
train_datagen = ImageDataGenerator(rescale=1./255)
validation_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_WIDTH, IMG_HEIGHT),
    batch_size=BATCH_SIZE,
    class_mode='categorical')

validation_generator = validation_datagen.flow_from_directory(
    validation_dir,
    target_size=(IMG_WIDTH, IMG_HEIGHT),
    batch_size=BATCH_SIZE,
    class_mode='categorical')

# --- 3. Build the Model with Batch Normalization ---
print("\\n--- Building and Compiling the CNN Model ---")
model = Sequential([
    # A single, simple convolutional layer
    Conv2D(8, (3, 3), activation='relu', input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)),
    MaxPooling2D(pool_size=(2, 2)),
    Flatten(),
    # The output layer
    Dense(4, activation='softmax') # CRITICAL: This ensures 4 outputs
])

# --- 4. Compile with Gradient Clipping ---
print("--- Compiling Model with Gradient Clipping ---")
# Define the optimizer with gradient clipping to prevent exploding gradients
optimizer = Adam(learning_rate=0.00001, clipvalue=1.0)

model.compile(optimizer=optimizer,
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# --- 5. Setup Callbacks ---
early_stopper = EarlyStopping(monitor='val_loss', patience=5, verbose=1, restore_best_weights=True)
lr_reducer = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6, verbose=1)

# --- 6. Start Training ---
print("\\n--- Starting Model Training on Full Dataset ---")
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    epochs=50,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // BATCH_SIZE,
    callbacks=[early_stopper, lr_reducer]
)

print("\\n--- Training Finished. Saving Model. ---")
model.save('eye_disease_model.keras')
print("--- Model saved successfully as eye_disease_model.keras ---")

print("\\n--- Evaluating Final Model ---")
loss, accuracy = model.evaluate(validation_generator)
print(f"Final Validation Loss: {loss}")
print(f"Final Validation Accuracy: {accuracy}")
