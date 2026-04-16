# fix_model.py
# Converts old .h5 model to new SavedModel format
import tensorflow as tf

print("Loading old model...")
model = tf.keras.models.load_model(
    "models/pneumonia_model_best.h5",
    compile=False
)
print("Saving in new format...")
model.save("models/pneumonia_model_saved")
print("✅ Done! Saved to models/pneumonia_model_saved")