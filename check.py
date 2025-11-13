from tensorflow.keras.models import load_model

model = load_model('Model\eegnet_adhd_final_model.h5')
model.summary()
