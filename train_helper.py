# from config import MODELS_DIR, save_trained_model
# import tensorflow as tf


# def fit_and_save(
#     model: tf.keras.Model,
#     model_name: str,
#     train_ds,
#     val_ds,
#     epochs: int,
#     callbacks: list | None = None,
# ):
#   checkpoint_path = MODELS_DIR / f"{model_name.lower().strip()}.keras"
#   ckpt = tf.keras.callbacks.ModelCheckpoint(
#       filepath=str(checkpoint_path),
#       monitor="val_accuracy",
#       save_best_only=True,
#       mode="max",
#       verbose=1,
#   )
#   cb_list = list(callbacks) if callbacks else []
#   cb_list.append(ckpt)

#   history = model.fit(
#       train_ds,
#       validation_data=val_ds,
#       epochs=epochs,
#       callbacks=cb_list,
#       verbose=1,
#   )
#   # حفظ النسخة النهائية (أو الأفضل حسب restore_best_weights)
#   save_trained_model(model, model_name)
#   return history