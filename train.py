# MobileNetV2 transfer learning on PlantVillage-style folders:
#   data/train/<class>/*.jpg  data/val/<class>/*.jpg
# Usage: pip install tensorflow && python train.py data
import sys
import tensorflow as tf
def main(root='data'):
    train = tf.keras.utils.image_dataset_from_directory(root + '/train', image_size=(224, 224), batch_size=32)
    val = tf.keras.utils.image_dataset_from_directory(root + '/val', image_size=(224, 224), batch_size=32)
    names = train.class_names
    base = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
    base.trainable = False
    model = tf.keras.Sequential([
        tf.keras.layers.Rescaling(1.0 / 255),
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.1),
        base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(len(names), activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(train, validation_data=val, epochs=10)
    print('Classes:', names)
    print('Validation:', model.evaluate(val))
    model.save('plant_model.keras')
if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'data')
