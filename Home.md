
# TrackMaster AI Face Detection Project

## Overview

The TrackMaster AI Face Detection Project is a comprehensive system designed to scrape images of celebrities, detect faces, prepare data for training, train a neural network model, and evaluate its performance. This documentation provides a detailed explanation of the technical aspects and methodologies used throughout the project.

## Face Detection

**Face Detection Methodology:**
- **Library Used:** MTCNN (Multi-task Cascaded Convolutional Networks)
- **Process:**
  - **Image Loading:** Images are read using OpenCV.
  - **Face Detection:** The MTCNN library is used to detect faces in the images. This involves three stages: Proposal Network (P-Net), Refine Network (R-Net), and Output Network (O-Net).
  - **Bounding Box Extraction:** For each detected face, the bounding box coordinates are extracted.
  - **Face Cropping:** Faces are cropped from the images based on the bounding box coordinates and saved for further processing.

## Data Preparation

**Data Preparation Steps:**
- **Loading Images:** Images are loaded from the processed dataset.
- **Resizing and Normalizing:** Each image is resized to 128x128 pixels and normalized to a range of [0, 1].
- **Label Encoding:** Labels are encoded into numerical values.
- **Splitting Data:** The dataset is split into training and validation sets using an 80-20 split.
- **Saving Prepared Data:** The prepared data (images and labels) are saved as pickle files for easy loading during training.

**Code Example:**
\```python
def load_data(dataset_path, image_size=(128, 128)):
    images = []
    labels = []
    label_dict = {}
    label_counter = 0

    for label in os.listdir(dataset_path):
        label_path = os.path.join(dataset_path, label)
        if os.path.isdir(label_path):
            label_dict[label] = label_counter
            for image_file in os.listdir(label_path):
                image_path = os.path.join(label_path, image_file)
                try:
                    image = Image.open(image_path).convert('RGB')
                    image = image.resize(image_size)
                    images.append(np.array(image))
                    labels.append(label_counter)
                except Exception as e:
                    print(f"Error loading image {image_path}: {e}")
            label_counter += 1

    images = np.array(images)
    labels = np.array(labels)
    images = images / 255.0  # Normalize images

    return images, labels, label_dict
\```

## Model Training

**Training Methodology:**
- **Model Architecture:** MobileNetV2, a lightweight convolutional neural network designed for mobile and embedded vision applications.
- **Layers Added:**
  - Global Average Pooling
  - Dense Layer with 1024 units and ReLU activation
  - Dense Layer with softmax activation for classification
- **Compilation:** The model is compiled using the Adam optimizer and categorical cross-entropy loss function.
- **Training Process:** The model is trained on the prepared dataset with a specified number of epochs and batch size.

**Code Example:**
\```python
def train_model(data_path, epochs, batch_size):
    data, labels = load_data(data_path)
    img_size = (128, 128)
    X, y = preprocess_data(data, labels, img_size)
    
    num_classes = len(set(labels))
    y = tf.keras.utils.to_categorical([list(set(labels)).index(label) for label in y], num_classes)
    
    base_model = MobileNetV2(include_top=False, weights='imagenet', input_shape=(128, 128, 3))
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    for layer in base_model.layers:
        layer.trainable = False
    
    model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])
    datagen = ImageDataGenerator(validation_split=0.2)
    train_generator = datagen.flow(X, y, batch_size=batch_size, subset='training')
    validation_generator = datagen.flow(X, y, batch_size=batch_size, subset='validation')
    
    model.fit(train_generator, validation_data=validation_generator, epochs=epochs)
    model.save('models/mobilenetv2_face_recognition.h5')
\```

## Model Evaluation

**Evaluation Metrics:**
- **Accuracy:** The proportion of correct predictions out of the total predictions.
- **Precision:** The proportion of true positive results out of all positive results predicted by the model.
- **Recall:** The proportion of true positive results out of all actual positive instances in the dataset.
- **F1 Score:** The harmonic mean of precision and recall.

**Evaluation Process:**
- **Loading the Model:** The trained MobileNetV2 model is loaded.
- **Loading the Data:** The validation dataset is loaded.
- **Prediction:** The model predicts the classes of the validation images.
- **Metrics Calculation:** Accuracy, precision, recall, and F1 score are calculated along with a detailed classification report.

**Code Example:**
\```python
def evaluate_model():
    model_path = 'models/mobilenetv2_face_recognition.h5'
    model = tf.keras.models.load_model(model_path)
    X_val, y_val = load_data('prepared_data/val_data.pkl')
    y_pred = model.predict(X_val)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    accuracy = accuracy_score(y_val, y_pred_classes)
    precision = precision_score(y_val, y_pred_classes, average='weighted')
    recall = recall_score(y_val, y_pred_classes, average='weighted')
    f1 = f1_score(y_val, y_pred_classes, average='weighted')
    report = classification_report(y_val, y_pred_classes)
    
    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "report": report
    }
    
    log_dir = 'Model_Evaluation_Logs'
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, 'evaluation_metrics.json'), 'w') as f:
        json.dump(metrics, f)
\```

## Future Improvements

**Comparing Multiple Models:**
- **Approach:** Train and evaluate multiple pre-trained models (e.g., VGG16, ResNet50) and custom neural network architectures.
- **Criteria:** Compare models based on accuracy, precision, recall, F1 score, and computational efficiency.
- **Implementation:** Implement each model, train on the same dataset, and evaluate using the same metrics.

**Custom Neural Network:**
- **Architecture:** Design a custom neural network architecture optimized for the specific face recognition task.
- **Comparison:** Evaluate the custom model against pre-trained models and identify strengths and weaknesses.
