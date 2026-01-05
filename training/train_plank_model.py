import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("plank_dataset.csv")

X = df[["back","hip","knee","neck","hip_height"]].values
y = df["label"].values

# Convert labels to categorical
y = to_categorical(y, num_classes=5)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Build model
model = Sequential([
    Dense(32, activation="relu", input_shape=(5,)),
    Dense(32, activation="relu"),
    Dense(5, activation="softmax")
])

model.compile(optimizer="adam",
              loss="categorical_crossentropy",
              metrics=["accuracy"])

# Train
model.fit(X_train, y_train, epochs=30, batch_size=16, validation_data=(X_test, y_test))

# Save
model.save("plank_model.h5")

print("Model saved as plank_model.h5")
