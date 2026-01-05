import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("goddess_dataset.csv")

X = df[["knee","arm_height","torso"]].values
y = df["label"].values

y = to_categorical(y, num_classes=4)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = Sequential([
    Dense(32, activation="relu", input_shape=(3,)),
    Dense(32, activation="relu"),
    Dense(4, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

model.fit(X_train, y_train, epochs=30, validation_data=(X_test, y_test))

model.save("goddess_model.h5")
print("goddess_model.h5 saved")
