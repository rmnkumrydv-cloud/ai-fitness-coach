import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

df = pd.read_csv("tree_dataset.csv")

X = df[["knee","hip_height","arm_height","torso"]].values
y = df["label"].values

y = to_categorical(y, num_classes=5)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = Sequential([
    Dense(32, activation="relu", input_shape=(4,)),
    Dense(32, activation="relu"),
    Dense(5, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

model.fit(X_train, y_train, epochs=30, validation_data=(X_test, y_test))

model.save("tree_model.h5")
print("Tree model saved")
