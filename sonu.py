
# -------------------------------
# STEP 1: Import Libraries
# -------------------------------
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
import matplotlib.pyplot as plt

# -------------------------------
# STEP 2: Create Data
# -------------------------------
data = [120, 135, 150, 170, 160, 180, 200, 210, 190, 220,
        230, 250, 260, 270, 290, 300, 310, 330, 350, 360]

df = pd.DataFrame(data, columns=['y'])

# -------------------------------
# STEP 3: Scaling
# -------------------------------
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(df)

# Create sequences
X, y = [], []
for i in range(5, len(data_scaled)):
    X.append(data_scaled[i-5:i])
    y.append(data_scaled[i])

X, y = np.array(X), np.array(y)

# -------------------------------
# STEP 4: Model
# -------------------------------
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)))
model.add(LSTM(50))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mse')

# -------------------------------
# STEP 5: Train
# -------------------------------
model.fit(X, y, epochs=10, batch_size=8)

# -------------------------------
# STEP 6: Predict
# -------------------------------
pred = model.predict(X)
pred = scaler.inverse_transform(pred)

# -------------------------------
# STEP 7: Plot
# -------------------------------
plt.plot(df['y'][5:], label="Actual")
plt.plot(pred, label="Predicted")
plt.legend()
plt.title("LSTM Prediction (No File)")
plt.show()