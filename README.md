🧠 **Deep Learning for Cryptocurrency Price Prediction** 🚀

<div align="center">  
  <img src="https://www.tensorflow.org/images/tf_logo_transp.png" height="120">  
  <img src="https://s3.amazonaws.com/keras.io/img/keras-logo-2018-large-1200.png" height="120">  
</div>

---

## 📌 **Introduction**
This repository leverages **state-of-the-art Deep Learning models** to predict Bitcoin prices 📈, with potential generalization to other cryptocurrencies. The models include **CNNs, LSTMs, and GRUs**, implemented using **Keras** on top of **TensorFlow**.

🔗 **For an in-depth explanation, check out this [blog post](https://blog.goodaudience.com/predicting-cryptocurrency-price-with-tensorflow-and-keras-e1674b0dc58a).**

---

## ⚙️ **Getting Started**
To set up and run this project, ensure you have the following dependencies installed:

### 📌 **Required Dependencies**:
✅ **Python** 2.7 🐍  
✅ **TensorFlow** 1.2.0 🔗  
✅ **Keras** 2.1.1 🏗️  
✅ **Pandas** 0.20.3 📊  
✅ **NumPy** 1.13.3 🔢  
✅ **h5py** 2.7.0 📂  
✅ **scikit-learn** 0.19.1 🤖  

### 🛠 **Installation**:
```bash
pip install tensorflow==1.2.0 keras==2.1.1 pandas==0.20.3 numpy==1.13.3 h5py==2.7.0 scikit-learn==0.19.1
```

---

## 📂 **File Structure**

### 📌 **Model Implementations**:
🔹 `LSTM.py` - **Long Short-Term Memory (LSTM) model** 🧠  
🔹 `GRU.py` - **Gated Recurrent Unit (GRU) model** 🔁  
🔹 `CNN.py` - **1D Convolutional Neural Network (CNN) model** 🎯  

### 📊 **Validation Results Plots**:
The validation results are visualized in the following Jupyter Notebooks 📜:
📈 `Plot_LSTM.ipynb`  
📈 `Plot_GRU.ipynb`  
📈 `Plot_CNN.ipynb`  

### 📥 **Data Collection & Preprocessing**:
Data is collected from **Poloniex** 📊 and stored as an `h5py` file:
📂 `DataCollection.ipynb` - Fetches cryptocurrency data 🔍  
📂 `PastSampler.ipynb` - Prepares historical data samples 📦  

---

## ▶️ **Running the Models**

💡 **To train a model, run the following command:**
```bash
python CNN.py
```
💡 **To visualize results using Jupyter Notebook:**
```bash
jupyter notebook
```
⚠️ **Ensure you run `DataCollection.ipynb` and `PastSampler.ipynb` before training models!**

---

## 📊 **Input, Output & Loss Calculation**
✅ **Input**: A sequence of past Bitcoin price data with a step size of **256** ⏳  
✅ **Output**: Predicted value for the next **16** time steps 🎯  
✅ **Time Span**:
- **Input covers the last 1280 minutes** (each tick represents **5 minutes**) ⏱️  
- **Output predicts the next 80 minutes** 🔮  
✅ **Data Scaling**: MinMaxScaler from `scikit-learn` is applied to normalize values 📏  
✅ **Loss Function**: **Mean Squared Error (MSE)** 📉  

---

## 📊 **Model Performance & Results**

| Model  | Layers | Activation  | Validation Loss | Test Loss (Scale Inverted) |
|--------|--------|------------|----------------|--------------------------|
| 🏆 **LSTM** | 1 | **tanh + Leaky ReLU** | **0.00004** | **15,364** |
| 🚀 **GRU** | 1 | **tanh + Leaky ReLU** | **0.00004** | **15,474** |
| 🔍 **CNN** | 3 | **Leaky ReLU** | **0.00028** | **108,700** |
| 🎯 **Baseline (Lag)** | - | - | - | **19,122** |
| 📉 **Linear Regression** | - | - | - | **19,789** |

### 👉 **Key Observations**:
✔️ **LSTM with tanh & Leaky ReLU performed the best overall** 🎯  
✔️ **GRU had comparable results to LSTM** 🔄  
✔️ **CNNs trained significantly faster (~2 sec/epoch on GPU) but performed slightly worse** ⚡  
✔️ **Deep CNNs (4 layers) with Leaky ReLU had high validation loss, indicating overfitting** 🚧  

---

## 📸 **Visualization of Results**

📌 **LSTM Model (Best Performing)**
<div align="center">  
  <img src="result/bitcoin2015to2017_close_LSTM_1_tanh_leaky_result.png" width="80%">  
</div>

📌 **3-Layer CNN Model**
<div align="center">  
  <img src="result/bitcoin2015to2017_close_CNN_3_leaky_result.png" width="80%">  
</div>

📌 **Baseline Model**
<div align="center">  
  <img src="result/bitcoin2015to2017_close_rw.png" width="80%">  
</div>

📌 **Linear Regression**
<div align="center">  
  <img src="result/bitcoin2015to2017_close_lr.png" width="80%">  
</div>

---

## 🆕 **Recent Updates**
✔️ **Regularization applied** to improve generalization. Check out `PlotRegularization.ipynb` for details! 🎯  

### 🚀 **Coming Soon**:
✅ Support for **Python 3** 🐍  
✅ Implementation with **TensorFlow 2.x & Keras API** 🔗  
✅ Advanced **hyperparameter tuning** for better performance 🎛️  

---

## 📢 **Contributing**
🔹 Found a bug? Have suggestions? **Feel free to submit a pull request or open an issue!** 👥  

---

## 📜 **License**
📌 **This project is licensed under the MIT License** – free to use, modify, and share! 🆓  

💡 **If you found this useful, don’t forget to ⭐ the repo!** 🌟

