# DeepRTK - GNSS-RTK Enhancement with Deep Learning

## Overview
The **DeepRTK** project aims to enhance the **GNSS-RTK system** using **Deep Learning** techniques. This project improves GNSS positioning accuracy and robustness, especially in **challenging environments** such as **urban canyons, forests, and mountainous regions**, where GNSS signals may be weak or disrupted.

### **Components of the Project:**

1. **Data Collection and Processing**:
   - **GNSS Data** from multiple sources like **GPS, Galileo, BeiDou, GLONASS**.
   - **Data Augmentation**: Simulating realistic noise, multipath effects, and interference.
   - **Preprocessing**: Cleaning and preprocessing data (outlier removal, smoothing, etc.).

2. **Deep Learning Model**:
   - **Model Type**: A neural network that predicts GNSS corrections based on environmental data (signal strength, multipath, etc.).
   - **Integration**: Combining GNSS data with deep learning predictions for improved RTK correction accuracy.

3. **Model Evaluation**:
   - **Training** using existing GNSS datasets.
   - **Evaluation** using **RMSE**, **Precision/Recall**, and other metrics.

4. **Real-Time Processing**:
   - Implementing deep learning models for real-time GNSS corrections during rover or vehicle operation.
   - **Testing in Urban and Mountainous Environments**.

5. **System Enhancements**:
   - **Quantum Encryption**: Secure data communication.
   - **LiDAR/Radar Integration** for detecting space debris.

6. **Code Quality**:
   - Well-structured and clean code in **Python**.
   - **Documentation**: Properly documented code with explanations for each module.


