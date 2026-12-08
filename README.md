# AI-Based Network Threat Detection System

An AI/ML-based cybersecurity project focused on detecting potentially malicious network activity using machine learning and deep learning techniques. This project explores network traffic analysis, data preprocessing, anomaly detection, classification models, and model comparison using the CICIDS2017 dataset.

The objective is to investigate how machine learning can help identify suspicious network behavior and support more effective network intrusion detection.

---

## Overview

Network attacks are becoming increasingly sophisticated, making the detection of malicious traffic an important part of cybersecurity. Traditional rule-based detection systems can struggle with previously unseen or evolving attack patterns.

This project explores a data-driven approach to network threat detection by applying multiple machine learning and deep learning algorithms to network traffic data.

The implementation includes:

- Network traffic data analysis and exploratory data analysis (EDA).
- Data cleaning, preprocessing, and feature preparation.
- Binary and multiclass classification experiments.
- Anomaly detection techniques.
- Synthetic data generation and class imbalance experimentation.
- Model performance comparison and visualization.
- A Python-based application for interacting with the detection system.

## Key Features

- **Network Traffic Analysis:** Explore network traffic patterns and identify characteristics associated with malicious activity.
- **Data Preprocessing:** Prepare network traffic data for machine learning experiments.
- **Multiple ML Models:** Experiment with different classification and anomaly detection approaches.
- **Anomaly Detection:** Explore unsupervised techniques for identifying unusual network behavior.
- **Class Imbalance Handling:** Investigate synthetic data generation using CTGAN and other balancing approaches.
- **Model Evaluation:** Compare model performance using evaluation metrics and visualizations.
- **Interactive Application:** Includes a Python application for interacting with the project.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, LightGBM, TabNet |
| Deep Learning | PyTorch / Autoencoder |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Synthetic Data Generation | CTGAN |
| Dataset | CICIDS2017 |
| Application | Python, Streamlit (where used) |
| Development | Jupyter Notebook, Google Colab |

## Dataset

This project uses the **CICIDS2017 dataset**, a publicly available network intrusion detection dataset developed by the Canadian Institute for Cybersecurity.

It contains network traffic records representing benign activity and different types of attacks.

Dataset source:

[Canadian Institute for Cybersecurity – CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)

The dataset is used for network traffic analysis, preprocessing, model training, and evaluation.

**Note:** The original and processed datasets are not included in this repository because of their size. Refer to the official dataset source to obtain the data.

## Machine Learning Approaches

The project explores multiple algorithms to study their suitability for network threat detection.

| Model | Approach |
|---|---|
| Random Forest | Supervised classification |
| LightGBM | Gradient boosting classification |
| TabNet | Deep learning for tabular data |
| Isolation Forest | Unsupervised anomaly detection |
| Autoencoder | Neural-network-based anomaly detection |
| CTGAN | Synthetic tabular data generation |

These models are explored for different experimental objectives. Their results are compared using evaluation outputs and visualizations.

## Project Structure

```text
AI-Threat-Detection-System/
│
├── README.md
├── .gitignore
│
├── AI-Threat_Ditection.ipynb
├── 01_Data_Loading_EDA.ipynb
├── 02_Preprocessing_Pipeline.ipynb
├── 03_Models.ipynb
├── 04_CTGAN.ipynb
├── 1.DATA_LOADING.ipynb
│
├── app.py
│
└── CICIDS2017/
    ├── fraud_detection_app.py
    ├── fraud_detection_notebook.ipynb
    ├── fraud_detection_real_kaggle.ipynb
    │
    ├── model_comparison.csv
    ├── model_comparison.png
    │
    ├── Autoencoder_cm.png
    ├── Autoencoder_results.png
    ├── Isolation_Forest_cm.png
    ├── Isolation_Forest_results.png
    ├── LightGBM_cm.png
    ├── LightGBM_results.png
    ├── Random_Forest_cm.png
    ├── Random_Forest_results.png
    ├── TabNet_results.png
    │
    ├── class_distribution.png
    ├── ctgan_before_after.png
    ├── ctgan_comparison.png
    ├── ctgan_validation.png
    ├── shap_importance.png
    └── smote_comparison.png
```

*Large datasets and processed training files are excluded from version control.*

## Project Workflow

The experiments follow a general machine learning workflow:

1. **Data Loading:** Load and inspect the network traffic dataset.
2. **Exploratory Data Analysis:** Examine feature distributions, class distributions, and data characteristics.
3. **Data Preprocessing:** Clean data, prepare features, and transform labels.
4. **Data Balancing:** Explore techniques such as SMOTE and CTGAN for addressing class imbalance.
5. **Model Development:** Train and evaluate different machine learning and deep learning approaches.
6. **Model Comparison:** Compare experimental outputs and evaluation visualizations.
7. **Application:** Use the Python application to interact with the implemented detection functionality.

## Results and Visualizations

The repository includes visualizations generated during model experimentation, including:

- Confusion matrices.
- Model performance comparisons.
- Class distribution analysis.
- Feature importance analysis.
- Synthetic data comparison and validation.
- SMOTE comparison.

See the `CICIDS2017/` directory for the generated visualizations and `model_comparison.csv` for recorded comparison results.

*Quantitative performance metrics should be added here after verifying the final evaluation results.*

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/hiral-parmar2995/AI-Threat-Detection-System.git
```

### 2. Navigate to the project

```bash
cd AI-Threat-Detection-System
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

Install the packages required by the notebooks and application:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

Install additional dependencies required by the specific models and application as needed.

### 5. Obtain the dataset

Download CICIDS2017 from the official source and place the required files in the expected project data directory.

### 6. Run the notebooks

```bash
jupyter notebook
```

Open the notebooks in the recommended workflow order, starting with data loading and exploratory analysis.

### 7. Run the application

The repository contains `app.py` and `CICIDS2017/fraud_detection_app.py`. Check their respective dependencies and execution requirements before launching:

```bash
python app.py
```

## Future Improvements

- Improve detection of previously unseen network attacks.
- Explore additional machine learning and deep learning architectures.
- Optimize model performance and inference time.
- Improve real-time network traffic monitoring capabilities.
- Add more detailed evaluation metrics and explainability.
- Enhance the application interface and deployment workflow.

## Disclaimer

This project is developed for educational, experimental, and research purposes. Its detection outputs should not be treated as a replacement for professional cybersecurity monitoring, incident response, or production-grade intrusion detection systems.

## Author

**Hiral Parmar**

MSc Information Technology Student | AI/ML & Software Development

- GitHub: [hiral-parmar-2995](https://github.com/hiral-parmar2995)
- LinkedIn: [Hiral Parmar](https://www.linkedin.com/in/hiral-parmar-1582453a2/)

---

If you find this project interesting, feel free to explore the notebooks, review the experiments, and connect with me.
