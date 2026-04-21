# GTE-Fuse: Multimodal Graph-Temporal-Economic Fusion for EV Charging Demand Forecasting

---

## 📌 Overview

This repository implements **GTE-Fuse**, a multimodal graph-temporal-economic fusion framework for electric vehicle (EV) charging demand forecasting in smart cities.

The model jointly captures:
- Spatial dependencies among charging zones
- Temporal dynamics of EV usage
- Economic signals such as electricity pricing

---

## 🧠 Abstract

Accurate electric vehicle (EV) charging demand forecasting in smart cities requires jointly modeling spatial infrastructure layouts, temporal usage dynamics, and electricity pricing signals—three heterogeneous modalities that existing methods treat independently or as static inputs. We propose GTE-Fuse, a multimodal forecasting framework that addresses this gap through three key components:

(1) topology-conditioned semantic graph attention that captures behavioral similarity beyond geographic proximity;  
(2) dilated causal temporal convolutions with price-aware modulation to preserve temporal consistency;  
(3) graph-guided price elasticity gating to model zone-specific sensitivity to electricity price changes.

A bidirectional cross-modal calibration module and a pricing-regime-adaptive prediction head further enhance multimodal interaction and adaptability.

We evaluate GTE-Fuse on a large-scale real-world dataset containing 18,061 charging piles across 247 traffic zones in Shenzhen. The model consistently outperforms 14 competitive baselines across all forecasting horizons, achieving up to 28.7% reduction in MAE. Extensive ablation studies and visualization results confirm the effectiveness and interpretability of the proposed framework.

---

## ⚙️ Environment Requirements

### Python version
- Python 3.9

### Dependencies


numpy==1.24.1
pandas
scikit-learn==1.3.2
matplotlib
seaborn
tqdm
geopy


### PyTorch environment


torch==2.8.0 (CUDA 12.8)
torchaudio==2.0.2
torchvision==0.15.2


---

## 📊 Dataset

We use a real-world spatio-temporal EV charging dataset from Shenzhen, China.

### Dataset statistics:
- 18,061 charging piles
- 247 traffic zones
- 5-minute resolution
- 30 days of data
- 1,006 spatial edges

### Data features:
- Charging occupancy
- Charging duration
- Charging volume
- Electricity price
- Spatial adjacency graph

---

## 📚 Dataset References

If you use this dataset, please cite the following works:

Qu, H., Kuang, H., Li, J., & You, L. (2023).  
A physics-informed and attention-based graph learning approach for regional electric vehicle charging demand prediction.  
IEEE Transactions on Intelligent Transportation Systems.

Kuang, H. et al. (2024).  
Unravelling the effect of electricity price on electric vehicle charging behavior: A case study in Shenzhen, China.  
Sustainable Cities and Society.

Qu, H. et al. (2024).  
ChatEV: Predicting electric vehicle charging demand as natural language processing.  
Transportation Research Part D: Transport and Environment.

---

## 🚀 Installation

Install dependencies:


pip install -r requirements.txt


---

## 🏃 Training

Run the model:


python main.py


---

## 📈 Results

GTE-Fuse achieves state-of-the-art performance on EV charging demand forecasting tasks:

- Up to 28.7% MAE reduction
- Strong performance across multiple forecasting horizons
- Robust under spatial and pricing variations

---

## 📂 Project Structure


GTE-Fuse/
│
├── datasets/ # EV charging dataset
├── models.py # model architecture
├── main.py # training script
├── utils.py # utility functions
├── plot.py # visualization
└── requirements.txt


---

## 📜 License

This project is for academic research purposes only.

---

## 👨‍🔬 Author

Xiaoping Wang  
Heilongjiang University, China
