# 🎮 League of Legends Match Predictor

A machine learning project that predicts the outcome of League of Legends matches using logistic regression implemented in PyTorch. The model analyzes in-game statistics to determine whether the blue team or red team will win.

## 📋 Project Overview

This project implements a binary classification model to predict match winners in League of Legends. Using various in-game features (kills, deaths, assists, gold, objectives, etc.), the model achieves approximately **72-75% accuracy** in predicting match outcomes.

### Key Features:
- **Data Preprocessing**: Handles missing values, encodes categorical variables, and scales features
- **PyTorch Implementation**: Custom logistic regression model with sigmoid activation
- **Optimization Techniques**: SGD, Adam optimizer, mini-batch training, weight decay
- **Hyperparameter Tuning**: Systematic search for optimal learning rates and batch sizes
- **Model Evaluation**: Confusion matrices, ROC curves, precision, recall, and F1-score
- **Feature Importance Analysis**: Identifies which statistics most influence match outcomes

## 🚀 Getting Started

### Prerequisites

Make sure you have the following installed:

```bash
python >= 3.8
pip >= 21.0
```

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/sher/lol-match-predictor.git
cd lol-match-predictor
```

2. **Install required packages**
```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install pandas numpy torch scikit-learn matplotlib seaborn jupyter
```

3. **Download the dataset**
   - Place your League of Legends dataset in the project folder
   - Expected filename: `league_of_legends_data_large.csv`
   - (Adjust the filename in the notebook if yours is different)

4. **Launch Jupyter Notebook**
```bash
jupyter notebook
```

5. **Open and run** `Final_Project_League_of_Legends_Predictor.ipynb`

## 📊 Dataset

The dataset contains match statistics from League of Legends games with the following features:

| Feature Category | Examples |
|-----------------|----------|
| **Team Stats** | blueWins (target), blueFirstBlood, redFirstBlood |
| **Combat** | blueKills, blueDeaths, blueAssists, redKills, redDeaths, redAssists |
| **Objectives** | blueDragons, blueHeralds, blueTowersDestroyed, redDragons, redHeralds, redTowersDestroyed |
| **Economy** | blueTotalGold, redTotalGold |
| **Experience** | blueAvgLevel, blueTotalExperience, redAvgLevel, redTotalExperience |
| **Minions** | blueTotalMinionsKilled, blueJungleMinionsKilled, redTotalMinionsKilled, redJungleMinionsKilled |
| **Vision** | blueWardsPlaced, blueWardsDestroyed, redWardsPlaced, redWardsDestroyed |

## 🏗️ Project Structure

```
lol-match-predictor/
│
├── Final_Project_League_of_Legends_Predictor.ipynb   # Main Jupyter notebook
├── requirements.txt                                    # Python dependencies
├── README.md                                           # Project documentation
├── league_of_legends_data_large.csv                    # Dataset (not included in repo)
│
└── saved_models/                                       # Saved model files (created after running)
    ├── lol_predictor_model.pth                         # Trained PyTorch model
    ├── scaler.pkl                                       # Fitted StandardScaler
    └── feature_names.pkl                                # Feature names for reference
```

## 🔧 Model Architecture

```python
class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim):
        super(LogisticRegressionModel, self).__init__()
        self.linear = nn.Linear(input_dim, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        return self.sigmoid(self.linear(x))
```

## 📈 Results

After hyperparameter tuning and optimization, the model achieves:

| Metric | Value |
|--------|-------|
| **Test Accuracy** | ~72-75% |
| **AUC-ROC** | ~0.80 |
| **Precision** | ~0.72 |
| **Recall** | ~0.72 |
| **F1-Score** | ~0.72 |

### Top 5 Most Important Features:
1. **Total Gold** (both teams)
2. **Towers Destroyed**
3. **Kills**
4. **Dragons**
5. **Total Experience**

## 🎯 Key Findings

1. **Economic advantage** (total gold) is the strongest predictor of victory
2. **Objective control** (towers, dragons) significantly impacts win probability
3. **Blue team** has a slight advantage (approximately 50.5% win rate in the dataset)
4. **Adam optimizer** with learning rate 0.001 performs better than SGD
5. **Batch size of 32** provides the best balance of speed and accuracy

## 🛠️ Usage Example

```python
# Load the trained model
checkpoint = torch.load('saved_models/lol_predictor_model.pth')
model = LogisticRegressionModel(checkpoint['input_dim'])
model.load_state_dict(checkpoint['model_state_dict'])

# Make predictions on new data
with torch.no_grad():
    predictions = model(new_data_tensor)
    predicted_classes = (predictions >= 0.5).float()
```

## 📦 Dependencies

Create a `requirements.txt` file with:

```
pandas>=1.3.0
numpy>=1.21.0
torch>=1.9.0
scikit-learn>=0.24.0
matplotlib>=3.4.0
seaborn>=0.11.0
jupyter>=1.0.0
```

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Riot Games for creating League of Legends
- PyTorch team for the excellent deep learning framework
- Scikit-learn community for providing evaluation metrics
- Coursera for the project assignment structure

## 📧 Contact

**Sher** - [sher@email.com](mailto:sher@email.com)

Project Link: [https://github.com/sher/lol-match-predictor](https://github.com/sher/lol-match-predictor)

---

## ⭐ Show your support

Give a ⭐ if you found this project helpful!

---

**Note**: This project is for educational purposes and uses game statistics to demonstrate machine learning concepts.
