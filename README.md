# Movie Review Matrix Factorization Analysis

A deep learning project for predicting movie ratings using matrix factorization with Keras/TensorFlow.

## Overview

This project builds a matrix factorization model using Keras to predict user ratings for movies based on UserID and MovieID. It demonstrates data preprocessing, model construction with embeddings, training, and evaluation using Mean Absolute Error (MAE). The model uses dot product of user and movie embeddings to predict ratings.

## Dataset

The dataset is `movieRating.csv` located in the `data/` directory.

The dataset includes approximately 900,000 records with the following fields:

- `TrainDataID`: Unique row identifier (not used as a feature)
- `UserID`: Integer identifier for users (range ~1-6040)
- `MovieID`: Integer identifier for movies (range ~1-3952)
- `Rating`: Integer rating from 1 to 5

The data is sorted by UserID, so shuffling is necessary before splitting.

## Features

- Data loading and exploration
- Data cleaning and preprocessing
- Random shuffling and 80/20 train/test split
- Mapping UserID and MovieID to continuous indices for embeddings
- Building a Keras matrix factorization model with embeddings and dot product
- Model training with validation
- Evaluation on test set using MAE
- Optional error analysis and visualization

## Installation

### Prerequisites

- Python 3.10 or higher
- uv (for dependency management)

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/whats2000/Movie-Review-Matrix-Factorization-Analysis.git
   cd Movie-Review-Matrix-Factorization-Analysis
   ```

2. Install dependencies using uv:
   ```bash
   uv sync
   ```

3. Activate the virtual environment:
   ```bash
   uv run python --version
   ```

## Usage

### Running the Notebook

1. Launch Jupyter Notebook:
   ```bash
   uv run jupyter notebook
   ```

2. Open `analysis.ipynb` and run the cells sequentially.

### Key Steps in the Notebook

1. **Load Data**: Import and explore the movieRating.csv dataset
2. **Preprocess Data**: Clean data, shuffle, and split into train/test sets
3. **Map IDs**: Convert UserID and MovieID to continuous indices
4. **Build Model**: Create Keras model with user and movie embeddings
5. **Train Model**: Train the model and monitor MAE
6. **Evaluate**: Calculate MAE on test set
7. **Analyze**: Optional error analysis and visualization

### Direct Execution

You can also run the notebook cells directly using nbconvert:

```bash
uv run jupyter nbconvert --to notebook --execute analysis.ipynb
```

## Dependencies

- `ipykernel`: Jupyter kernel for Python
- `matplotlib`: Plotting and visualization
- `notebook`: Jupyter Notebook
- `numpy`: Numerical computing
- `pandas`: Data manipulation and analysis
- `scikit-learn`: Machine learning library for data splitting and MAE calculation
- `tensorflow[and-cuda]`: Deep learning framework for matrix factorization model

## Model Performance

The project evaluates the matrix factorization model on the test set using Mean Absolute Error (MAE). The goal is to achieve a low MAE, indicating accurate rating predictions.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- The open-source community for the deep learning libraries used
