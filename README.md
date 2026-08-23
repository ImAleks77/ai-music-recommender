# ai-music-recommender

# 🎵 AI Music Recommender

An AI-powered music recommendation system developed in Python that generates personalized song recommendations based on the user's musical preferences.

The application combines machine learning, similarity analysis, and music feature matching to analyze selected songs and recommend tracks with similar characteristics.

**Application Interface & Recommendations**

<img width="974" height="502" alt="image" src="https://github.com/user-attachments/assets/1ee35f92-ae85-4979-95c1-81f784ed2681" />

**PCA Music Space Map (AI Taste Visualization)**

<img width="974" height="820" alt="image" src="https://github.com/user-attachments/assets/2a1fa339-a89f-4b0a-85f2-77dfd08d89a8" />


## About the Project

AI Music Recommender is a desktop application designed to explore how machine learning can be applied to personalized music recommendation.

Users can select songs they like from a music library, and the system analyzes their preferences based on several characteristics, including:

- Genre
- Energy
- Danceability
- Tempo (BPM)
- Valence (musical mood)

Based on these preferences, the application creates a user taste profile and generates a list of recommended songs.

The application also provides a visual representation of the user's musical preferences using Principal Component Analysis (PCA).

## Recommendation System

The recommendation process combines several approaches to produce a final recommendation score.

### Machine Learning

The project uses an `MLPClassifier` from Scikit-learn with:

- ReLU activation
- Adam optimizer
- Two hidden layers `(64, 32)`
- Feature-based classification

The model is trained dynamically based on the songs selected by the user.

### Similarity Analysis

The system also calculates similarity between songs and the user's taste profile using:

- Cosine similarity
- Nearest Neighbors
- Feature distance
- Genre affinity
- Musical feature similarity

These signals are combined into a final recommendation score.

### Feature Processing

Before training and recommendation, the data is processed using:

- `OneHotEncoder` for categorical genre features
- `StandardScaler` for numerical features
- Feature normalization
- User profile averaging

## Dataset

The project uses the **Spotify - All Time Top 2000s Mega Dataset**, containing information about popular songs and their musical characteristics.

Dataset source:

[Kaggle – Spotify - All Time Top 2000s Mega Dataset](https://www.kaggle.com/datasets/iamsumat/spotify-top-2000s-mega-dataset)

The dataset is published under the **CC0: Public Domain** license.

## Application Features

- Browse a music library
- Search for songs and artists
- Select songs you like
- Randomly select tracks
- Generate personalized recommendations
- Display recommendation similarity scores
- Visualize the user's musical taste with PCA
- Open songs through YouTube search
- View selected tracks
- Display reasons behind recommendations

## Technologies

- **Python**
- **Tkinter** — graphical user interface
- **NumPy** — numerical computations
- **Pandas** — data processing
- **Scikit-learn** — machine learning
- **Matplotlib** — data visualization

### Machine Learning Techniques

- Multi-Layer Perceptron (MLP)
- Nearest Neighbors
- Cosine Similarity
- Principal Component Analysis (PCA)
- One-Hot Encoding
- Feature Scaling

## How to Run

1. **Clone the repository or download the project files.**
2. **Install the required dependencies:**
   Make sure you have Python installed, then run the following command in your terminal:
   ```bash
   pip install numpy pandas scikit-learn matplotlib
   ```
3. **Ensure data files are in place:**
   Make sure `app.py` and `Spotify-2000.csv` are located in the same directory.
4. **Launch the application:**
   Run the following command:
   ```bash
   python app.py
   ```
