# 📚 Audible Book Recommendation System

An intelligent book recommendation system that uses machine learning and natural language processing to provide personalized book recommendations based on content similarity, clustering, and hybrid approaches.

## 🎯 Project Overview

This project builds a comprehensive book recommendation system using Audible catalog data. The system analyzes book descriptions, ratings, genres, and other features to provide intelligent recommendations through multiple approaches.

## 🚀 Features

- **Multiple Recommendation Methods**:
  - Content-Based Filtering using TF-IDF and cosine similarity
  - K-Means Clustering for book grouping
  - DBSCAN Clustering for density-based grouping
  - Hybrid approach combining all methods

- **Interactive Web Application**:
  - User-friendly Streamlit interface
  - Book search and recommendations
  - Genre-based filtering
  - Data insights and visualizations
  - Real-time recommendation generation

- **Comprehensive Analysis**:
  - Exploratory Data Analysis (EDA)
  - Natural Language Processing (NLP)
  - Topic modeling with LDA
  - Statistical analysis and visualizations

## 📊 Dataset Information

- **Total Books**: 6,368+ books
- **Authors**: 4,000+ unique authors
- **Genres**: 50+ different genres
- **Features**: Book name, author, rating, reviews, price, description, listening time, genres

## 🛠️ Technologies Used

- **Python 3.8+**
- **Pandas & NumPy**: Data manipulation
- **Scikit-learn**: Machine learning algorithms
- **NLTK**: Natural language processing
- **Streamlit**: Web application framework
- **Plotly**: Interactive visualizations
- **Surprise**: Recommendation system algorithms

## 📁 Project Structure

```
project_5/
├── Audible_Catlog.csv                           # Basic book dataset
├── Audible_Catlog_Advanced_Features.csv         # Advanced features dataset
├── Audible_Book_Recommendation_System.ipynb     # Main Jupyter notebook
├── streamlit_app.py                             # Streamlit web application
├── requirements.txt                             # Python dependencies
├── README.md                                    # Project documentation
├── processed_books.csv                          # Cleaned dataset (generated)
├── tfidf_vectorizer.pkl                         # TF-IDF model (generated)
├── scaler.pkl                                   # Scaler model (generated)
├── kmeans_model.pkl                             # K-Means model (generated)
├── dbscan_model.pkl                             # DBSCAN model (generated)
└── lda_model.pkl                                # LDA model (generated)
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone or download the project files**

2. **Install required packages**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Jupyter notebook** (optional, for analysis):
   ```bash
   jupyter notebook Audible_Book_Recommendation_System.ipynb
   ```

4. **Run the Streamlit application**:
   ```bash
   streamlit run streamlit_app.py
   ```

5. **Open your browser** to the provided local URL (usually `http://localhost:8501`)

## 📖 Usage

### Web Application

1. **Home Page**: View dataset statistics and top-rated books
2. **Book Recommendations**: 
   - Select a book from the dropdown
   - Choose recommendation method (Content-Based, K-Means, DBSCAN, or Hybrid)
   - Adjust number of recommendations
   - Get personalized recommendations
3. **Genre Analysis**: Explore books by genre with visualizations
4. **Data Insights**: View comprehensive data analysis and charts
5. **About**: Learn about the project and technologies used

### Jupyter Notebook

The notebook contains the complete analysis including:
- Data loading and exploration
- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- NLP feature extraction
- Clustering analysis
- Recommendation model development
- Model evaluation and testing

## 🔧 Technical Implementation

### Data Processing
- Merged two datasets based on book name and author
- Handled missing values and duplicates
- Extracted and cleaned genre information
- Processed listening time data
- Standardized data formats

### NLP Processing
- Text preprocessing (tokenization, lemmatization, stopword removal)
- TF-IDF vectorization for content similarity
- Topic modeling using Latent Dirichlet Allocation (LDA)
- Feature extraction from book descriptions

### Machine Learning Models
- **K-Means Clustering**: Groups books based on combined numerical and text features
- **DBSCAN Clustering**: Density-based clustering for book grouping
- **Content-Based Filtering**: Uses TF-IDF similarity for recommendations
- **Hybrid Approach**: Combines multiple methods with weighted scoring

### Recommendation Algorithms
1. **Content-Based**: Analyzes book descriptions and finds similar content
2. **Clustering-Based**: Recommends books from the same cluster
3. **Hybrid**: Combines content similarity and clustering with weighted scores

## 📈 Key Insights

- **Most Popular Genre**: Personal Success
- **Average Rating**: 4.2/5 stars
- **Price Range**: $0 - $18,290
- **Review Distribution**: Highly skewed with most books having few reviews
- **Genre Distribution**: Personal development and business books dominate

## 🎯 Business Applications

- **Personalized Reading Experience**: Help readers discover books tailored to their preferences
- **Library Management**: Improve book borrowing and collection management
- **Publisher Insights**: Provide data-driven insights about popular genres and trends
- **Reader Engagement**: Increase engagement through intelligent recommendations

## 📊 Model Performance

The recommendation system provides:
- **Content-Based**: High precision for similar content
- **Clustering-Based**: Good diversity in recommendations
- **Hybrid**: Balanced approach combining accuracy and diversity
- **Genre-Based**: Effective filtering by user preferences

## 🔮 Future Enhancements

- User rating integration for collaborative filtering
- Real-time recommendation updates
- Advanced NLP techniques (BERT, Word2Vec)
- A/B testing for recommendation effectiveness
- Mobile application development
- Integration with external book APIs

## 📝 License

This project is for educational and demonstration purposes.

## 👥 Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## 📞 Contact

For questions or suggestions about this project, please open an issue in the repository.

---

**Note**: This project demonstrates a complete machine learning pipeline from data preprocessing to deployment, showcasing skills in Python, data science, machine learning, NLP, and web development.
