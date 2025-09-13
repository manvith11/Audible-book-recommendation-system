import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import LatentDirichletAllocation
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="Audible Book Recommendation System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2e8b57;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        color: #333333;
    }
    .metric-card h3 {
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .metric-card p {
        color: #333333;
        margin: 0.25rem 0;
    }
    .recommendation-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        color: #333333;
    }
    .recommendation-card h4 {
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .recommendation-card p {
        color: #333333;
        margin: 0.25rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Load data and models
@st.cache_data
def load_data():
    """Load the processed data and models"""
    try:
        # Load processed data
        df = pd.read_csv('processed_books.csv')
        
        # Clean the data - fill NaN values in critical columns
        df['Processed_Description'] = df['Processed_Description'].fillna('')
        df['Author'] = df['Author'].fillna('Unknown')
        df['Primary_Genre'] = df['Primary_Genre'].fillna('Unknown')
        df['Rating'] = df['Rating'].fillna(0.0)
        df['Price'] = df['Price'].fillna(0.0)
        df['Number of Reviews'] = df['Number of Reviews'].fillna(0.0)
        
        # Load models
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            tfidf_vectorizer = pickle.load(f)
        
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        with open('kmeans_model.pkl', 'rb') as f:
            kmeans_model = pickle.load(f)
        
        with open('dbscan_model.pkl', 'rb') as f:
            dbscan_model = pickle.load(f)
        
        with open('lda_model.pkl', 'rb') as f:
            lda_model = pickle.load(f)
        
        return df, tfidf_vectorizer, scaler, kmeans_model, dbscan_model, lda_model
    except FileNotFoundError as e:
        st.error(f"Required files not found: {e}")
        st.error("Please run the Jupyter notebook first to generate the required files.")
        return None, None, None, None, None, None

# Recommendation classes
class ContentBasedRecommender:
    def __init__(self, df, tfidf_vectorizer):
        self.df = df
        self.tfidf_vectorizer = tfidf_vectorizer
        # Transform the processed descriptions (NaN values already handled in load_data)
        self.tfidf_matrix = tfidf_vectorizer.transform(df['Processed_Description'])
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)
    
    def get_recommendations(self, book_name, n_recommendations=5):
        try:
            book_idx = self.df[self.df['Book Name'] == book_name].index[0]
            similarity_scores = list(enumerate(self.similarity_matrix[book_idx]))
            similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
            top_recommendations = similarity_scores[1:n_recommendations+1]
            
            recommendations = []
            for idx, score in top_recommendations:
                book_info = self.df.iloc[idx]
                recommendations.append({
                    'Book Name': book_info['Book Name'],
                    'Author': book_info['Author'],
                    'Rating': book_info['Rating'],
                    'Price': book_info['Price'],
                    'Similarity Score': score
                })
            return recommendations
        except IndexError:
            return f"Book '{book_name}' not found in the dataset"

class ClusteringBasedRecommender:
    def __init__(self, df, cluster_labels, cluster_type='KMeans'):
        self.df = df
        self.cluster_labels = cluster_labels
        self.cluster_type = cluster_type
        self.cluster_column = f'{cluster_type}_Cluster'
    
    # ... existing code ...
    def get_recommendations(self, book_name, n_recommendations=5):
        try:
            book_info = self.df[self.df['Book Name'] == book_name].iloc[0]
            book_cluster = book_info[self.cluster_column]
            cluster_books = self.df[self.df[self.cluster_column] == book_cluster]
            cluster_books = cluster_books[cluster_books['Book Name'] != book_name]
            top_books = cluster_books.nlargest(n_recommendations, ['Rating', 'Number of Reviews'])
            
            recommendations = []
            for _, book in top_books.iterrows():
                recommendations.append({
                    'Book Name': book['Book Name'],
                    'Author': book['Author'],
                    'Rating': book['Rating'],
                    'Price': book['Price'],
                    'Cluster': book_cluster
                })
            return recommendations
        except IndexError:
            return f"Book '{book_name}' not found in the dataset"
# ... existing code ...

class HybridRecommender:
    def __init__(self, content_recommender, kmeans_recommender, dbscan_recommender):
        self.content_recommender = content_recommender
        self.kmeans_recommender = kmeans_recommender
        self.dbscan_recommender = dbscan_recommender
    
    def get_hybrid_recommendations(self, book_name, n_recommendations=5, weights=[0.4, 0.3, 0.3]):
        content_recs = self.content_recommender.get_recommendations(book_name, n_recommendations*2)
        kmeans_recs = self.kmeans_recommender.get_recommendations(book_name, n_recommendations*2)
        dbscan_recs = self.dbscan_recommender.get_recommendations(book_name, n_recommendations*2)
        
        if isinstance(content_recs, str) or isinstance(kmeans_recs, str) or isinstance(dbscan_recs, str):
            return "Error: Could not generate recommendations for this book"
        
        book_scores = {}
        
        for rec in content_recs:
            book_name_rec = rec['Book Name']
            if book_name_rec not in book_scores:
                book_scores[book_name_rec] = {'score': 0, 'details': rec}
            book_scores[book_name_rec]['score'] += weights[0] * rec['Similarity Score']
        
        for rec in kmeans_recs:
            book_name_rec = rec['Book Name']
            if book_name_rec not in book_scores:
                book_scores[book_name_rec] = {'score': 0, 'details': rec}
            book_scores[book_name_rec]['score'] += weights[1] * (rec['Rating'] / 5.0)
        
        for rec in dbscan_recs:
            book_name_rec = rec['Book Name']
            if book_name_rec not in book_scores:
                book_scores[book_name_rec] = {'score': 0, 'details': rec}
            book_scores[book_name_rec]['score'] += weights[2] * (rec['Rating'] / 5.0)
        
        sorted_books = sorted(book_scores.items(), key=lambda x: x[1]['score'], reverse=True)
        
        recommendations = []
        for book_name_rec, data in sorted_books[:n_recommendations]:
            rec = data['details'].copy()
            rec['Hybrid Score'] = data['score']
            recommendations.append(rec)
        
        return recommendations

# Main app
def main():
    st.markdown('<h1 class="main-header">📚 Audible Book Recommendation System</h1>', unsafe_allow_html=True)
    
    # Load data
    df, tfidf_vectorizer, scaler, kmeans_model, dbscan_model, lda_model = load_data()
    
    if df is None:
        st.stop()
    
    # Initialize recommenders
    content_recommender = ContentBasedRecommender(df, tfidf_vectorizer)
    kmeans_recommender = ClusteringBasedRecommender(df, df['KMeans_Cluster'], 'KMeans')
    dbscan_recommender = ClusteringBasedRecommender(df, df['DBSCAN_Cluster'], 'DBSCAN')
    hybrid_recommender = HybridRecommender(content_recommender, kmeans_recommender, dbscan_recommender)
    
    # Sidebar
    st.sidebar.title("🔍 Navigation")
    page = st.sidebar.selectbox("Choose a page", [
        "Home", "Book Recommendations", "Genre Analysis", "Data Insights", "About"
    ])
    
    if page == "Home":
        st.markdown('<h2 class="sub-header">Welcome to the Audible Book Recommendation System!</h2>', unsafe_allow_html=True)
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Books", f"{len(df):,}")
        
        with col2:
            st.metric("Average Rating", f"{df['Rating'].mean():.2f}")
        
        with col3:
            st.metric("Total Authors", f"{df['Author'].nunique():,}")
        
        with col4:
            st.metric("Genres", f"{df['Primary_Genre'].nunique()}")
        
        # Top books
        st.markdown('<h3 class="sub-header">Top Rated Books</h3>', unsafe_allow_html=True)
        top_books = df.nlargest(10, ['Rating', 'Number of Reviews'])
        
        for i, (_, book) in enumerate(top_books.iterrows(), 1):
            with st.container():
                st.markdown(f"""
                <div class="recommendation-card">
                    <h4>{i}. {book['Book Name']}</h4>
                    <p><strong>Author:</strong> {book['Author']} | <strong>Rating:</strong> {book['Rating']} ⭐ | <strong>Reviews:</strong> {book['Number of Reviews']:,.0f}</p>
                    <p><strong>Price:</strong> ${book['Price']:.2f} | <strong>Genre:</strong> {book['Primary_Genre']}</p>
                </div>
                """, unsafe_allow_html=True)
    
    elif page == "Book Recommendations":
        st.markdown('<h2 class="sub-header">📖 Get Book Recommendations</h2>', unsafe_allow_html=True)
        
        # Book search
        book_name = st.selectbox(
            "Select a book to get recommendations:",
            df['Book Name'].tolist(),
            index=0
        )
        
        if book_name:
            # Display selected book info
            book_info = df[df['Book Name'] == book_name].iloc[0]
            st.markdown(f"""
            <div class="metric-card">
                <h3>Selected Book: {book_info['Book Name']}</h3>
                <p><strong>Author:</strong> {book_info['Author']}</p>
                <p><strong>Rating:</strong> {book_info['Rating']} ⭐ ({book_info['Number of Reviews']:,.0f} reviews)</p>
                <p><strong>Price:</strong> ${book_info['Price']:.2f}</p>
                <p><strong>Genre:</strong> {book_info['Primary_Genre']}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Recommendation methods
            method = st.radio(
                "Choose recommendation method:",
                ["Content-Based", "K-Means Clustering", "DBSCAN Clustering", "Hybrid"]
            )
            
            n_recommendations = st.slider("Number of recommendations:", 1, 10, 5)
            
            if st.button("Get Recommendations"):
                with st.spinner("Generating recommendations..."):
                    if method == "Content-Based":
                        recommendations = content_recommender.get_recommendations(book_name, n_recommendations)
                    elif method == "K-Means Clustering":
                        recommendations = kmeans_recommender.get_recommendations(book_name, n_recommendations)
                    elif method == "DBSCAN Clustering":
                        recommendations = dbscan_recommender.get_recommendations(book_name, n_recommendations)
                    else:  # Hybrid
                        recommendations = hybrid_recommender.get_hybrid_recommendations(book_name, n_recommendations)
                    
                    if isinstance(recommendations, list):
                        st.markdown(f'<h3 class="sub-header">Recommendations using {method}:</h3>', unsafe_allow_html=True)
                        for i, rec in enumerate(recommendations, 1):
                            with st.container():
                                st.markdown(f"""
                                <div class="recommendation-card">
                                    <h4>{i}. {rec['Book Name']}</h4>
                                    <p><strong>Author:</strong> {rec['Author']} | <strong>Rating:</strong> {rec['Rating']} ⭐ | <strong>Price:</strong> ${rec['Price']:.2f}</p>
                                    {f"<p><strong>Similarity Score:</strong> {rec.get('Similarity Score', 0):.3f}</p>" if 'Similarity Score' in rec else ""}
                                    {f"<p><strong>Cluster:</strong> {rec.get('Cluster', 'N/A')}</p>" if 'Cluster' in rec else ""}
                                    {f"<p><strong>Hybrid Score:</strong> {rec.get('Hybrid Score', 0):.3f}</p>" if 'Hybrid Score' in rec else ""}
                                </div>
                                """, unsafe_allow_html=True)
                    else:
                        st.error(recommendations)
    
    elif page == "Genre Analysis":
        st.markdown('<h2 class="sub-header">📊 Genre Analysis</h2>', unsafe_allow_html=True)
        
        # Genre distribution
        genre_counts = df['Primary_Genre'].value_counts().head(20)
        
        fig = px.bar(
            x=genre_counts.values,
            y=genre_counts.index,
            orientation='h',
            title="Top 20 Genres by Book Count",
            labels={'x': 'Number of Books', 'y': 'Genre'}
        )
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
        
        # Genre-based recommendations
        st.markdown('<h3 class="sub-header">Get Recommendations by Genre</h3>', unsafe_allow_html=True)
        
        selected_genre = st.selectbox(
            "Select a genre:",
            df['Primary_Genre'].unique(),
            index=0
        )
        
        if selected_genre:
            genre_books = df[df['Primary_Genre'] == selected_genre].nlargest(10, ['Rating', 'Number of Reviews'])
            
            st.markdown(f'<h4>Top 10 books in {selected_genre}:</h4>', unsafe_allow_html=True)
            for i, (_, book) in enumerate(genre_books.iterrows(), 1):
                with st.container():
                    st.markdown(f"""
                    <div class="recommendation-card">
                        <h4>{i}. {book['Book Name']}</h4>
                        <p><strong>Author:</strong> {book['Author']} | <strong>Rating:</strong> {book['Rating']} ⭐ | <strong>Reviews:</strong> {book['Number of Reviews']:,.0f}</p>
                        <p><strong>Price:</strong> ${book['Price']:.2f}</p>
                    </div>
                    """, unsafe_allow_html=True)
    
    elif page == "Data Insights":
        st.markdown('<h2 class="sub-header">📈 Data Insights</h2>', unsafe_allow_html=True)
        
        # Rating distribution
        fig = px.histogram(df, x='Rating', nbins=20, title='Distribution of Book Ratings')
        st.plotly_chart(fig, use_container_width=True)
        
        # Price vs Rating
        fig = px.scatter(
            df[df['Price'] < 200],  # Filter out extreme prices for better visualization
            x='Price',
            y='Rating',
            size='Number of Reviews',
            hover_data=['Book Name', 'Author'],
            title='Price vs Rating (Size = Number of Reviews)'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Top authors
        author_counts = df['Author'].value_counts().head(15)
        fig = px.bar(
            x=author_counts.values,
            y=author_counts.index,
            orientation='h',
            title="Top 15 Authors by Number of Books"
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    elif page == "About":
        st.markdown('<h2 class="sub-header">About This Application</h2>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="metric-card">
            <h3>🎯 Project Overview</h3>
            <p>This is an intelligent book recommendation system built using machine learning and natural language processing techniques. The system analyzes book descriptions, ratings, and other features to provide personalized recommendations.</p>
            
            <h3>🔧 Technologies Used</h3>
            <ul>
                <li><strong>Python:</strong> Core programming language</li>
                <li><strong>Pandas & NumPy:</strong> Data manipulation and analysis</li>
                <li><strong>Scikit-learn:</strong> Machine learning algorithms</li>
                <li><strong>NLTK:</strong> Natural language processing</li>
                <li><strong>Streamlit:</strong> Web application framework</li>
                <li><strong>Plotly:</strong> Interactive visualizations</li>
            </ul>
            
            <h3>🤖 Recommendation Methods</h3>
            <ul>
                <li><strong>Content-Based Filtering:</strong> Uses TF-IDF vectors and cosine similarity</li>
                <li><strong>K-Means Clustering:</strong> Groups similar books based on features</li>
                <li><strong>DBSCAN Clustering:</strong> Density-based clustering for book grouping</li>
                <li><strong>Hybrid Approach:</strong> Combines multiple methods for better recommendations</li>
            </ul>
            
            <h3>📊 Dataset Information</h3>
            <ul>
                <li><strong>Total Books:</strong> {:,}</li>
                <li><strong>Total Authors:</strong> {:,}</li>
                <li><strong>Genres:</strong> {}</li>
                <li><strong>Average Rating:</strong> {:.2f}</li>
            </ul>
        </div>
        """.format(
            len(df),
            df['Author'].nunique(),
            df['Primary_Genre'].nunique(),
            df['Rating'].mean()
        ), unsafe_allow_html=True)

if __name__ == "__main__":
    main()
