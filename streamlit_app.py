import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import ast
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
        "Home", "Book Recommendations", "Genre Analysis", "Data Insights", "Project Questions", "About"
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
    
    elif page == "Project Questions":
        st.markdown('<h2 class="sub-header">📋 Project Questions & Answers</h2>', unsafe_allow_html=True)
        
        # Questions organized by difficulty level
        st.markdown("### Easy Level Questions")
        
        # Question 1: Most popular genres
        with st.expander("1. What are the most popular genres in the dataset?"):
            all_genres = []
            for genres_list in df['Genres']:
                if pd.notna(genres_list) and genres_list != 'Unknown':
                    try:
                        genres = ast.literal_eval(genres_list)
                        if isinstance(genres, list):
                            all_genres.extend(genres)
                    except:
                        continue
            
            genre_counts = pd.Series(all_genres).value_counts().head(10)
            
            st.write("**Top 10 Most Popular Genres:**")
            for i, (genre, count) in enumerate(genre_counts.items(), 1):
                st.write(f"{i}. **{genre}** - {count} books")
            
            # Visualization
            fig = px.bar(x=genre_counts.values, y=genre_counts.index, orientation='h',
                        title="Top 10 Most Popular Genres", labels={'x': 'Number of Books', 'y': 'Genre'})
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Question 2: Highest-rated authors
        with st.expander("2. Which authors have the highest-rated books?"):
            author_stats = df.groupby('Author').agg({
                'Rating': ['mean', 'count'],
                'Number of Reviews': 'sum'
            }).round(2)
            author_stats.columns = ['Avg_Rating', 'Book_Count', 'Total_Reviews']
            author_stats = author_stats[author_stats['Book_Count'] >= 3].sort_values('Avg_Rating', ascending=False)
            
            st.write("**Top 10 Authors with Highest Average Ratings (3+ books):**")
            for i, (author, stats) in enumerate(author_stats.head(10).iterrows(), 1):
                st.write(f"{i}. **{author}** - Avg Rating: {stats['Avg_Rating']:.2f} | Books: {stats['Book_Count']:.0f}")
            
            # Visualization
            top_authors = author_stats.head(10)
            fig = px.bar(x=top_authors['Avg_Rating'], y=[author[:20] + '...' if len(author) > 20 else author for author in top_authors.index],
                        orientation='h', title='Top 10 Authors by Average Rating',
                        labels={'x': 'Average Rating', 'y': 'Author'})
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Question 3: Rating distribution
        with st.expander("3. What is the average rating distribution across books?"):
            rating_stats = df['Rating'].describe()
            st.write("**Rating Distribution Statistics:**")
            st.write(f"- Mean Rating: {rating_stats['mean']:.2f}")
            st.write(f"- Median Rating: {rating_stats['50%']:.2f}")
            st.write(f"- Standard Deviation: {rating_stats['std']:.2f}")
            st.write(f"- Min Rating: {rating_stats['min']:.2f}")
            st.write(f"- Max Rating: {rating_stats['max']:.2f}")
            
            # Rating distribution visualization
            fig = px.histogram(df, x='Rating', nbins=20, title='Distribution of Book Ratings')
            st.plotly_chart(fig, use_container_width=True)
        
        # Question 4: Publication trends
        with st.expander("4. Are there trends in publication years for popular books?"):
            st.write("**Analysis by Listening Time (Book Length):**")
            listening_analysis = df.groupby(pd.cut(df['Listening_Time_Minutes'], bins=5))['Rating'].agg(['mean', 'count']).round(2)
            listening_analysis.columns = ['Avg_Rating', 'Book_Count']
            
            for time_range, stats in listening_analysis.iterrows():
                st.write(f"- {time_range}: Avg Rating {stats['Avg_Rating']:.2f} | Books: {stats['Book_Count']:.0f}")
            
            # Visualization
            fig = px.scatter(df, x='Listening_Time_Minutes', y='Rating', 
                           title='Rating vs Listening Time', labels={'Listening_Time_Minutes': 'Listening Time (Minutes)'})
            st.plotly_chart(fig, use_container_width=True)
        
        # Question 5: Rating vs Review counts
        with st.expander("5. How do ratings vary between books with different review counts?"):
            df['Review_Category'] = pd.cut(df['Number of Reviews'], 
                                         bins=[0, 10, 100, 1000, 10000, float('inf')], 
                                         labels=['Very Low (0-10)', 'Low (10-100)', 'Medium (100-1K)', 'High (1K-10K)', 'Very High (10K+)'])
            
            review_analysis = df.groupby('Review_Category')['Rating'].agg(['mean', 'median', 'std', 'count']).round(2)
            
            st.write("**Rating Analysis by Review Count Categories:**")
            st.dataframe(review_analysis)
            
            # Visualization
            fig = px.box(df, x='Review_Category', y='Rating', title='Rating Distribution by Review Count Categories')
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("### Medium Level Questions")
        
        # Question 6: Clustering analysis
        with st.expander("6. Which books are frequently clustered together based on descriptions?"):
            kmeans_analysis = df.groupby('KMeans_Cluster').agg({
                'Book Name': 'count',
                'Rating': 'mean',
                'Primary_Genre': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown'
            }).round(2)
            kmeans_analysis.columns = ['Book_Count', 'Avg_Rating', 'Top_Genre']
            
            st.write("**K-Means Clusters Analysis:**")
            st.dataframe(kmeans_analysis)
            
            # Visualization
            fig = px.bar(x=kmeans_analysis.index, y=kmeans_analysis['Book_Count'],
                        title='Number of Books per Cluster',
                        labels={'x': 'Cluster', 'y': 'Number of Books'})
            st.plotly_chart(fig, use_container_width=True)
            
            # Show sample books from each cluster
            st.write("**Sample Books from Each Cluster:**")
            for cluster in sorted(df['KMeans_Cluster'].unique()):
                cluster_books = df[df['KMeans_Cluster'] == cluster].nlargest(3, 'Rating')
                st.write(f"**Cluster {cluster} (Top 3 by Rating):**")
                for _, book in cluster_books.iterrows():
                    st.write(f"- {book['Book Name'][:60]}... - {book['Author']} ({book['Rating']:.1f}⭐)")
        
        # Question 7: Genre similarity
        with st.expander("7. How does genre similarity affect book recommendations?"):
            genre_rating_analysis = df.groupby('Primary_Genre').agg({
                'Rating': ['mean', 'count'],
                'Number of Reviews': 'mean'
            }).round(2)
            genre_rating_analysis.columns = ['Avg_Rating', 'Book_Count', 'Avg_Reviews']
            genre_rating_analysis = genre_rating_analysis[genre_rating_analysis['Book_Count'] >= 10].sort_values('Avg_Rating', ascending=False)
            
            st.write("**Top Genres by Average Rating (10+ books):**")
            for i, (genre, stats) in enumerate(genre_rating_analysis.head(10).iterrows(), 1):
                st.write(f"{i}. **{genre}** - Rating: {stats['Avg_Rating']:.2f} | Books: {stats['Book_Count']:.0f}")
            
            # Visualization
            top_genres = genre_rating_analysis.head(10)
            fig = px.bar(x=top_genres['Avg_Rating'], y=[genre[:25] + '...' if len(genre) > 25 else genre for genre in top_genres.index],
                        orientation='h', title='Top Genres by Average Rating',
                        labels={'x': 'Average Rating', 'y': 'Genre'})
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Question 8: Author popularity effect
        with st.expander("8. What is the effect of author popularity on book ratings?"):
            author_popularity = df.groupby('Author').agg({
                'Book Name': 'count',
                'Rating': 'mean',
                'Number of Reviews': 'sum'
            }).round(2)
            author_popularity.columns = ['Book_Count', 'Avg_Rating', 'Total_Reviews']
            
            # Categorize authors by popularity
            author_popularity['Popularity_Category'] = pd.cut(
                author_popularity['Total_Reviews'], 
                bins=[0, 1000, 10000, 100000, float('inf')], 
                labels=['Low (0-1K)', 'Medium (1K-10K)', 'High (10K-100K)', 'Very High (100K+)']
            )
            
            popularity_analysis = author_popularity.groupby('Popularity_Category')['Avg_Rating'].agg(['mean', 'median', 'std', 'count']).round(2)
            
            st.write("**Rating Statistics by Author Popularity:**")
            st.dataframe(popularity_analysis)
            
            correlation = author_popularity['Total_Reviews'].corr(author_popularity['Avg_Rating'])
            st.write(f"**Correlation between Author Popularity and Average Rating: {correlation:.3f}**")
            
            # Visualization
            fig = px.scatter(author_popularity, x='Total_Reviews', y='Avg_Rating', 
                           title='Author Popularity vs Average Rating',
                           labels={'Total_Reviews': 'Total Reviews (Log Scale)', 'Avg_Rating': 'Average Rating'})
            fig.update_layout(xaxis_type="log")
            st.plotly_chart(fig, use_container_width=True)
        
        # Question 9: Feature combination effectiveness
        with st.expander("9. Which combination of features provides the most accurate recommendations?"):
            st.write("**Feature Analysis for Recommendation Accuracy:**")
            
            # Analyze correlation between different features and ratings
            feature_corr = df[['Rating', 'Number of Reviews', 'Price', 'Listening_Time_Minutes']].corr()
            
            st.write("**Feature Correlation Matrix:**")
            st.dataframe(feature_corr.round(3))
            
            # Analyze by different feature combinations
            st.write("**Analysis by Feature Combinations:**")
            
            # High rating + High reviews
            high_quality = df[(df['Rating'] >= 4.5) & (df['Number of Reviews'] >= 1000)]
            st.write(f"- High Quality Books (Rating ≥ 4.5, Reviews ≥ 1000): {len(high_quality)} books")
            
            # High rating + Low price
            good_value = df[(df['Rating'] >= 4.0) & (df['Price'] <= 20)]
            st.write(f"- Good Value Books (Rating ≥ 4.0, Price ≤ $20): {len(good_value)} books")
            
            # High rating + Medium listening time
            optimal_length = df[(df['Rating'] >= 4.0) & (df['Listening_Time_Minutes'] >= 300) & (df['Listening_Time_Minutes'] <= 600)]
            st.write(f"- Optimal Length Books (Rating ≥ 4.0, 5-10 hours): {len(optimal_length)} books")
            
            # Visualization
            fig = px.scatter_matrix(df[['Rating', 'Number of Reviews', 'Price', 'Listening_Time_Minutes']], 
                                  title='Feature Correlation Analysis')
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("### Scenario-Based Questions")
        
        # Question 10: Science Fiction recommendations
        with st.expander("10. A new user likes science fiction books. Which top 5 books should be recommended?"):
            scifi_books = df[df['Primary_Genre'].str.contains('Science Fiction|Sci-Fi|Fiction', case=False, na=False)]
            
            if len(scifi_books) == 0:
                scifi_books = df[df['Genres'].str.contains('Fiction', case=False, na=False)]
            
            if len(scifi_books) > 0:
                top_scifi = scifi_books.nlargest(5, ['Rating', 'Number of Reviews'])
                st.write("**Top 5 Science Fiction Books:**")
                for i, (_, book) in enumerate(top_scifi.iterrows(), 1):
                    st.write(f"{i}. **{book['Book Name']}**")
                    st.write(f"   Author: {book['Author']}")
                    st.write(f"   Rating: {book['Rating']:.1f} ⭐ ({book['Number of Reviews']:,.0f} reviews)")
                    st.write(f"   Price: ${book['Price']:.2f}")
                    st.write("")
            else:
                st.write("No science fiction books found. Here are top-rated books in general:")
                top_books = df.nlargest(5, ['Rating', 'Number of Reviews'])
                for i, (_, book) in enumerate(top_books.iterrows(), 1):
                    st.write(f"{i}. {book['Book Name']} - {book['Author']} ({book['Rating']:.1f}⭐)")
        
        # Question 11: Thriller recommendations
        with st.expander("11. For a user who has previously rated thrillers highly, recommend similar books."):
            thriller_books = df[df['Primary_Genre'].str.contains('Thriller|Mystery|Suspense', case=False, na=False)]
            
            if len(thriller_books) == 0:
                thriller_books = df[df['Genres'].str.contains('Thriller|Mystery|Suspense', case=False, na=False)]
            
            if len(thriller_books) > 0:
                top_thrillers = thriller_books.nlargest(8, ['Rating', 'Number of Reviews'])
                st.write("**Top Thriller Books for Thriller Lovers:**")
                for i, (_, book) in enumerate(top_thrillers.iterrows(), 1):
                    st.write(f"{i}. **{book['Book Name']}**")
                    st.write(f"   Author: {book['Author']}")
                    st.write(f"   Rating: {book['Rating']:.1f} ⭐ ({book['Number of Reviews']:,.0f} reviews)")
                    st.write(f"   Price: ${book['Price']:.2f}")
                    st.write("")
            else:
                st.write("No thriller books found. Here are high-rated books that might appeal:")
                high_rated = df[df['Rating'] >= 4.5].nlargest(5, 'Number of Reviews')
                for i, (_, book) in enumerate(high_rated.iterrows(), 1):
                    st.write(f"{i}. {book['Book Name']} - {book['Author']} ({book['Rating']:.1f}⭐)")
        
        # Question 12: Hidden gems
        with st.expander("12. Identify books that are highly rated but have low popularity to recommend hidden gems."):
            high_rating_threshold = 4.5
            low_popularity_threshold = 100
            
            hidden_gems = df[
                (df['Rating'] >= high_rating_threshold) & 
                (df['Number of Reviews'] <= low_popularity_threshold)
            ].sort_values(['Rating', 'Number of Reviews'], ascending=[False, True])
            
            st.write(f"**Found {len(hidden_gems)} hidden gems (Rating ≥ {high_rating_threshold}, Reviews ≤ {low_popularity_threshold})**")
            st.write("**Top 10 Hidden Gems:**")
            
            for i, (_, book) in enumerate(hidden_gems.head(10).iterrows(), 1):
                st.write(f"{i}. **{book['Book Name']}**")
                st.write(f"   Author: {book['Author']}")
                st.write(f"   Rating: {book['Rating']:.1f} ⭐ | Reviews: {book['Number of Reviews']:.0f} | Price: ${book['Price']:.2f}")
                st.write(f"   Genre: {book['Primary_Genre']}")
                st.write("")
            
            # Visualization
            fig = px.scatter(df, x='Number of Reviews', y='Rating', 
                           title='Hidden Gems: High Rating, Low Popularity',
                           labels={'Number of Reviews': 'Number of Reviews (Log Scale)', 'Rating': 'Rating'})
            fig.update_layout(xaxis_type="log")
            
            # Highlight hidden gems
            fig.add_scatter(x=hidden_gems['Number of Reviews'], y=hidden_gems['Rating'], 
                          mode='markers', marker=dict(color='red', size=8), 
                          name='Hidden Gems')
            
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
