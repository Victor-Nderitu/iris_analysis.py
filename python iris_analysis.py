import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_explore_data():
    """
    Task 1: Load and explore the dataset
    """
    print("Loading and Exploring the Iris Dataset")
    print("=" * 50)
    
    try:
        # Load the Iris dataset
        iris = load_iris()
        df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
        df['species'] = iris.target
        df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
        
        # Display first few rows
        print("First 5 rows of the dataset:")
        print(df.head())
        print("\n")
        
        # Explore dataset structure
        print("Dataset information:")
        print(df.info())
        print("\n")
        
        # Check for missing values
        print("Missing values in each column:")
        print(df.isnull().sum())
        print("\n")
        
        # Since there are no missing values in the Iris dataset, we'll demonstrate cleaning
        # by creating a sample with missing values and cleaning it
        print("Demonstrating data cleaning with a sample dataset...")
        sample_df = df.copy()
        # Introduce some missing values for demonstration
        sample_df.iloc[10:15, 0] = np.nan
        sample_df.iloc[20:25, 2] = np.nan
        
        print("Sample dataset with introduced missing values:")
        print(sample_df.isnull().sum())
        print("\n")
        
        # Clean the dataset by filling missing values with column means
        sample_df_cleaned = sample_df.copy()
        for col in sample_df_cleaned.columns:
            if sample_df_cleaned[col].dtype in ['float64', 'int64'] and sample_df_cleaned[col].isnull().sum() > 0:
                sample_df_cleaned[col].fillna(sample_df_cleaned[col].mean(), inplace=True)
        
        print("After filling missing values:")
        print(sample_df_cleaned.isnull().sum())
        print("\n")
        
        return df
        
    except Exception as e:
        print(f"Error loading or exploring dataset: {e}")
        return None

def analyze_data(df):
    """
    Task 2: Perform basic data analysis
    """
    print("Basic Data Analysis")
    print("=" * 50)
    
    try:
        # Basic statistics
        print("Descriptive statistics for numerical columns:")
        print(df.describe())
        print("\n")
        
        # Group by species and compute means
        print("Mean values by species:")
        species_means = df.groupby('species').mean()
        print(species_means)
        print("\n")
        
        # Additional analysis: find the species with the largest sepal length
        max_sepal_length = df.loc[df['sepal length (cm)'].idxmax()]
        print(f"Largest sepal length: {max_sepal_length['sepal length (cm)']} cm ({max_sepal_length['species']})")
        
        # Additional analysis: find the species with the smallest petal width
        min_petal_width = df.loc[df['petal width (cm)'].idxmin()]
        print(f"Smallest petal width: {min_petal_width['petal width (cm)']} cm ({min_petal_width['species']})")
        print("\n")
        
        return species_means
        
    except Exception as e:
        print(f"Error during data analysis: {e}")
        return None

def create_visualizations(df, species_means):
    """
    Task 3: Create data visualizations
    """
    print("Creating Visualizations")
    print("=" * 50)
    
    try:
        # Create a figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Iris Dataset Analysis', fontsize=16, fontweight='bold')
        
        # 1. Line chart showing trends (using index as pseudo-time)
        # For the Iris dataset, we don't have a time series, so we'll use the index as a pseudo-time variable
        # and plot the sepal length over the index to show the distribution
        axes[0, 0].plot(df.index, df['sepal length (cm)'], label='Sepal Length', color='blue', alpha=0.7)
        axes[0, 0].set_title('Sepal Length Distribution (Pseudo-Time Series)')
        axes[0, 0].set_xlabel('Observation Index')
        axes[0, 0].set_ylabel('Sepal Length (cm)')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        # 2. Bar chart showing comparison of numerical values across categories
        species_means.plot(kind='bar', ax=axes[0, 1])
        axes[0, 1].set_title('Average Measurements by Species')
        axes[0, 1].set_xlabel('Species')
        axes[0, 1].set_ylabel('Average Measurement (cm)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].legend(title='Measurement Type')
        
        # 3. Histogram of a numerical column
        axes[1, 0].hist(df['petal length (cm)'], bins=15, color='green', alpha=0.7, edgecolor='black')
        axes[1, 0].set_title('Distribution of Petal Length')
        axes[1, 0].set_xlabel('Petal Length (cm)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Scatter plot of two numerical columns
        colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
        for species in df['species'].unique():
            species_data = df[df['species'] == species]
            axes[1, 1].scatter(species_data['sepal length (cm)'], 
                              species_data['petal length (cm)'], 
                              label=species, 
                              alpha=0.7,
                              color=colors[species])
        
        axes[1, 1].set_title('Sepal Length vs Petal Length')
        axes[1, 1].set_xlabel('Sepal Length (cm)')
        axes[1, 1].set_ylabel('Petal Length (cm)')
        axes[1, 1].legend(title='Species')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Adjust layout and display
        plt.tight_layout()
        plt.savefig('iris_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Additional visualization: Box plot by species
        plt.figure(figsize=(12, 6))
        df.boxplot(by='species', column=['sepal length (cm)', 'sepal width (cm)', 
                                        'petal length (cm)', 'petal width (cm)'])
        plt.suptitle('Measurement Distribution by Species')
        plt.title('')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('iris_boxplots.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Visualizations saved as 'iris_analysis.png' and 'iris_boxplots.png'")
        
    except Exception as e:
        print(f"Error creating visualizations: {e}")

def main():
    """
    Main function to run all tasks
    """
    print("Iris Dataset Analysis with Pandas and Matplotlib")
    print("=" * 60)
    print("\n")
    
    # Task 1: Load and explore data
    df = load_and_explore_data()
    
    if df is not None:
        # Task 2: Analyze data
        species_means = analyze_data(df)
        
        # Task 3: Create visualizations
        if species_means is not None:
            create_visualizations(df, species_means)
            
            # Print findings and observations
            print("\nFindings and Observations:")
            print("=" * 30)
            print("1. Setosa species has the smallest petals but relatively wide sepals.")
            print("2. Virginica species has the largest petals on average.")
            print("3. Versicolor species has intermediate measurements between setosa and virginica.")
            print("4. There is a strong positive correlation between petal length and petal width.")
            print("5. Sepal length and petal length also show a positive correlation.")
            print("6. Setosa is clearly distinguishable from the other two species based on measurements.")
            
        else:
            print("Data analysis failed, cannot create visualizations.")
    else:
        print("Data loading failed, cannot proceed with analysis.")

if __name__ == "__main__":
    main()
