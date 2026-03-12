"""
app.py - Smart Habit Improvement System

Flask backend application that:
- Connects to MongoDB
- Loads the trained ML model
- Accepts form input for predictions
- Stores predictions in MongoDB
- Returns results to the frontend

Usage: python app.py
Application runs on: http://127.0.0.1:5000
"""

from flask import Flask, render_template, request, jsonify
from pymongo import MongoClient
import pickle
import pandas as pd
import os
from datetime import datetime

# Initialize Flask application
app = Flask(__name__)

# ============================================
# MONGODB ATLAS CONNECTION CONFIGURATION
# ============================================

# MongoDB Atlas connection string
MONGO_URI = "mongodb+srv://juug23btech16540_db_user:jojvRfYxY77qfYJS@dmnd.go3dclr.mongodb.net/?retryWrites=true&w=majority"

# Database and collection names
DATABASE_NAME = "habitDB"
HABIT_COLLECTION = "habit_data"
PREDICTIONS_COLLECTION = "predictions"

# Global variables for database connection and model
db = None
model = None


def connect_to_mongodb():
    """
    Establish connection to MongoDB database.
    
    Returns:
        MongoDB database object
    """
    global db
    try:
        # Create MongoDB client
        client = MongoClient(MONGO_URI)
        
        # Test connection
        client.admin.command('ping')
        print("Successfully connected to MongoDB!")
        
        # Get database
        db = client[DATABASE_NAME]
        
        return db
    except Exception as e:
        print(f"Error connecting to MongoDB: {e}")
        print("WARNING: Running without database connection.")
        return None


def load_csv_to_mongodb():
    """
    Load the Daily_Habit_Tracker.csv dataset into MongoDB.
    Only loads if the collection is empty.
    """
    global db
    
    if db is None:
        print("Database not connected. Skipping CSV load.")
        return
    
    try:
        # Check if collection already has data
        collection = db[HABIT_COLLECTION]
        if collection.count_documents({}) > 0:
            print(f"Collection '{HABIT_COLLECTION}' already has data. Skipping CSV load.")
            return
        
        # Get path to CSV file
        script_dir = os.path.dirname(os.path.abspath(__file__))
        csv_path = os.path.join(script_dir, 'Daily_Habit_Tracker.csv')
        
        # Load CSV into pandas DataFrame
        df = pd.read_csv(csv_path)
        
        # Convert DataFrame to list of dictionaries
        records = df.to_dict('records')
        
        # Insert records into MongoDB
        result = collection.insert_many(records)
        print(f"Loaded {len(result.inserted_ids)} records into '{HABIT_COLLECTION}' collection.")
        
    except Exception as e:
        print(f"Error loading CSV to MongoDB: {e}")


def load_trained_model():
    """
    Load the trained RandomForestRegressor model from model.pkl.
    
    Returns:
        Loaded model object
    """
    global model
    
    try:
        # Get path to model file
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, 'model.pkl')
        
        # Load model from pickle file
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        print("Model loaded successfully!")
        return model
    except FileNotFoundError:
        print("ERROR: model.pkl not found!")
        print("Please run 'python train_model.py' first to train the model.")
        return None
    except Exception as e:
        print(f"Error loading model: {e}")
        return None


# ============================================
# DATA-DRIVEN ANALYSIS CONFIGURATION
# ============================================
# Feature metadata for analysis
FEATURE_CONFIG = {
    'sleep_hours': {
        'name': 'Sleep',
        'icon': '😴',
        'unit': 'hours',
        'db_field': 'Sleep_Hours',
        'format': lambda x: f"{x:.1f} hours"
    },
    'steps': {
        'name': 'Physical Activity',
        'icon': '🚶',
        'unit': 'steps',
        'db_field': 'Steps',
        'format': lambda x: f"{int(x):,} steps"
    },
    'water_intake': {
        'name': 'Hydration',
        'icon': '💧',
        'unit': 'ml',
        'db_field': 'Water_Intake_ml',
        'format': lambda x: f"{int(x):,} ml"
    },
    'study_hours': {
        'name': 'Study/Learning',
        'icon': '📚',
        'unit': 'hours',
        'db_field': 'Study_Hours',
        'format': lambda x: f"{x:.1f} hours"
    }
}

import numpy as np


def get_feature_importance():
    """
    Extract feature importance from the trained model.
    Returns dict mapping feature names to their importance scores.
    """
    global model
    if model is None:
        return None
    
    feature_names = ['sleep_hours', 'steps', 'water_intake', 'study_hours']
    importances = model.feature_importances_
    
    return dict(zip(feature_names, importances))


def analyze_database_for_optimal_values():
    """
    Analyze the habit data stored in MongoDB to find optimal values
    for each feature based on records with high mood scores.
    
    This performs statistical analysis on actual data:
    1. Filters records with high mood scores (top 25%)
    2. Calculates mean, median, and range for each feature
    3. Computes correlation between features and mood
    
    Returns:
        dict with optimal values and analysis statistics for each feature
    """
    global db
    
    if db is None:
        return None
    
    try:
        collection = db[HABIT_COLLECTION]
        
        # Fetch all records from database
        all_records = list(collection.find({}, {'_id': 0}))
        
        if len(all_records) == 0:
            return None
        
        # Convert to DataFrame for analysis
        df = pd.DataFrame(all_records)
        
        # Ensure required columns exist
        required_cols = ['Sleep_Hours', 'Steps', 'Water_Intake_ml', 'Study_Hours', 'Mood_Score']
        for col in required_cols:
            if col not in df.columns:
                return None
        
        # Calculate overall statistics
        total_records = len(df)
        mood_mean = df['Mood_Score'].mean()
        mood_std = df['Mood_Score'].std()
        
        # Define high mood threshold (top 25% of mood scores)
        high_mood_threshold = df['Mood_Score'].quantile(0.75)
        
        # Filter records with high mood scores
        high_mood_df = df[df['Mood_Score'] >= high_mood_threshold]
        
        # Analyze each feature
        analysis = {
            'total_records': total_records,
            'high_mood_records': len(high_mood_df),
            'high_mood_threshold': round(high_mood_threshold, 2),
            'overall_mood_mean': round(mood_mean, 2),
            'overall_mood_std': round(mood_std, 2),
            'features': {}
        }
        
        feature_mapping = {
            'sleep_hours': 'Sleep_Hours',
            'steps': 'Steps', 
            'water_intake': 'Water_Intake_ml',
            'study_hours': 'Study_Hours'
        }
        
        for feature_key, db_col in feature_mapping.items():
            # Statistics from ALL data
            all_mean = df[db_col].mean()
            all_std = df[db_col].std()
            all_min = df[db_col].min()
            all_max = df[db_col].max()
            
            # Statistics from HIGH MOOD records only
            high_mood_mean = high_mood_df[db_col].mean()
            high_mood_median = high_mood_df[db_col].median()
            high_mood_std = high_mood_df[db_col].std()
            high_mood_min = high_mood_df[db_col].quantile(0.1)  # 10th percentile
            high_mood_max = high_mood_df[db_col].quantile(0.9)  # 90th percentile
            
            # Calculate correlation with mood score
            correlation = df[db_col].corr(df['Mood_Score'])
            
            # Optimal value is the mean from high mood records
            optimal_value = high_mood_mean
            
            # Optimal range is 10th to 90th percentile of high mood records
            optimal_range = (high_mood_min, high_mood_max)
            
            analysis['features'][feature_key] = {
                'optimal_value': round(optimal_value, 2),
                'optimal_range': (round(optimal_range[0], 2), round(optimal_range[1], 2)),
                'high_mood_mean': round(high_mood_mean, 2),
                'high_mood_median': round(high_mood_median, 2),
                'all_data_mean': round(all_mean, 2),
                'all_data_range': (round(all_min, 2), round(all_max, 2)),
                'correlation_with_mood': round(correlation, 4),
                'correlation_strength': get_correlation_strength(correlation)
            }
        
        return analysis
        
    except Exception as e:
        print(f"Error analyzing database: {e}")
        return None


def get_correlation_strength(corr):
    """Convert correlation coefficient to human-readable strength."""
    abs_corr = abs(corr)
    if abs_corr >= 0.7:
        strength = 'strong'
    elif abs_corr >= 0.4:
        strength = 'moderate'
    elif abs_corr >= 0.2:
        strength = 'weak'
    else:
        strength = 'very weak'
    
    direction = 'positive' if corr >= 0 else 'negative'
    return f"{strength} {direction}"


def generate_recommendations(sleep_hours, steps, water_intake, study_hours, current_mood):
    """
    Generate personalized recommendations based on DATA ANALYSIS from MongoDB.
    
    The system analyzes:
    1. Historical data from database to find patterns
    2. Records with high mood scores to determine optimal ranges
    3. Correlation between each habit and mood
    4. Model feature importance for prioritization
    5. Model predictions for expected improvement
    
    Recommendations are based on actual data patterns, not hardcoded rules.
    """
    global model, db
    
    if model is None:
        return {
            'recommendations': [],
            'potential_mood': current_mood,
            'mood_improvement': 0,
            'optimal_habits': {},
            'data_analysis': {'error': 'Model not loaded'}
        }
    
    # Analyze database to get data-driven optimal values
    data_analysis = analyze_database_for_optimal_values()
    
    if data_analysis is None:
        return {
            'recommendations': [],
            'potential_mood': current_mood,
            'mood_improvement': 0,
            'optimal_habits': {},
            'data_analysis': {'error': 'Could not analyze database'}
        }
    
    recommendations = []
    improvements = {}
    current_values = {
        'sleep_hours': sleep_hours,
        'steps': steps,
        'water_intake': water_intake,
        'study_hours': study_hours
    }
    
    # Get feature importance from model
    feature_importance = get_feature_importance()
    
    # Generate recommendations based on data analysis
    for feature_key, config in FEATURE_CONFIG.items():
        current_val = current_values[feature_key]
        feature_data = data_analysis['features'][feature_key]
        
        optimal_val = feature_data['optimal_value']
        optimal_range = feature_data['optimal_range']
        correlation = feature_data['correlation_with_mood']
        corr_strength = feature_data['correlation_strength']
        
        # Check if current value is within optimal range
        is_in_optimal_range = optimal_range[0] <= current_val <= optimal_range[1]
        
        # Calculate difference from optimal
        diff_from_optimal = optimal_val - current_val
        diff_percent = (diff_from_optimal / optimal_val * 100) if optimal_val != 0 else 0
        
        # Predict mood improvement using model
        current_input = [sleep_hours, steps, water_intake, study_hours]
        feature_index = list(FEATURE_CONFIG.keys()).index(feature_key)
        
        improved_input = current_input.copy()
        improved_input[feature_index] = optimal_val
        
        current_predicted = model.predict([current_input])[0]
        improved_predicted = model.predict([improved_input])[0]
        predicted_improvement = improved_predicted - current_predicted
        
        # Determine status based on data analysis
        if is_in_optimal_range:
            status = 'good'
            priority = 'none'
            message = (
                f"Data analysis: Your {config['name'].lower()} is within the optimal range "
                f"({config['format'](optimal_range[0])} - {config['format'](optimal_range[1])}) "
                f"found in high-mood records. Correlation with mood: {corr_strength}."
            )
        else:
            if diff_from_optimal > 0:
                status = 'low'
                direction = 'Increase'
            else:
                status = 'high'
                direction = 'Reduce'
            
            # Priority based on correlation strength and model importance
            importance = feature_importance[feature_key] if feature_importance else 0.25
            impact_score = abs(correlation) * importance
            
            if impact_score > 0.15 or abs(predicted_improvement) > 0.3:
                priority = 'high'
            elif impact_score > 0.08 or abs(predicted_improvement) > 0.15:
                priority = 'medium'
            else:
                priority = 'low'
            
            message = (
                f"Data analysis from {data_analysis['total_records']} records: "
                f"People with {config['name'].lower()} around {config['format'](optimal_val)} "
                f"(range: {config['format'](optimal_range[0])} - {config['format'](optimal_range[1])}) "
                f"had the highest mood scores. "
                f"{direction} from {config['format'](current_val)} to target {config['format'](optimal_val)}. "
                f"Correlation: {corr_strength} ({correlation:.2f}). "
                f"Model predicts +{predicted_improvement:.2f} mood improvement."
            )
        
        recommendations.append({
            'category': config['name'],
            'icon': config['icon'],
            'status': status,
            'current': config['format'](current_val),
            'suggested': config['format'](optimal_val),
            'optimal_range': f"{config['format'](optimal_range[0])} - {config['format'](optimal_range[1])}",
            'message': message,
            'priority': priority,
            'data_analysis': {
                'optimal_value': optimal_val,
                'optimal_range': optimal_range,
                'correlation': round(correlation, 4),
                'correlation_strength': corr_strength,
                'high_mood_mean': feature_data['high_mood_mean'],
                'all_data_mean': feature_data['all_data_mean'],
                'predicted_improvement': round(predicted_improvement, 3),
                'feature_importance': round(feature_importance[feature_key], 4) if feature_importance else None
            }
        })
        
        improvements[feature_key] = optimal_val
    
    # Calculate total potential mood with all optimal values
    optimal_input = [[
        improvements['sleep_hours'],
        improvements['steps'],
        improvements['water_intake'],
        improvements['study_hours']
    ]]
    potential_mood = round(model.predict(optimal_input)[0], 2)
    potential_mood = max(0, min(10, potential_mood))
    
    # Sort recommendations by priority
    priority_order = {'high': 0, 'medium': 1, 'low': 2, 'none': 3}
    recommendations.sort(key=lambda x: priority_order[x['priority']])
    
    return {
        'recommendations': recommendations,
        'potential_mood': potential_mood,
        'mood_improvement': round(potential_mood - current_mood, 2),
        'optimal_habits': improvements,
        'data_analysis': {
            'total_records_analyzed': data_analysis['total_records'],
            'high_mood_records': data_analysis['high_mood_records'],
            'high_mood_threshold': data_analysis['high_mood_threshold'],
            'overall_mood_mean': data_analysis['overall_mood_mean'],
            'analysis_method': 'Statistical analysis of database records with top 25% mood scores',
            'feature_importance': feature_importance,
            'note': 'Optimal values are derived from analyzing habits of people with the highest mood scores in the database.'
        }
    }


# ============================================
# FLASK ROUTES
# ============================================

@app.route('/')
def home():
    """
    Home page route.
    Renders the main form for habit input.
    """
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Prediction route.
    Accepts form data and predicts Mood Score using the trained model.
    
    Input (form data):
        - sleep_hours: Hours of sleep
        - steps: Number of steps walked
        - water_intake: Water intake in ml
        - study_hours: Hours of study
        
    Returns:
        JSON with predicted mood score
    """
    global model
    
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please run train_model.py first.'
            }), 500
        
        # Get form data
        sleep_hours = float(request.form.get('sleep_hours', 0))
        steps = float(request.form.get('steps', 0))
        water_intake = float(request.form.get('water_intake', 0))
        study_hours = float(request.form.get('study_hours', 0))
        
        # Validate input
        if sleep_hours < 0 or steps < 0 or water_intake < 0 or study_hours < 0:
            return jsonify({
                'success': False,
                'error': 'All values must be positive numbers.'
            }), 400
        
        # Prepare input for prediction
        # Features order: Sleep_Hours, Steps, Water_Intake_ml, Study_Hours
        input_data = [[sleep_hours, steps, water_intake, study_hours]]
        
        # Make prediction
        predicted_mood = model.predict(input_data)[0]
        
        # Round to 2 decimal places
        predicted_mood = round(predicted_mood, 2)
        
        # Clamp mood score between 0 and 10
        predicted_mood = max(0, min(10, predicted_mood))
        
        # Generate personalized recommendations
        recommendation_data = generate_recommendations(
            sleep_hours, steps, water_intake, study_hours, predicted_mood
        )
        
        # Return prediction result with recommendations and data analysis
        return jsonify({
            'success': True,
            'prediction': predicted_mood,
            'input': {
                'sleep_hours': sleep_hours,
                'steps': steps,
                'water_intake': water_intake,
                'study_hours': study_hours
            },
            'recommendations': recommendation_data['recommendations'],
            'potential_mood': recommendation_data['potential_mood'],
            'mood_improvement': recommendation_data['mood_improvement'],
            'optimal_habits': recommendation_data['optimal_habits'],
            'data_analysis': recommendation_data.get('data_analysis', {})
        })
        
    except ValueError as e:
        return jsonify({
            'success': False,
            'error': 'Invalid input. Please enter valid numbers.'
        }), 400
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/save', methods=['POST'])
def save():
    """
    Save route.
    Saves user input data and prediction to MongoDB.
    
    Input (JSON):
        - sleep_hours: Hours of sleep
        - steps: Number of steps walked
        - water_intake: Water intake in ml
        - study_hours: Hours of study
        - predicted_mood: Predicted mood score
        
    Returns:
        JSON with save status
    """
    global db
    
    try:
        # Check if database is connected
        if db is None:
            return jsonify({
                'success': False,
                'error': 'Database not connected.'
            }), 500
        
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'error': 'No data provided.'
            }), 400
        
        # Prepare record for MongoDB
        record = {
            'sleep_hours': float(data.get('sleep_hours', 0)),
            'steps': float(data.get('steps', 0)),
            'water_intake_ml': float(data.get('water_intake', 0)),
            'study_hours': float(data.get('study_hours', 0)),
            'predicted_mood_score': float(data.get('predicted_mood', 0)),
            'timestamp': datetime.now()
        }
        
        # Insert into predictions collection
        collection = db[PREDICTIONS_COLLECTION]
        result = collection.insert_one(record)
        
        return jsonify({
            'success': True,
            'message': 'Data saved successfully!',
            'record_id': str(result.inserted_id)
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/history', methods=['GET'])
def history():
    """
    History route.
    Retrieves recent predictions from MongoDB.
    
    Returns:
        JSON with list of recent predictions
    """
    global db
    
    try:
        if db is None:
            return jsonify({
                'success': False,
                'error': 'Database not connected.'
            }), 500
        
        # Get recent predictions (last 10)
        collection = db[PREDICTIONS_COLLECTION]
        records = list(collection.find({}, {'_id': 0}).sort('timestamp', -1).limit(10))
        
        # Convert datetime to string for JSON serialization
        for record in records:
            if 'timestamp' in record:
                record['timestamp'] = record['timestamp'].strftime('%Y-%m-%d %H:%M:%S')
        
        return jsonify({
            'success': True,
            'records': records
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/insights', methods=['GET'])
def get_insights():
    """
    Insights API route.
    Returns aggregated statistics and data for charts.
    
    Returns:
        JSON with stats, feature importance, mood distribution, and correlations
    """
    global db, model
    
    try:
        if db is None:
            return jsonify({
                'success': False,
                'error': 'Database not connected.'
            }), 500
        
        collection = db[HABIT_COLLECTION]
        
        # Get all records for analysis
        records = list(collection.find({}, {'_id': 0}))
        
        if not records:
            return jsonify({
                'success': False,
                'error': 'No data available.'
            }), 404
        
        # Calculate basic stats
        total_records = len(records)
        avg_mood = sum(r.get('Mood_Score', 0) for r in records) / total_records
        avg_sleep = sum(r.get('Sleep_Hours', 0) for r in records) / total_records
        avg_steps = sum(r.get('Steps', 0) for r in records) / total_records
        
        # Get feature importance from model
        feature_importance = {}
        if model is not None:
            feature_names = ['sleep_hours', 'steps', 'water_intake', 'study_hours']
            importances = model.feature_importances_
            feature_importance = dict(zip(feature_names, [float(i) for i in importances]))
        
        # Calculate mood distribution
        mood_bins = {'1-2': 0, '3-4': 0, '5-6': 0, '7-8': 0, '9-10': 0}
        for r in records:
            mood = r.get('Mood_Score', 5)
            if mood <= 2:
                mood_bins['1-2'] += 1
            elif mood <= 4:
                mood_bins['3-4'] += 1
            elif mood <= 6:
                mood_bins['5-6'] += 1
            elif mood <= 8:
                mood_bins['7-8'] += 1
            else:
                mood_bins['9-10'] += 1
        
        mood_distribution = {
            'labels': list(mood_bins.keys()),
            'values': list(mood_bins.values())
        }
        
        # Get sample data for scatter plots (limit to 100 points for performance)
        import random
        sample_records = random.sample(records, min(100, len(records)))
        
        sleep_mood = [{'x': r.get('Sleep_Hours', 0), 'y': r.get('Mood_Score', 0)} for r in sample_records]
        steps_mood = [{'x': r.get('Steps', 0), 'y': r.get('Mood_Score', 0)} for r in sample_records]
        
        # Calculate correlations
        def calculate_correlation(x_values, y_values):
            n = len(x_values)
            if n == 0:
                return 0
            mean_x = sum(x_values) / n
            mean_y = sum(y_values) / n
            
            numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(x_values, y_values))
            sum_sq_x = sum((x - mean_x) ** 2 for x in x_values)
            sum_sq_y = sum((y - mean_y) ** 2 for y in y_values)
            
            denominator = (sum_sq_x * sum_sq_y) ** 0.5
            if denominator == 0:
                return 0
            return numerator / denominator
        
        moods = [r.get('Mood_Score', 0) for r in records]
        correlation_values = {
            'sleep': calculate_correlation([r.get('Sleep_Hours', 0) for r in records], moods),
            'steps': calculate_correlation([r.get('Steps', 0) for r in records], moods),
            'water': calculate_correlation([r.get('Water_Intake_ml', 0) for r in records], moods),
            'study': calculate_correlation([r.get('Study_Hours', 0) for r in records], moods)
        }
        
        return jsonify({
            'success': True,
            'stats': {
                'total_records': total_records,
                'avg_mood': avg_mood,
                'avg_sleep': avg_sleep,
                'avg_steps': avg_steps
            },
            'feature_importance': feature_importance,
            'mood_distribution': mood_distribution,
            'correlations': {
                'sleep_mood': sleep_mood,
                'steps_mood': steps_mood,
                'correlation_values': correlation_values
            }
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# ============================================
# APPLICATION STARTUP
# ============================================

def initialize_app():
    """
    Initialize the application by:
    1. Connecting to MongoDB
    2. Loading CSV data into MongoDB
    3. Loading the trained model
    """
    print("="*50)
    print("SMART HABIT IMPROVEMENT SYSTEM")
    print("Initializing Application...")
    print("="*50)
    
    # Connect to MongoDB
    connect_to_mongodb()
    
    # Load CSV data into MongoDB
    load_csv_to_mongodb()
    
    # Load trained model
    load_trained_model()
    
    print("="*50)
    print("Application initialized successfully!")
    print("="*50)


# Initialize on startup
initialize_app()


if __name__ == '__main__':
    # Run Flask application
    # Debug mode enabled for development
    print("\nStarting Flask server...")
    print("Application running at: http://127.0.0.1:5000")
    print("Press Ctrl+C to stop the server.\n")
    
    app.run(debug=True, host='127.0.0.1', port=5000)
