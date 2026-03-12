

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from pymongo import MongoClient
import pickle
import os

# ============================================
# MongoDB Atlas Connection Settings
# ============================================
MONGO_URI = "mongodb+srv://juug23btech16540_db_user:jojvRfYxY77qfYJS@dmnd.go3dclr.mongodb.net/?retryWrites=true&w=majority"
DATABASE_NAME = "habitDB"
COLLECTION_NAME = "habit_data"


def load_data_from_mongodb():
  
    print("Connecting to MongoDB...")
    
    try:
        # Connect to MongoDB
        client = MongoClient(MONGO_URI)
        client.admin.command('ping')
        print("✅ Connected to MongoDB!")
        
        # Get database and collection
        db = client[DATABASE_NAME]
        collection = db[COLLECTION_NAME]
        
        # Fetch all documents
        documents = list(collection.find())
        
        if len(documents) == 0:
            print("❌ No data found in MongoDB!")
            print("   Please run 'python load_data_to_mongodb.py' first.")
            return None
        
        # Convert to DataFrame
        df = pd.DataFrame(documents)
        
        # Remove MongoDB's _id column
        if '_id' in df.columns:
            df = df.drop('_id', axis=1)
        
        print(f"✅ Loaded {len(df)} records from MongoDB.")
        print(f"   Database: {DATABASE_NAME}")
        print(f"   Collection: {COLLECTION_NAME}")
        print(f"   Columns: {list(df.columns)}")
        
        client.close()
        return df
        
    except Exception as e:
        print(f"❌ Error connecting to MongoDB: {e}")
        print("   Make sure MongoDB is running on localhost:27017")
        return None


def prepare_features(df):
   
    feature_columns = ['Sleep_Hours', 'Steps', 'Water_Intake_ml', 'Study_Hours']
    
    # Define target variable
    target_column = 'Mood_Score'
    
    # Extract features and target
    X = df[feature_columns]
    y = df[target_column]
    
    print(f"\nFeatures: {feature_columns}")
    print(f"Target: {target_column}")
    print(f"Feature matrix shape: {X.shape}")
    
    return X, y


def train_model(X, y):
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nTraining set size: {len(X_train)}")
    print(f"Testing set size: {len(X_test)}")
  
    model = RandomForestRegressor(
        n_estimators=200,      
        max_depth=None,       
        min_samples_split=2,  
        min_samples_leaf=1,   
        random_state=42,
        n_jobs=-1              
    )
    
    # Train the model
    print("\nTraining RandomForestRegressor...")
    model.fit(X_train, y_train)
    print("Training complete!")
    
    return model, X_test, y_test


def evaluate_model(model, X_test, y_test):
  
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, y_pred)
    
    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"R² Score: {r2:.4f}")
    print("="*50)
    
    feature_names = ['Sleep_Hours', 'Steps', 'Water_Intake_ml', 'Study_Hours']
    importances = model.feature_importances_
    
    print("\nFEATURE IMPORTANCE:")
    for name, importance in sorted(zip(feature_names, importances), 
                                    key=lambda x: x[1], reverse=True):
        print(f"  {name}: {importance:.4f}")


def save_model(model, filepath):
   
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"\nModel saved to {filepath}")


def main():
    """
    Main function to orchestrate the training pipeline.
    """
    print("="*50)
    print("SMART HABIT IMPROVEMENT SYSTEM")
    print("Model Training Script")
    print("="*50)
    
   
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    model_path = os.path.join(script_dir, 'model.pkl')
    
    print("\n📊 STEP 1: Loading data from MongoDB...")
    df = load_data_from_mongodb()
    
    if df is None:
        print("\n❌ Failed to load data. Exiting.")
        return
    
    # Step 2: Prepare features
    print("\n🔧 STEP 2: Preparing features...")
    X, y = prepare_features(df)
    
    # Step 3: Train model
    print("\n🤖 STEP 3: Training model...")
    model, X_test, y_test = train_model(X, y)
    
    # Step 4: Evaluate model
    print("\n📈 STEP 4: Evaluating model...")
    evaluate_model(model, X_test, y_test)
    
    # Step 5: Save model
    print("\n💾 STEP 5: Saving model...")
    save_model(model, model_path)
    
    print("\n" + "="*50)
    print("✅ Training pipeline completed successfully!")
    print("="*50)


if __name__ == "__main__":
    main()
