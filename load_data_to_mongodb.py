

from pymongo import MongoClient
import pandas as pd
import os

MONGO_URI = "mongodb+srv://juug23btech16540_db_user:jojvRfYxY77qfYJS@dmnd.go3dclr.mongodb.net/?retryWrites=true&w=majority"
DATABASE_NAME = "habitDB"                  # Database name
COLLECTION_NAME = "habit_data"             # Collection name


def connect_to_mongodb():
    """
    STEP 2: Connect to MongoDB Server
    
    This function establishes a connection to the MongoDB server
    running on localhost at port 27017.
    """
    print("=" * 50)
    print("STEP 1: Connecting to MongoDB...")
    print("=" * 50)
    
    try:
        
        client = MongoClient(MONGO_URI)
        
        client.admin.command('ping')
        
        print("✅ Successfully connected to MongoDB!")
        print(f"   Server: {MONGO_URI}")
        
        return client
        
    except Exception as e:
        print(f"❌ Failed to connect to MongoDB!")
        print(f"   Error: {e}")
        print("\n⚠️  Make sure MongoDB is installed and running.")
        print("   Download from: https://www.mongodb.com/try/download/community")
        return None


def load_csv_data(csv_path):
    """
    STEP 3: Load CSV File using Pandas
    
    This function reads the CSV file and converts it to a pandas DataFrame.
    """
    print("\n" + "=" * 50)
    print("STEP 2: Loading CSV Data...")
    print("=" * 50)
    
    try:
       
        df = pd.read_csv(csv_path)
        
        print(f"✅ Successfully loaded CSV file!")
        print(f"   File: {csv_path}")
        print(f"   Total Records: {len(df)}")
        print(f"   Columns: {list(df.columns)}")
        
        print("\n📊 Sample Data (first 3 records):")
        print(df.head(3).to_string(index=False))
        
        return df
        
    except FileNotFoundError:
        print(f"❌ CSV file not found: {csv_path}")
        return None
    except Exception as e:
        print(f"❌ Error loading CSV: {e}")
        return None


def clear_existing_data(collection):
    
    print("\n" + "=" * 50)
    print("STEP 3: Preparing Collection...")
    print("=" * 50)
    
    existing_count = collection.count_documents({})
    
    if existing_count > 0:
        print(f"   Found {existing_count} existing records.")
        print("   Clearing existing data...")
        collection.delete_many({})
        print("✅ Collection cleared!")
    else:
        print("   Collection is empty. Ready for new data.")


def insert_data_to_mongodb(client, df):
  
    print("\n" + "=" * 50)
    print("STEP 4: Inserting Data into MongoDB...")
    print("=" * 50)
    
    try:
        
        db = client[DATABASE_NAME]
        print(f"   Database: {DATABASE_NAME}")
        
       
        collection = db[COLLECTION_NAME]
        print(f"   Collection: {COLLECTION_NAME}")
        
      
        clear_existing_data(collection)
        
        
        records = df.to_dict('records')
        
        print(f"\n   Converting {len(records)} records to MongoDB format...")
        
        result = collection.insert_many(records)
        
        print(f"\n✅ Successfully inserted {len(result.inserted_ids)} records!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error inserting data: {e}")
        return False


def verify_data(client):
   
    print("\n" + "=" * 50)
    print("STEP 5: Verifying Data in MongoDB...")
    print("=" * 50)
    
    try:
        db = client[DATABASE_NAME]
        collection = db[COLLECTION_NAME]
      
        total_count = collection.count_documents({})
        print(f"   Total documents in collection: {total_count}")
        
        sample = collection.find_one()
        
        if sample:
            print("\n📊 Sample Document from MongoDB:")
          
            sample.pop('_id', None)
            for key, value in sample.items():
                print(f"   {key}: {value}")
        
        print("\n✅ Data verification complete!")
        return True
        
    except Exception as e:
        print(f"❌ Error verifying data: {e}")
        return False


def main():
    """
    Main function - Orchestrates the entire process
    """
    print("\n" + "=" * 60)
    print("   SMART HABIT IMPROVEMENT SYSTEM")
    print("   Loading Dataset into MongoDB")
    print("=" * 60)
    

    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, 'Daily_Habit_Tracker.csv')
    
    client = connect_to_mongodb()
    if client is None:
        return
    
    
    df = load_csv_data(csv_path)
    if df is None:
        return
    
    success = insert_data_to_mongodb(client, df)
    if not success:
        return
   
    verify_data(client)
    
    client.close()
    
    print("\n" + "=" * 60)
    print("   ✅ ALL STEPS COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("\nYour data is now stored in MongoDB:")
    print(f"   Database: {DATABASE_NAME}")
    print(f"   Collection: {COLLECTION_NAME}")
    print(f"   Connection: {MONGO_URI}")
    print("\nNext step: Run 'python train_model.py' to train the model")
    print("=" * 60)


if __name__ == "__main__":
    main()
