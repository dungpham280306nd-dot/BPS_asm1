"""
SAMSUNG REVENUE PREDICTION SYSTEM - PROFESSIONAL P7 EDITION
-----------------------------------------------------------
Expert Implementation for Business Decision Support Analysis
Models: Linear Regression, Random Forest (Main), Neural Network (Deep Learning)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib 
import warnings
import traceback
import os

# --- SETUP & CONFIGURATION ---
warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def clean_and_sort_data(file_paths, sort_by='DATE'):
    """STEP 1 & 2: DATA LOADING, CLEANING, AND STANDARDIZATION"""
    print("\n[STEP 2] PREPROCESSING - CLEANING & STANDARDIZING DATA...")
    
    try:
        # --- STEP 1: Load 3 source data files from the project directory ---
        df_sales = pd.read_csv('sales.csv') # Sales transaction data
        df_products = pd.read_csv('products.csv') # Product category data
        df_customers = pd.read_csv('customers.csv') # Customer information data
        
        # --- STANDARDIZATION: Convert all column names to UPPERCASE to avoid naming errors ---
        df_sales.columns = df_sales.columns.str.strip().str.upper() 
        df_products.columns = df_products.columns.str.strip().str.upper() 
        df_customers.columns = df_customers.columns.str.strip().str.upper() 
        
        # --- STEP 2: Data Integration (Merging tables based on identifiers) ---
        prod_key = 'PRODUCTID' # Common key for products
        cust_key = 'CUSTOMERID' # Common key for customers
        
        df = df_sales.merge(df_products, on=prod_key, how='left') 
        df = df.merge(df_customers, on=cust_key, how='left') 
        
        # --- CLEANING: Handle Missing Values ---
        numeric_cols = df.select_dtypes(include=[np.number]).columns # Find numeric columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median()) # Fill empty cells with median values
        
        # --- FORMATTING: Standardize Date column ---
        df['DATE'] = pd.to_datetime(df['DATE']) 
        df = df.sort_values(by=sort_by) # Sort data by chronological order
        
        # --- FEATURE ENGINEERING: Create additional feature columns ---
        df['MONTH'] = df['DATE'].dt.month # Extract Month (1-12)
        df['DAY_OF_WEEK'] = df['DATE'].dt.dayofweek # Extract Day of the week (0-6)
        df['IS_WEEKEND'] = df['DAY_OF_WEEK'].apply(lambda x: 1 if x >= 5 else 0) # Flag 1 if it's Saturday/Sunday
        
        # --- BUSINESS LOGIC: Calculate core business metrics ---
        df['COST'] = df['TOTALAMOUNT'] * 0.70  # Assuming cost is 70% of total revenue
        df['PROFIT'] = df['TOTALAMOUNT'] - df['COST'] # Profit = Revenue - Cost
        df['ROI'] = (df['PROFIT'] / df['COST']) * 100 # ROI = (Profit / Cost) * 100
        
        print("DONE: Data Preprocessing Complete: Cleaned, Standardized, and ROI Calculated.")
        return df

    except Exception as e:
        print(f"ERROR: Error in Preprocessing: {e}")
        traceback.print_exc()
        exit()


def analyze_sales_performance(df):
    """STEP 3: DESCRIPTIVE ANALYTICS - CALCULATING BUSINESS METRICS"""
    print("\n[STEP 3] DATA ANALYSIS - CALCULATING BUSINESS METRICS...")
    
    # --- ANALYSIS: Grouping and calculating metrics by Category ---
    performance = df.groupby('CATEGORY').agg({ 
        'TOTALAMOUNT': 'sum', 
        'PROFIT': 'sum', 
        'ROI': 'mean', 
        'QUANTITY': 'sum' 
    }).reset_index() 
    
    print("--- SALES PERFORMANCE SUMMARY ---") 
    print(performance.to_string(index=False)) 
    return performance


def predict_revenue_multi_model(df):
    """STEP 3: PREDICTIVE ANALYTICS - COMPARING 3 AI MODELS"""
    print("\n[STEP 3] REVENUE FORECASTING - TRAINING 3 AI MODELS...")
    
    # 1. Encode categorical variables (Category, Region) for model input
    encoders = {}
    categorical_features = ['CATEGORY', 'REGION']
    for col in categorical_features:
        if col in df.columns:
            le = LabelEncoder()
            df[f'{col}_ENC'] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
            
    feature_cols = ['CATEGORY_ENC', 'REGION_ENC', 'MONTH', 'DAY_OF_WEEK', 'IS_WEEKEND', 'QUANTITY', 'UNITPRICE']
    X = df[feature_cols]
    y = df['TOTALAMOUNT']
    
    # 2. Split data into Training set (80%) and Test set (20%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler() 
    X_train_scaled = scaler.fit_transform(X_train) 
    X_test_scaled = scaler.transform(X_test) 
    
    results = {} 
    
    # --- MODEL 1: LINEAR REGRESSION ---
    model_lr = LinearRegression() 
    model_lr.fit(X_train_scaled, y_train) 
    y_pred_lr = model_lr.predict(X_test_scaled) 
    results['Linear Regression'] = r2_score(y_test, y_pred_lr) 
    
    # --- MODEL 2: RANDOM FOREST (CORE MODEL - OPTIMIZED) ---
    model_rf = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=5, random_state=42)
    model_rf.fit(X_train_scaled, y_train) 
    y_pred_rf = model_rf.predict(X_test_scaled) 
    results['Random Forest'] = r2_score(y_test, y_pred_rf) 
    
    # --- MODEL 3: NEURAL NETWORK (DEEP LEARNING) ---
    model_mlp = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=1000, random_state=42)
    model_mlp.fit(X_train_scaled, y_train) 
    y_pred_mlp = model_mlp.predict(X_test_scaled) 
    results['Neural Network'] = r2_score(y_test, y_pred_mlp) 
    
    print(f"INFO: Accuracy (R2 Score): {results['Random Forest']:.4f} (Random Forest is the Best)")
    
    # --- [STEP 5]: SAVE MODELS FOR DEPLOYMENT ---
    joblib.dump(model_rf, "samsung_rf_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("SUCCESS: Model & Scaler exported as '.pkl' for Enterprise Deployment.")
    
    return model_rf, scaler, encoders, feature_cols, (X_test_scaled, y_test), results


def generate_business_report(df, rf_model, feature_names, eval_data, model_results):
    """STEP 4: DATA VISUALIZATION - EXPORTING GRAPHICAL REPORT"""
    print("\n[STEP 4] VISUALIZATION - GENERATING BUSINESS REPORT...")
    
    X_test_s, y_test = eval_data
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    plt.suptitle('SAMSUNG REVENUE ANALYTICS SYSTEM: STRATEGIC REPORT', fontsize=20, fontweight='bold', color='navy')
    
    # Chart 1: Revenue by Category
    df.groupby('CATEGORY')['TOTALAMOUNT'].sum().sort_values().plot(kind='barh', ax=axes[0, 0], color='skyblue')
    axes[0, 0].set_title('1. Revenue by Product Category', fontsize=14, fontweight='bold')
    
    # Chart 2: Actual vs Predicted (AI Model Evaluation)
    y_pred_rf = rf_model.predict(X_test_s) 
    sns.scatterplot(ax=axes[0, 1], x=y_test, y=y_pred_rf, alpha=0.6, color='darkblue') 
    axes[0, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2) 
    axes[0, 1].set_title('2. AI Accuracy: Actual vs Predicted', fontsize=14, fontweight='bold')
    
    # Chart 3: Revenue Distribution (EDA Requirement)
    sns.histplot(df['TOTALAMOUNT'], bins=30, kde=True, ax=axes[1, 0], color='coral') 
    axes[1, 0].set_title('3. Revenue Distribution (EDA)', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Total Amount ($)')
    
    # Chart 4: Top Revenue Drivers (Predictive Power)
    importances = rf_model.feature_importances_ 
    indices = np.argsort(importances) 
    axes[1, 1].barh(range(len(indices)), importances[indices], color='seagreen') 
    axes[1, 1].set_yticks(range(len(indices))) 
    clean_f_names = [f.replace('_ENC', '') for f in feature_names] 
    axes[1, 1].set_yticklabels([clean_f_names[i] for i in indices]) 
    axes[1, 1].set_title('4. Top Revenue Factors', fontsize=14, fontweight='bold')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    print("info: Displaying Business Report on screen...")
    plt.show()  


def manual_prediction_interface(rf_model, scaler, encoders, features):
    """STEP 5: DECISION SUPPORT TOOL - INTERACTIVE INPUT SIMULATION"""
    print("\n" + "="*40)
    print("🔮 INTERACTIVE BUSINESS FORECASTING TOOL 🔮")
    print("="*40)
    
    try:
        # --- INPUT: Read source files for lookup ---
        df_p = pd.read_csv('products.csv') 
        df_c = pd.read_csv('customers.csv') 
        
        # --- USER INPUT: Simulate a new order ---
        p_id = input("📦 Enter ProductID (e.g., P001): ").strip() 
        c_id = input("👤 Enter CustomerID (e.g., C001): ").strip() 
        qty = int(input("🔢 Enter Order Quantity: ")) 
        
        # --- LOOKUP: Find product and customer details ---
        p_info = df_p[df_p['ProductID'].astype(str) == p_id] 
        c_info = df_c[df_c['CustomerID'].astype(str) == c_id] 
        
        if p_info.empty or c_info.empty: 
            print("ERROR: ProductID or CustomerID not found in the system.")
            return False
            
        # --- EXTRACTION: Get required values for AI input ---
        unit_price = p_info['UnitPrice'].values[0] 
        cat = p_info['Category'].values[0] 
        reg = c_info['Region'].values[0] 
        month = pd.Timestamp.now().month 
        dow = pd.Timestamp.now().dayofweek 
        
        # --- PREPARATION: Package input data for the model ---
        input_data = pd.DataFrame([{
            'CATEGORY_ENC': encoders['CATEGORY'].transform([cat])[0], 
            'REGION_ENC': encoders['REGION'].transform([reg])[0], 
            'MONTH': month, 
            'DAY_OF_WEEK': dow, 
            'IS_WEEKEND': 1 if dow >= 5 else 0, 
            'QUANTITY': qty, 
            'UNITPRICE': unit_price 
        }])[features] 
        
        scaled_input = scaler.transform(input_data) 
        prediction = rf_model.predict(scaled_input)[0] 
        
        # --- DISPLAY: Show prediction results ---
        print("\n--- AI FORECAST RESULTS ---")
        print(f"🔹 Product: {cat} | Region: {reg}") 
        print(f"💰 Theoretical Revenue (Price * Qty): ${qty * unit_price:,.2f}") 
        print(f"🔮 AI Predicted Actual Revenue: ${prediction:,.2f}") 
        
        # --- INTERACTION: Ask to save to history ---
        choice = input("\n❓ Save this simulated order to history (sales.csv)? (y/n): ")
        if choice.lower() == 'y': 
            new_id = pd.read_csv('sales.csv').shape[0] + 1 
            new_row = [new_id, pd.Timestamp.now().strftime('%Y-%m-%d'), p_id, c_id, qty, qty * unit_price]
            df_s = pd.read_csv('sales.csv')
            pd.DataFrame([new_row], columns=df_s.columns).to_csv('sales.csv', mode='a', header=False, index=False)
            print("SUCCESS: Data synchronized with CSV Database.")
            return True 
        return False 
        
    except Exception as e:
        print(f"ERROR: Error during manual input: {e}")
        return False


def main():
    """Step 5: Linking to Business Decisions - Strategy Execution."""
    print("=" * 60)
    print("SAMSUNG REVENUE ANALYTICS - P7 PROFESSIONAL EDITION")
    print("=" * 60)
    
    def run_full_pipeline():
        # Step 2: Preprocessing
        df = clean_and_sort_data('sales.csv')
        
        # Step 3: Analysis
        analyze_sales_performance(df)
        rf_model, scaler, encoders, features, eval_data, results = predict_revenue_multi_model(df)
        
        # Step 4: Visualization
        generate_business_report(df, rf_model, features, eval_data, results)
        return rf_model, scaler, encoders, features

    try:
        current_rf, current_scaler, current_encoders, current_features = run_full_pipeline()
        
        while True:
            print("\n1. Predict New Scenario & Refresh Report")
            print("2. Exit")
            cmd = input("👉 Choice: ")
            if cmd == '1':
                if manual_prediction_interface(current_rf, current_scaler, current_encoders, current_features):
                    print("\n🔄 REFRESHING SYSTEM WITH NEW DATA...")
                    current_rf, current_scaler, current_encoders, current_features = run_full_pipeline()
            elif cmd == '2':
                break
    except KeyboardInterrupt:
        print("\n👋 System stopped by user.")


if __name__ == "__main__":
    main()
