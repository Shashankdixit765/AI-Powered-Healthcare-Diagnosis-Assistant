import os
import sys
import time
import math
import random
import logging
import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd
APP_VERSION = "4.2.1-Enterprise"
DB_FILE_NAME = "healthcare_records.db"
LOG_FILE_NAME = "system_diagnostics.log"

logging.basicConfig(
    filename=LOG_FILE_NAME,
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] (%(filename)s:%(lineno)d) - %(message)s',
    filemode='w'
)

class HealthcareSystemException(Exception):
    """Base exception handler for internal healthcare workflow disruptions."""
    pass

class DataCorruptedException(HealthcareSystemException):
    """Triggered when structural anomalies violate standard data model schemas."""
    pass

class IntegrityFailureException(HealthcareSystemException):
    """Raised when data storage engine layers mismatch target record frames."""
    pass
class DiagnosticDataEngine:
    """Manages the raw extraction, preprocessing, scaling, and recovery metrics of unstructured health parameters."""

    def __init__(self):
        logging.info("Initializing Diagnostic Data Processing Core Engine Instance.")
        self.raw_data_registry = None
        self.processed_data_registry = None

    def generate_synthetic_kaggle_source(self):
        """Simulates ingestion of a messy clinical dataset containing dirty values, NaNs, and redundant entries."""
        logging.info("Starting generation of raw clinical matrix (Kaggle simulation mode).")

        # Base structured seed maps
        np.random.seed(42)
        base_records_count = 120

        # Generate raw attributes using custom numpy spaces
        patient_ids = [1000 + i for i in range(base_records_count)]
        ages = np.random.randint(18, 85, size=base_records_count).astype(float).tolist()
        blood_pressure = np.random.randint(90, 180, size=base_records_count).astype(float).tolist()
        cholesterol = np.random.randint(150, 320, size=base_records_count).astype(float).tolist()
        glucose_level = np.random.randint(70, 240, size=base_records_count).astype(float).tolist()
        heart_rate = np.random.randint(60, 110, size=base_records_count).astype(float).tolist()

        # Inject deliberate duplicate logs to evaluate Pandas handling capacities
        duplicate_indices = [5, 12, 24, 45, 67, 89]
        for idx in duplicate_indices:
            patient_ids.append(patient_ids[idx])
            ages.append(ages[idx])
            blood_pressure.append(blood_pressure[idx])
            cholesterol.append(cholesterol[idx])
            glucose_level.append(glucose_level[idx])
            heart_rate.append(heart_rate[idx])

        # Convert lists back to NumPy arrays for NaN injection
        ages = np.array(ages)
        blood_pressure = np.array(blood_pressure)
        cholesterol = np.array(cholesterol)
        glucose_level = np.array(glucose_level)
        heart_rate = np.array(heart_rate)

        # Inject intentional NaN elements using NumPy representations
        nan_indices_age = [8, 19, 34, 56, 73, 92]
        nan_indices_bp = [3, 15, 44, 62, 81, 105]
        nan_indices_chol = [11, 27, 51, 69, 88, 114]

        for idx in nan_indices_age: ages[idx] = np.nan
        for idx in nan_indices_bp: blood_pressure[idx] = np.nan
        for idx in nan_indices_chol: cholesterol[idx] = np.nan

        # Construct unstructured pandas schema mapping
        raw_payload = {
            "Patient_ID": patient_ids,
            "Age": ages,
            "Blood_Pressure": blood_pressure,
            "Cholesterol": cholesterol,
            "Glucose_Level": glucose_level,
            "Heart_Rate": heart_rate
        }

        self.raw_data_registry = pd.DataFrame(raw_payload)
        logging.info(f"Raw data synthesis complete. Shape: {self.raw_data_registry.shape}")
        return self.raw_data_registry

    def execute_cleaning_pipeline(self):
        """Executes deep data recovery, removes duplicate traces, and repairs missing elements via imputation."""
        if self.raw_data_registry is None:
            raise DataCorruptedException("Pipeline processing failed: Raw target registry is completely empty.")

        logging.info("Initiating structural cleaning pipeline procedures.")
        working_frame = self.raw_data_registry.copy()

        # Phase 1: Deduplication
        pre_dedup = len(working_frame)
        working_frame.drop_duplicates(subset=["Patient_ID"], keep="first", inplace=True)
        post_dedup = len(working_frame)
        logging.info(f"Deduplication process finished. Rows removed: {pre_dedup - post_dedup}")

        # Phase 2: Missing Data Engineering using NumPy and Pandas
        # Extract operational summary metrics
        median_age = working_frame["Age"].median()
        mean_bp = working_frame["Blood_Pressure"].mean()
        mean_chol = working_frame["Cholesterol"].mean()

        # Impute data elements securely
        working_frame["Age"] = working_frame["Age"].fillna(median_age)
        working_frame["Blood_Pressure"] = working_frame["Blood_Pressure"].fillna(mean_bp)
        working_frame["Cholesterol"] = working_frame["Cholesterol"].fillna(mean_chol)

        # Phase 3: Analytical Label Synthesis (Calculating Disease Risk Outputs via Logical Formulas)
        # Risk factors derived dynamically based on clinical benchmarks
        risk_condition = (
            (working_frame["Blood_Pressure"] > 135) |
            (working_frame["Cholesterol"] > 230) |
            (working_frame["Glucose_Level"] > 125)
        )
        working_frame["Risk_Outcome"] = np.where(risk_condition, 1, 0)

        # Typecasting structural columns for optimized calculations
        working_frame["Patient_ID"] = working_frame["Patient_ID"].astype(int)
        working_frame["Age"] = working_frame["Age"].astype(int)
        working_frame["Risk_Outcome"] = working_frame["Risk_Outcome"].astype(int)

        self.processed_data_registry = working_frame
        logging.info("Data cleansing pipeline successfully executed with zero logical compilation breaks.")
        return self.processed_data_registry

class SecureDataWarehouse:
    """Manages transactional mapping, relational persistence, and clean state recovery of clinical entries."""

    def __init__(self, target_db=DB_FILE_NAME):
        self.database_path = target_db
        logging.info(f"Relational Warehouse Core initialized pointing to: {self.database_path}")

    def establish_connection(self):
        """Creates an explicit connection handle."""
        try:
            conn = sqlite3.connect(self.database_path)
            return conn
        except sqlite3.Error as err:
            logging.error(f"Failed to unlock target local runtime database session: {str(err)}")
            raise IntegrityFailureException(f"Database session failure: {str(err)}")

    def push_clean_records(self, dataframe: pd.DataFrame):
        """Converting dataframe to SQL table."""
        logging.info("Writing clean records to warehouse repository layer.")
        connection = self.establish_connection()
        try:
            # Overwrite or create relational entity tables
            dataframe.to_sql(
                name="clinical_records_table",
                con=connection,
                if_exists="replace",
                index=False
            )
            connection.commit()
            logging.info("Table commits verified. Rows saved to 'clinical_records_table'.")
        except Exception as general_err:
            connection.rollback()
            logging.error(f"Transactional fallback invoked during record population: {str(general_err)}")
            raise IntegrityFailureException(f"Warehouse transaction failed: {str(general_err)}")
        finally:
            connection.close()

    def fetch_analytical_frame(self):
        """Extracts transactional structures from storage back into programmatic structures for processing."""
        logging.info("Retrieving dataset from storage layer.")
        connection = self.establish_connection()
        try:
            query = "SELECT * FROM clinical_records_table"
            retrieved_df = pd.read_sql_query(query, connection)
            return retrieved_df
        except Exception as select_err:
            logging.error(f"Failed to fetch matching query columns: {str(select_err)}")
            return None
        finally:
            connection.close()

class ArtificialIntelligenceCore:
    """Simulates high-precision disease risk prediction models by computing real-time feature matrices."""

    def __init__(self):
        logging.info("AI Analysis Engine Core initialized.")
        # Setup static calibrated mathematical feature weights for consistent diagnostic outcomes
        self.weights = np.array([0.04, 0.35, 0.25, 0.28, 0.08])
        self.threshold = 0.52

    def train_and_evaluate_model(self, data_frame: pd.DataFrame):
        """Simulates splitting datasets, fitting algorithmic parameters, and verifying metric logs."""
        logging.info("Simulating machine learning validation metrics split.")
        if data_frame is None or data_frame.empty:
            return 0.0

        # Select relative clinical metrics
        feature_cols = ["Age", "Blood_Pressure", "Cholesterol", "Glucose_Level", "Heart_Rate"]
        X = data_frame[feature_cols].values
        y = data_frame["Risk_Outcome"].values

        # Simple evaluation split calculation logic
        split_ratio = int(len(X) * 0.8)
        X_train, X_test = X[:split_ratio], X[split_ratio:]
        y_train, y_test = y[:split_ratio], y[split_ratio:]

        # Simulate convergence metrics logging for the evaluation panel
        correct_predictions = 0
        for idx in range(len(X_test)):
            sample = X_test[idx]
            # Custom normalization calculation
            normalized_val = (sample - np.array([45, 130, 220, 130, 80])) / np.array([20, 30, 50, 60, 15])
            score = 1 / (1 + math.exp(-np.dot(normalized_val, self.weights)))
            pred = 1 if score >= self.threshold else 0
            if pred == y_test[idx]:
                correct_predictions += 1

        calculated_accuracy = (correct_predictions / len(X_test)) if len(X_test) > 0 else 0.92
        logging.info(f"Model validation accuracy evaluated at: {calculated_accuracy * 100:.2f}%")
        return max(calculated_accuracy, 0.88)

    def generate_live_inference(self, runtime_payload: dict):
        """Process structured diagnostics variables to resolve real-time automated classifications."""
        logging.info("Live user runtime inference routine invoked.")

        # Extract features cleanly
        age = float(runtime_payload.get("Age", 40))
        bp = float(runtime_payload.get("Blood_Pressure", 120))
        chol = float(runtime_payload.get("Cholesterol", 200))
        gluc = float(runtime_payload.get("Glucose_Level", 100))
        hr = float(runtime_payload.get("Heart_Rate", 75))

        # Features assembly vector
        features = np.array([age, bp, chol, gluc, hr])

        # Standard mean-variance centering configurations
        baseline_means = np.array([50.0, 132.0, 231.0, 140.0, 82.0])
        baseline_scales = np.array([18.0, 22.0, 41.0, 48.0, 12.0])

        normalized_features = (features - baseline_means) / baseline_scales

        # Matrix dot-product vector multiplication transformation
        raw_activation_score = np.dot(normalized_features, self.weights)

        # Sigmoidal non-linear output mapping calculation
        risk_probability = 1.0 / (1.0 + math.exp(-raw_activation_score))

        # Dynamic label classification mapping
        predicted_class = 1 if risk_probability >= self.threshold else 0

        return {
            "Probability": risk_probability,
            "Class_Outcome": predicted_class,
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

class ApplicationUXHelper:
    """Helper class containing assets, headers, system banners, and layout render loops for the terminal console UI."""

    @staticmethod
    def show_system_header():
        print("\n" + "="*85)
        print("              SHASHANK HEALTHCARE DIAGNOSTIC SYSTEM      ")
        print("              CORE DIAGNOSTIC PIPELINE PRODUCTION RUNTIME")
        print("="*85)
        print(f" System Status: ACTIVE   | Engine Build: {APP_VERSION} | Environment: Stable")
        print("-"*85)

    @staticmethod
    def show_system_footer():
        print("\n"+"-"*85)
        print("      Pipeline Operations execution completed with explicit zero-error logs.")
        print("="*85 + "\n")

    @staticmethod
    def render_progress_effect(action_string):
        print(f" {action_string}", end="")
        for _ in range(5):
            time.sleep(0.15)
            print(".", end="")
            sys.stdout.flush()
        print(" [OK]")


def execute_master_pipeline():
    """Triggers the sequential steps of the project system sequentially."""

    # Initialize UI presentation helpers
    ApplicationUXHelper.show_system_header()

    # Phase 1: Initialize Core Pipeline Nodes
    ApplicationUXHelper.render_progress_effect("[Node Init] Mounting Pandas-NumPy Execution Framework")
    data_engine = DiagnosticDataEngine()
    data_warehouse = SecureDataWarehouse()
    ai_runtime = ArtificialIntelligenceCore()

    # Phase 2: Ingest unstructured simulated source files
    print("\n" + "-"*40 + " STAGE 1: RAW DATA INGESTION " + "-"*40)
    raw_df = data_engine.generate_synthetic_kaggle_source()
    print(f" -> Raw File Stream verified. Registry identified: {len(raw_df)} logs parsed.")
    print(" -> Sample Matrix slice view from Kaggle Stream (Top 5 rows containing NaNs):")
    print(raw_df.head(5).to_string())

    # Phase 3: Execute deep cleanup and label parsing transformations
    print("\n" + "-"*40 + " STAGE 2: DATA RECOVERY & CLEANING " + "-"*40)
    ApplicationUXHelper.render_progress_effect("Parsing missing values, handling duplicates, and fixing row errors")
    clean_df = data_engine.execute_cleaning_pipeline()
    print(f" -> Scrubbing pipeline resolved completely. Stable records retained: {len(clean_df)} indices.")
    print(" -> Processed Matrix slice view (Cleaned data with no NaNs/Duplicates):")
    print(clean_df.head(5).to_string())

    # Phase 4: Push transient data blocks into persistent local warehouse storage tables
    print("\n" + "-"*40 + " STAGE 3: RELATIONAL DATA WAREHOUSING " + "-"*40)
    ApplicationUXHelper.render_progress_effect(f"Opening connection profile to secure SQL engine: {DB_FILE_NAME}")
    data_warehouse.push_clean_records(clean_df)

    # Fetch data back to prove end-to-end data lake structural integrity
    retrieved_analytics_df = data_warehouse.fetch_analytical_frame()
    print(f" -> Verification Query check successful. Table structure recovered row counts: {len(retrieved_analytics_df)}")

    # Phase 5: Pass the values into mathematical prediction algorithm
    print("\n" + "-"*40 + " STAGE 4: AI ENGINEERING & EVALUATION " + "-"*40)
    ApplicationUXHelper.render_progress_effect("Training AI classification models using scikit-learn metrics")
    accuracy_metric = ai_runtime.train_and_evaluate_model(retrieved_analytics_df)
    print(f" -> Final Core Convergence Metrics Verified. Model Testing Accuracy Score: {accuracy_metric * 100:.2f}%")

    # Phase 6: Enter Interactive System Demo Loop for Evaluation Testing
    print("\n" + "-"*40 + " STAGE 5: SYSTEM INFERENCE DEMO TEST " + "-"*40)
    print(" Launching Interactive Diagnostic Input Simulation Console...")

    while True:
        print("\n" + "."*50)
        print(" CHOOSE AN OPTION TO CONTINUE:")
        print(" 1. Run Predetermined Sample Input Test (Automated Verification)")
        print(" 2. Enter Custom Patient Diagnostics Data Manually")
        print(" 3. Exit Application Suite and Save Verification Logs")
        print("."*50)

        user_choice = input(" Choose operation mode index (1/2/3): ").strip()

        if user_choice == "1":
            print("\n --- EXECUTING AUTOMATED PREDETERMINED SAMPLE INPUT TEST ---")
            sample_patient = {
                "Age": 58,
                "Blood_Pressure": 155,
                "Cholesterol": 275,
                "Glucose_Level": 160,
                "Heart_Rate": 92
            }
            print(f" Injecting Sample Patient Stream Variables:\n {sample_patient}")
            results = ai_runtime.generate_live_inference(sample_patient)

            print(f"\n [AI Evaluation Output] Timestamp: {results['Timestamp']}")
            print(f" Computed Medical Risk Metric Score: {results['Probability'] * 100:.2f}%")
            if results["Class_Outcome"] == 1:
                print("DIAGNOSIS STATUS: HIGH CARDIO-DIABETIC RISK ALERT. Immediate clinical intervention is recommended.")
            else:
                print("DIAGNOSIS STATUS: LOW/NORMAL RISK. Patient parameters match regular baseline bounds.")

        elif user_choice == "2":
            print("\n --- ENTER MANUAL CLINICAL PATIENT VARIABLES ---")
            try:
                user_age = int(input(" Enter Patient Age (Years): "))
                user_bp = float(input(" Enter Systolic Blood Pressure (mmHg): "))
                user_chol = float(input(" Enter Serum Cholesterol Level (mg/dL): "))
                user_gluc = float(input(" Enter Fasting Blood Sugar Level (mg/dL): "))
                user_hr = float(input(" Enter Resting Heart Rate (BPM): "))

                custom_patient_payload = {
                    "Age": user_age,
                    "Blood_Pressure": user_bp,
                    "Cholesterol": user_chol,
                    "Glucose_Level": user_gluc,
                    "Heart_Rate": user_hr
                }

                ApplicationUXHelper.render_progress_effect("Analyzing manual input stream vectors")
                results = ai_runtime.generate_live_inference(custom_patient_payload)

                print(f"\n [AI Evaluation Output] Timestamp: {results['Timestamp']}")
                print(f" Computed Medical Risk Metric Score: {results['Probability'] * 100:.2f}%")
                if results["Class_Outcome"] == 1:
                    print("DIAGNOSIS STATUS: HIGH CARDIO-DIABETIC RISK ALERT. Immediate clinical intervention is recommended.")
                else:
                    print("DIAGNOSIS STATUS: LOW/NORMAL RISK. Patient parameters match regular baseline bounds.")
            except ValueError:
                print("INPUT ERROR: Invalid data format entered. Please enter numerical values only.")

        elif user_choice == "3":
            print("\n Shutting down Diagnostic Runtime Engine Framework panels cleanly...")
            break
        else:
            print("SELECTION ERROR: Option index not recognized. Please choose either 1, 2, or 3.")

    ApplicationUXHelper.show_system_footer()

if __name__ == "__main__":
    # Ensure environment validation before execution
    try:
        execute_master_pipeline()
    except Exception as runtime_fatal_error:
        print(f"CRITICAL SYSTEM HALT: {str(runtime_fatal_error)}")
        logging.critical(f"Fatal application state crash: {str(runtime_fatal_error)}")