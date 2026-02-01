"""
AI Inference Service for K8s Autoscaling
Makes predictions using trained model and Prometheus data
"""

import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
from datetime import datetime
import sys
import os
import logging

logger = logging.getLogger(__name__)

# Import the collector
sys.path.append(os.path.dirname(__file__))
from prometheus_collector import PrometheusCollector


class AutoscalerPredictor:
    """Prediction service for optimal replica count"""
    
    def __init__(self, model_path, scaler_path, feature_columns_path, model_config_path, collector: PrometheusCollector):
        """Load trained model"""
        logger.info("📦 Loading model...")
        
        try:
            self.model = load_model(model_path)
            self.scaler = joblib.load(scaler_path)
            self.feature_columns = joblib.load(feature_columns_path)
            self.model_config = joblib.load(model_config_path)
            self.sequence_length = self.model_config['sequence_length']
            self.collector = collector
            
            logger.info("✅ Model loaded successfully")
            logger.info(f"   Sequence length: {self.sequence_length}")
            logger.info(f"   Features: {self.feature_columns}")
            
        except Exception as e:
            logger.error(f"❌ Error loading model: {e}")
            logger.error("\nPlease train the model first:")
            logger.error("  python 2_train_model.py")
            raise

    def pad_sequence_to_length(self, data):
        # data: numpy array shape (n_rows, n_features)
        n_rows, n_features = data.shape
        
        if n_rows >= self.sequence_length:
            return data[-self.sequence_length:]
        
        # PRE-PADDING with zeros (missing data at the beginning)
        missing = self.sequence_length - n_rows
        pad = np.zeros((missing, n_features))
        return np.vstack((pad, data))
    
    def predict(self, metrics_df):
        """
        Predict optimal replica count
        
        Args:
            metrics_df: DataFrame with metrics
                       Must have columns defined in self.feature_columns
        
        Returns:
            int: Predicted replica count (2-10)
        """
        # Check columns
        missing_cols = set(self.feature_columns) - set(metrics_df.columns)
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        
        # Get feature data
        recent_data = metrics_df[self.feature_columns]
        
        # Ensure correct sequence length (pad or truncate)
        processed_data = self.pad_sequence_to_length(recent_data.values)
        
        # Scale
        scaled_data = self.scaler.transform(processed_data)
        
        # Log some debug info about the input
        logger.info(f"Input sequence summary (last 5 points):\n{recent_data.tail(5)}")
        
        # Reshape for LSTM: (1, sequence_length, n_features)
        X = scaled_data.reshape(1, self.sequence_length, len(self.feature_columns))
        
        # Predict
        prediction = self.model.predict(X, verbose=0)[0][0]
        
        # Round and clip to valid range
        replicas = int(np.clip(np.round(prediction), 2, 10))
        
        return replicas
    
    def predict_with_details(self, metrics_df):
        """
        Predict with additional details
        
        Returns:
            dict with prediction, confidence, and metrics summary
        """
        replicas = self.predict(metrics_df)
        
        # Get current metrics
        latest = metrics_df.iloc[-1]
        
        # Calculate confidence based on metric stability
        recent_cpu = metrics_df['cpu_usage'].tail(10)
        cpu_std = recent_cpu.std()
        confidence = max(0, min(1, 1 - (cpu_std / 50)))  # Higher std = lower confidence
        
        result = {
            'predicted_replicas': replicas,
            'confidence': confidence,
            'current_metrics': {
                'cpu_usage': round(latest['cpu_usage'], 2),
                'memory_usage': round(latest['memory_usage'], 2),
                'request_rate': round(latest['request_rate'], 2),
                'response_time_ms': round(latest['response_time_ms'], 2)
            },
            'timestamp': datetime.now().isoformat()
        }
        
        return result


def test_prediction():
    """Test the predictor with sample data"""
    
    print("\n" + "="*60)
    print("Testing Predictor")
    print("="*60)
    
    # Create predictor
    predictor = AutoscalerPredictor()
    
    # Create sample data (30 minutes)
    sample_data = {
        'cpu_usage': np.random.normal(65, 10, 45),
        'memory_usage': np.random.normal(60, 8, 45),
        'request_rate': np.random.normal(650, 100, 45),
        'response_time_ms': np.random.normal(400, 50, 45),
        'hour': [14] * 45,
        'day_of_week': [2] * 45
    }
    
    metrics_df = pd.DataFrame(sample_data)
    
    # Predict
    result = predictor.predict_with_details(metrics_df)
    
    print("\n📊 Prediction Result:")
    print(f"   Predicted Replicas: {result['predicted_replicas']}")
    print(f"   Confidence: {result['confidence']:.2%}")
    print(f"\n📈 Current Metrics:")
    for key, value in result['current_metrics'].items():
        print(f"   {key}: {value}")
    
    return result


def predict_from_prometheus(predictor):
    """Get prediction using live Prometheus data"""
    
    print("\n" + "="*60)
    print("Live Prediction from Prometheus")
    print("="*60)

    
    # Collect recent metrics
    metrics_df = predictor.collector.collect_all_metrics(duration_minutes=30)
    
    if metrics_df.empty:
        logger.error("❌ No metrics collected")
        return None
    
    # Make prediction
    result = predictor.predict_with_details(metrics_df)
    
    print("\n" + "="*60)
    print("🎯 PREDICTION RESULT")
    print("="*60)
    print(f"⏰ Time: {result['timestamp']}")
    print(f"\n🎲 Predicted Replicas: {result['predicted_replicas']}")
    print(f"📊 Confidence: {result['confidence']:.1%}")
    
    print(f"\n📈 Current Metrics:")
    metrics = result['current_metrics']
    print(f"   CPU Usage:       {metrics['cpu_usage']:.1f}%")
    print(f"   Memory Usage:    {metrics['memory_usage']:.1f}%")
    print(f"   Request Rate:    {metrics['request_rate']:.0f} req/s")
    print(f"   Response Time:   {metrics['response_time_ms']:.0f} ms")
    
    print("="*60)
    
    return result


def main():
    """Main entry point"""
    
    print("\n" + "="*60)
    print("AI Autoscaler - Inference Service")
    print("="*60)
    
    print("\nOptions:")
    print("1. Test with sample data")
    print("2. Predict from Prometheus (default config)")
    print("3. Predict from Prometheus (custom config)")
    
    choice = input("\nEnter choice (1 or 2 or 3): ").strip()
    
    if choice == '1':
        test_prediction()
    
    elif choice == '2':
        predictor = AutoscalerPredictor()
        
        predict_from_prometheus(predictor)
    
    elif choice == '3':
        model_path = input("Model path[artifacts/autoscaler_model.keras]: ").strip() or 'artifacts/autoscaler_model.keras'
        scalar_path = input("Scalar path[artifacts/scaler.pkl]: ").strip() or 'artifacts/scaler.pkl'
        feature_columns_path = input("Feature columns path[artifacts/feature_columns.pkl]: ").strip() or 'artifacts/feature_columns.pkl'
        config_path = input("Config path[artifacts/model_config.pkl]: ").strip() or 'artifacts/model_config.pkl'

        url = input("URL[http://localhost:9090]: ").strip() or 'http://localhost:9090'
        job_name = input("Job name[MyAppMetrics]: ").strip() or 'MyAppMetrics'
        app_name = input("App name[My Spring Boot Application]: ").strip() or 'My Spring Boot Application'
        
        collector = PrometheusCollector(url, job_name, app_name)

        predictor = AutoscalerPredictor(model_path, scalar_path, feature_columns_path, config_path, collector)
        
        predict_from_prometheus(predictor)
    
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()
