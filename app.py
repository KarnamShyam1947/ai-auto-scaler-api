import yaml
import logging
from flask import Flask
from flask_cors import CORS
from flask_restx import Api, Resource, Namespace, reqparse
from lib.inference_service import AutoscalerPredictor
from lib.prometheus_collector import PrometheusCollector

app = Flask(__name__)

CORS(app)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load configuration from config.yml
with open('config.yml', 'r') as f:
    config = yaml.safe_load(f)

predict_parser = reqparse.RequestParser()
predict_parser.add_argument('url', type=str, location='json', required=True, help='Prometheus URL')
predict_parser.add_argument('job_name', type=str, location='json', required=True, help='Prometheus job name')
predict_parser.add_argument('application_name', type=str, location='json', required=True, help='Application name')

# Extract config values
prometheus_config = config['prometheus']
model_config = config['model']


# Create collector from config
collector = PrometheusCollector(
    prometheus_url=prometheus_config['url'],
    job_name=prometheus_config['job_name'],
    application_name=prometheus_config['application_name']
)

# Create predictor from config
predictor = AutoscalerPredictor(
    model_path=model_config['path'],
    scaler_path=model_config['scaler_path'],
    feature_columns_path=model_config['feature_columns_path'],
    model_config_path=model_config['config_path'],
    collector=collector
)

api = Api(
    app,
    version='1.0',
    title='AI Autoscaler API',
    description='AI Autoscaler API',
    doc='/doc',
    validate=True
)

predict_namespace = Namespace('Predict', description='Prediction operations', path='/predict')

@predict_namespace.route('/')
class Predict(Resource):
    def get(self):
        # Make prediction using pre-initialized predictor
        logger.info("Handling GET prediction request")
        metrics_df = predictor.collector.collect_all_metrics(duration_minutes=prometheus_config['duration_minutes'])
        result = predictor.predict_with_details(metrics_df)
        logger.info(f"Current Metrics: {result['current_metrics']}")
        logger.info(f"Prediction result: {result['predicted_replicas']} replicas")
        
        return result

    @predict_namespace.expect(predict_parser)
    def post(self):
        args = predict_parser.parse_args()
        url = args['url']
        job_name = args['job_name']
        application_name = args['application_name']
        
        logger.info(f"Handling POST prediction request for {application_name} at {url}")
        
        # Create collector
        collector = PrometheusCollector(
            prometheus_url=url,
            job_name=job_name,
            application_name=application_name
        )
        
        # Create predictor
        predictor = AutoscalerPredictor(
            model_path=model_config['path'],
            scaler_path=model_config['scaler_path'],
            feature_columns_path=model_config['feature_columns_path'],
            model_config_path=model_config['config_path'],
            collector=collector
        )
        
        # Make prediction
        result = predictor.predict_with_details(collector.collect_all_metrics(duration_minutes=prometheus_config['duration_minutes']))
        logger.info(f"Current Metrics: {result['current_metrics']}")
        logger.info(f"Prediction result: {result['predicted_replicas']} replicas")
        
        return result

api.add_namespace(predict_namespace)

if __name__ == '__main__':
    app.run(debug=True)
