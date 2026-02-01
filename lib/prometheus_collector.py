"""
Prometheus Data Collector for Spring Boot Application
Collects metrics from Prometheus for AI model training
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import logging

logger = logging.getLogger(__name__)


class PrometheusCollector:
    """Collect metrics from Prometheus API"""
    
    def __init__(self, prometheus_url, job_name, application_name):
        self.base_url = prometheus_url.rstrip('/')
        self.api_url = f"{self.base_url}/api/v1"
        self.job_name = job_name
        self.application_name = application_name
        self._test_connection()
    
    def _test_connection(self):
        """Test Prometheus connection"""
        try:
            response = requests.get(f"{self.api_url}/query", 
                                  params={'query': 'up'}, 
                                  timeout=5)
            if response.status_code == 200:
                logger.info(f"✅ Connected to Prometheus: {self.base_url}")
            else:
                logger.warning(f"⚠️  Prometheus returned status: {response.status_code}")
        except Exception as e:
            logger.error(f"❌ Cannot connect to Prometheus: {e}")
            raise
    
    def query_range(self, query, start_time, end_time, step='1m'):
        """Execute Prometheus range query"""
        params = {
            'query': query,
            'start': start_time.timestamp() if isinstance(start_time, datetime) else start_time,
            'end': end_time.timestamp() if isinstance(end_time, datetime) else end_time,
            'step': step
        }
        
        try:
            response = requests.get(f"{self.api_url}/query_range", 
                                  params=params, 
                                  timeout=30)
            response.raise_for_status()
            data = response.json()
            
            if data['status'] == 'success' and data['data']['result']:
                return data['data']['result'][0]['values']
            return []
            
        except Exception as e:
            logger.error(f"Error querying Prometheus: {e}")
            return []
    
    def get_cpu_usage(self, start_time=None, end_time=None, duration_minutes=30):
        """Get CPU usage percentage"""
        if end_time is None:
            end_time = datetime.now()
        if start_time is None:
            start_time = end_time - timedelta(minutes=duration_minutes)
        
        # For Spring Boot app - process CPU usage (returns value between 0 and 1)
        # Try different query formats
        queries = [
            # Spring Boot actuator process_cpu_usage
            f'avg(process_cpu_usage{{job="{self.job_name}",application="{self.application_name}"}}) * 100',
            
            # Without application filter (if only job is set)
            f'avg(process_cpu_usage{{job="{self.job_name}"}}) * 100',
            
            # System CPU usage
            f'avg(system_cpu_usage{{job="{self.job_name}"}}) * 100',
        ]
        
        for query in queries:
            values = self.query_range(query, start_time, end_time)
            if values:
                return self._to_dataframe(values, 'cpu_usage')
        
        return pd.DataFrame()
    
    def get_memory_usage(self, start_time=None, end_time=None, duration_minutes=30):
        """Get memory usage percentage"""
        if end_time is None:
            end_time = datetime.now()
        if start_time is None:
            start_time = end_time - timedelta(minutes=duration_minutes)
        
        # JVM memory for Spring Boot
        # Note: jvm_memory_max_bytes returns -1 when max heap is not set, so we filter for > 0
        # or use jvm_memory_committed_bytes as an alternative
        queries = [
            # JVM heap memory: used / committed (committed is always positive)
            f'''
            avg(
                sum(jvm_memory_used_bytes{{job="{self.job_name}",application="{self.application_name}",area="heap"}}) by (instance)
                / 
                sum(jvm_memory_committed_bytes{{job="{self.job_name}",application="{self.application_name}",area="heap"}}) by (instance)
            ) * 100
            ''',
            
            # Without application filter: used / committed
            f'''
            avg(
                sum(jvm_memory_used_bytes{{job="{self.job_name}",area="heap"}}) by (instance)
                / 
                sum(jvm_memory_committed_bytes{{job="{self.job_name}",area="heap"}}) by (instance)
            ) * 100
            ''',
            
            # JVM heap used / max where max > 0
            f'''
            avg(
                jvm_memory_used_bytes{{job="{self.job_name}",area="heap"}}
                / 
                (jvm_memory_max_bytes{{job="{self.job_name}",area="heap"}} > 0)
            ) * 100
            ''',
            
            # Total JVM memory used / committed
            f'''
            avg(
                sum(jvm_memory_used_bytes{{job="{self.job_name}"}}) by (instance)
                / 
                sum(jvm_memory_committed_bytes{{job="{self.job_name}"}}) by (instance)
            ) * 100
            ''',
        ]
        
        for query in queries:
            values = self.query_range(query, start_time, end_time)
            if values:
                # Filter out any remaining negative or invalid values
                df = self._to_dataframe(values, 'memory_usage')
                if not df.empty:
                    df = df[df['memory_usage'] >= 0]
                    df = df[df['memory_usage'] <= 100]  # Memory % should be 0-100
                    if not df.empty:
                        return df
        
        return pd.DataFrame()
    
    def get_request_rate(self, start_time=None, end_time=None, duration_minutes=30):
        """Get HTTP request rate (requests per second)"""
        if end_time is None:
            end_time = datetime.now()
        if start_time is None:
            start_time = end_time - timedelta(minutes=duration_minutes)
        
        # Spring Boot actuator metrics
        queries = [
            # HTTP server requests (Spring Boot 3.x / Micrometer)
            f'sum(rate(http_server_requests_seconds_count{{job="{self.job_name}",application="{self.application_name}"}}[1m]))',
            
            # Without application filter
            f'sum(rate(http_server_requests_seconds_count{{job="{self.job_name}"}}[1m]))',
            
            # Tomcat requests
            f'sum(rate(tomcat_global_request_count_total{{job="{self.job_name}"}}[1m]))',
            
            # Tomcat sessions
            f'sum(rate(tomcat_sessions_created_sessions_total{{job="{self.job_name}"}}[1m]))',
        ]
        
        for query in queries:
            values = self.query_range(query, start_time, end_time)
            if values:
                return self._to_dataframe(values, 'request_rate')
        
        # If no metrics found, return empty
        logger.warning("⚠️  No request rate metrics found")
        return pd.DataFrame()
    
    def get_response_time(self, start_time=None, end_time=None, duration_minutes=30):
        """Get average response time in milliseconds"""
        if end_time is None:
            end_time = datetime.now()
        if start_time is None:
            start_time = end_time - timedelta(minutes=duration_minutes)
        
        # Spring Boot HTTP request duration
        queries = [
            # Average from histogram (Spring Boot / Micrometer)
            f'''
            (
                sum(rate(http_server_requests_seconds_sum{{job="{self.job_name}",application="{self.application_name}"}}[1m]))
                /
                sum(rate(http_server_requests_seconds_count{{job="{self.job_name}",application="{self.application_name}"}}[1m]))
            ) * 1000
            ''',
            
            # Without application filter
            f'''
            (
                sum(rate(http_server_requests_seconds_sum{{job="{self.job_name}"}}[1m]))
                /
                sum(rate(http_server_requests_seconds_count{{job="{self.job_name}"}}[1m]))
            ) * 1000
            ''',
            
            # Tomcat processing time
            f'avg(rate(tomcat_global_request_seconds_sum{{job="{self.job_name}"}}[1m]) / rate(tomcat_global_request_count_total{{job="{self.job_name}"}}[1m])) * 1000',
        ]
        
        for query in queries:
            values = self.query_range(query, start_time, end_time)
            if values:
                return self._to_dataframe(values, 'response_time_ms')
        
        print("⚠️  No response time metrics found")
        return pd.DataFrame()
    
    def _to_dataframe(self, values, column_name):
        """Convert Prometheus values to DataFrame"""
        if not values:
            return pd.DataFrame()
        
        df = pd.DataFrame(values, columns=['timestamp', column_name])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
        df[column_name] = pd.to_numeric(df[column_name], errors='coerce')
        return df
    
    def collect_all_metrics(self, start_time=None, end_time=None, duration_minutes=30):
        """
        Collect all metrics for the Spring Boot application
        
        Args:
            start_time: Start datetime (optional, defaults to now - duration_minutes)
            end_time: End datetime (optional, defaults to now)
            duration_minutes: Duration in minutes if start/end not provided
        
        Returns:
            DataFrame with columns: timestamp, cpu_usage, memory_usage, 
                                   request_rate, response_time_ms, hour, day_of_week
        """
        if end_time is None:
            end_time = datetime.now()
        if start_time is None:
            start_time = end_time - timedelta(minutes=duration_minutes)
            
        logger.info(f"📊 Collecting metrics for job={self.job_name}, application={self.application_name}")
        logger.info(f"   Time range: {start_time} to {end_time}")
        
        # Collect each metric
        cpu_df = self.get_cpu_usage(start_time, end_time)
        mem_df = self.get_memory_usage(start_time, end_time)
        req_df = self.get_request_rate(start_time, end_time)
        resp_df = self.get_response_time(start_time, end_time)
        
        # Check if we have core metrics
        if cpu_df.empty:
            logger.error("❌ No CPU metrics found!")
            return pd.DataFrame()
        
        # Start with CPU as base
        df = cpu_df.copy()
        
        # Merge memory
        if not mem_df.empty:
            df = df.merge(mem_df, on='timestamp', how='outer')
        else:
            logger.warning("⚠️  No memory metrics, using estimated values")
            df['memory_usage'] = df['cpu_usage'] * 0.85
        
        # Merge request rate
        if not req_df.empty:
            df = df.merge(req_df, on='timestamp', how='outer')
        else:
            logger.warning("⚠️  No request rate metrics, using estimated values")
            df['request_rate'] = df['cpu_usage'] * 10
        
        # Merge response time
        if not resp_df.empty:
            df = df.merge(resp_df, on='timestamp', how='outer')
        else:
            logger.warning("⚠️  No response time metrics, using estimated values")
            df['response_time_ms'] = 200 + df['cpu_usage'] * 5
        
        # Add time features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        
        # Clean up
        df = df.sort_values('timestamp').reset_index(drop=True)
        df = df.ffill().bfill()
        
        # Remove any NaN rows
        df = df.dropna()
        
        logger.info(f"✅ Collected {len(df)} data points")
        logger.info(f"   Columns: {list(df.columns)}")
        
        return df
    
    def collect_historical_data(self, days=7, save_path='training_data.csv'):
        """
        Collect historical data for model training
        
        Args:
            job: Prometheus job name
            application: Application name label
            days: Number of days to collect
            save_path: Path to save CSV file
        """
        logger.info(f"🔄 Collecting {days} days of historical data...")
        
        all_data = []
        
        # Collect in 6-hour chunks to avoid Prometheus limits
        hours_per_chunk = 6
        total_chunks = (days * 24) // hours_per_chunk
        
        end_time = datetime.now()
        
        for i in range(total_chunks):
            chunk_num = i + 1
            
            # Calculate time range for this chunk (going backwards from now)
            chunk_end = end_time - timedelta(hours=i * hours_per_chunk)
            chunk_start = chunk_end - timedelta(hours=hours_per_chunk)
            
            logger.info(f"Chunk {chunk_num}/{total_chunks}: {chunk_start} to {chunk_end}")
            
            df = self.collect_all_metrics(
                job=job, 
                application=application, 
                start_time=chunk_start, 
                end_time=chunk_end
            )
            
            if not df.empty:
                all_data.append(df)
            
        if not all_data:
            logger.error("❌ No data collected!")
            return None
        
        # Combine all data
        final_df = pd.concat(all_data, ignore_index=True)
        final_df = final_df.drop_duplicates(subset=['timestamp'])
        final_df = final_df.sort_values('timestamp').reset_index(drop=True)
        
        # Save to CSV
        final_df.to_csv(save_path, index=False)
        
        logger.info("✅ Success!")
        logger.info(f"   Total records: {len(final_df)}")
        logger.info(f"   Date range: {final_df['timestamp'].min()} to {final_df['timestamp'].max()}")
        logger.info(f"   Saved to: {save_path}")
        
        return final_df


def main():
    """Main function for testing"""
    
    # Configuration - UPDATE THESE VALUES to match your Prometheus labels
    PROMETHEUS_URL = 'http://172.17.0.1:9000'
    JOB = 'MyAppMetrics'  # From your Prometheus job config
    APPLICATION = 'My Spring Boot Application'  # From spring.application.name
    
    # Create collector
    collector = PrometheusCollector(PROMETHEUS_URL, JOB, APPLICATION)
    
    print("\n" + "="*60)
    print("Options:")
    print("1. Collect recent data (30 minutes)")
    print("2. Collect historical data (for training)")
    print("="*60)
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == '1':
        # Collect recent data
        df = collector.collect_all_metrics(
            duration_minutes=30
        )
        
        if not df.empty:
            df.to_csv('recent_metrics.csv', index=False)
            print(f"\n💾 Saved to recent_metrics.csv")
            print(f"\nFirst 5 rows:")
            print(df.head())
    
    elif choice == '2':
        # Collect historical data
        days = int(input("Enter number of days to collect [7]: ").strip() or "7")
        
        df = collector.collect_historical_data(
            days=days,
            save_path='training_data.csv'
        )
        
        if df is not None:
            print(f"\n📊 Data summary:")
            print(df.info())
    
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()
    