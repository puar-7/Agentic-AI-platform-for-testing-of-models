import sys
sys.path.insert(0, '/app')

from backend.db.mongo import MongoDB
from backend.services.analysis_report_builder import AnalysisReportBuilder
from backend.analysis.spurious.module import SpuriousCorrelationModule
from backend.db.analysis_run_store import AnalysisRunStore

mongodb = MongoDB(uri='mongodb://mongo:27017', db_name='agentic_framework')
mongodb.connect()

run_store = AnalysisRunStore(mongodb.db)

job_id = 'f157b6c3-b3b5-44dd-888c-5c2af456412a'
record = run_store.get_run(job_id)
results = record.get('result')

print('Got results, building report...')

module = SpuriousCorrelationModule()
report_data = module.get_report_data(results)

builder = AnalysisReportBuilder()
report_path = builder.build(report_data, job_id, 'spurious_correlation')
print('Built: ' + report_path)

run_store.update_status(job_id, 'SUCCESS', report_path=report_path)
print('DB updated.')