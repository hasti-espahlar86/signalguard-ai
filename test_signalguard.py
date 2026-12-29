import unittest
import numpy as np
from fastapi.testclient import TestClient
from signalguard import analyze, causal_features, parse_csv, sample_csv, sample_frame, MAX_BYTES
from app import app

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame=sample_frame();cls.result=analyze(cls.frame)
    def test_published_benchmark_is_deterministic(self):
        self.assertEqual(self.result['total'],480)
        self.assertEqual(self.result['cal_end'],216)
        self.assertEqual(self.result['metrics']['model']['positives'],22)
        self.assertEqual(self.result['metrics']['model']['tp'],21)
        self.assertEqual(self.result['metrics']['model']['fp'],23)
        self.assertEqual(self.result['metrics']['baseline']['tp'],15)
        self.assertEqual(self.result['metrics']['baseline']['fp'],2)
        self.assertEqual(analyze(sample_frame())['threshold'],self.result['threshold'])
    def test_no_alert_in_train_or_calibration(self):
        self.assertFalse(any(row['alert'] or row['baseline_alert'] for row in self.result['rows'][:216]))
    def test_labels_do_not_change_alerts(self):
        other=self.frame.copy();other['label']=1-other['label'];result=analyze(other)
        self.assertEqual(self.result['threshold'],result['threshold'])
        self.assertEqual([r['alert'] for r in self.result['rows']],[r['alert'] for r in result['rows']])
    def test_future_changes_do_not_change_past(self):
        other=self.frame.copy();other.loc[350:,'value']+=1000;result=analyze(other)
        self.assertEqual(self.result['threshold'],result['threshold'])
        self.assertEqual(self.result['rows'][:350],result['rows'][:350])
    def test_no_labels_means_no_accuracy_claim(self):
        result=analyze(self.frame.drop(columns='label'));self.assertIsNone(result['metrics'])
        self.assertNotIn('label',result['rows'][300])
    def test_constant_signal_no_false_alerts(self):
        other=self.frame.copy();other['value']=1.0;other['label']=0;result=analyze(other)
        self.assertEqual(result['alert_count'],0);self.assertEqual(result['baseline_alert_count'],0)
    def test_features_use_previous_observations(self):
        v=np.arange(200,dtype=float);a,_,_=causal_features(v,60);v[91:]+=20;b,_,_=causal_features(v,60)
        np.testing.assert_allclose(a[:91],b[:91],equal_nan=True)
    def test_parser_round_trip(self):
        df=parse_csv(sample_csv());self.assertEqual(len(df),480);self.assertEqual(df.label.sum(),22)
    def test_parser_rejects_bad_schema_timestamp_and_nonfinite(self):
        with self.assertRaises(ValueError):parse_csv('time,number\n1,2')
        raw=sample_csv().replace('2026-01-01T00:00:00Z','invalid',1)
        with self.assertRaises(ValueError):parse_csv(raw)
        raw=sample_csv().splitlines();fields=raw[1].split(',');fields[1]='NaN';raw[1]=','.join(fields)
        with self.assertRaises(ValueError):parse_csv('\n'.join(raw))
    def test_parser_rejects_duplicate_and_unordered_time(self):
        lines=sample_csv().splitlines();lines[1],lines[2]=lines[2],lines[1]
        with self.assertRaises(ValueError):parse_csv('\n'.join(lines))
        lines=sample_csv().splitlines();lines[2]=lines[1]
        with self.assertRaises(ValueError):parse_csv('\n'.join(lines))
    def test_quantile_validation(self):
        for q in [.7,1.0,float('nan')]:
            with self.assertRaises(ValueError):analyze(self.frame,q)
    def test_api_contract(self):
        c=TestClient(app);self.assertEqual(c.get('/').status_code,200)
        self.assertIn('SignalGuard',c.get('/').text)
        self.assertEqual(c.get('/api/health').json()['status'],'ok')
        sample=c.get('/api/sample');self.assertEqual(sample.status_code,200);self.assertEqual(sample.json()['alert_count'],44)
        raw=c.get('/api/sample.csv');self.assertEqual(raw.status_code,200)
        upload=c.post('/api/analyze',content=raw.content,headers={'content-type':'text/csv'})
        self.assertEqual(upload.status_code,200);self.assertEqual(upload.json()['alert_count'],44)
        self.assertEqual(c.get('/api/sample?quantile=2').status_code,422)
        self.assertEqual(c.post('/api/analyze',content=b'x,y\n1,2').status_code,422)
        self.assertEqual(c.post('/api/analyze',content=b'x'*(MAX_BYTES+1)).status_code,413)

if __name__=='__main__':unittest.main()
