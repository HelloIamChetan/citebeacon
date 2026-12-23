"""Native runtime gate regressions; real-server journey is separately recorded."""
import copy
import importlib.util
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

from insurance_rag import vector_store as st
from insurance_rag import vector_native as native
from test_vector_database import ProtocolServer,test_runtime

ROOT=Path(__file__).resolve().parents[1]


class NativeGateTests(unittest.TestCase):
    def setUp(self):
        parent=ROOT/'test-results/vector-db-native/2026-11-29';parent.mkdir(parents=True,exist_ok=True)
        self.folder=Path(tempfile.mkdtemp(prefix='checks-',dir=parent))
        self.server=ProtocolServer();self.addCleanup(self.server.close)
        self.cfg,self.state,_=test_runtime(self.folder/'runtime',self.server)
        self.lock=st.read(self.cfg['runtime_lock'],'vector-native-runtime-lock-1')
        patcher=patch.object(st,'native_state',return_value=self.state);patcher.start();self.addCleanup(patcher.stop)
        spec=importlib.util.spec_from_file_location('native_manager_for_tests',ROOT/'tools/vector_db_runtime.py')
        self.manager=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.manager)
    def repin(self,lock,change):
        lock={k:v for k,v in lock.items() if k!='content_sha256'};lock.update(change)
        new=self.folder/('lock-'+str(len(list(self.folder.glob('lock-*'))))+'.json')
        st.publish(new,lock);cfg=dict(self.cfg,runtime_lock=str(new))
        receipt=self.folder/('receipt-'+new.name)
        st.publish(receipt,{'schema':'vector-native-runtime-receipt-1','lock_sha256':st.digest(new),
            'endpoint':cfg['endpoint'],'instance_uuid':lock['instance_uuid']})
        cfg['runtime_receipt']=str(receipt);return cfg
    def test_changed_binary_rejected_before_native_inspection(self):
        Path(self.lock['binary']).write_bytes(b'changed executable')
        with self.assertRaisesRegex(st.VectorError,'binary/config changed'):st.runtime(self.cfg)
        st.native_state.assert_not_called()
    def test_nonloopback_config_rejected_even_with_resealed_receipts(self):
        cfg=st.read(self.lock['config_file']);cfg['service']['host']='0.0.0.0'
        changed=self.folder/'bad.yaml';changed.write_bytes(__import__('json').dumps(cfg).encode())
        selected=self.repin(self.lock,{'config_file':str(changed),'config_sha256':st.digest(changed)})
        with self.assertRaisesRegex(st.VectorError,'local-only'):st.runtime(selected)
    def test_incomplete_storage_proof_rejected_even_with_matching_hashes(self):
        proof=st.read(self.lock['setup_evidence']['path'],'vector-native-storage-check-1')
        proof.pop('content_sha256');proof['checks']['kill_restart']=False
        changed=self.folder/'incomplete-proof.json';st.publish(changed,proof)
        selected=self.repin(self.lock,{'setup_evidence':{'path':str(changed),'sha256':st.digest(changed)}})
        with self.assertRaisesRegex(st.VectorError,'storage gate incomplete'):st.runtime(selected)
    def test_legacy_container_receipt_is_not_silently_reinterpreted(self):
        old=self.folder/'old-docker-lock.json';st.publish(old,{'schema':'vector-runtime-lock-1'})
        with self.assertRaisesRegex(st.VectorError,'Invalid sealed'):st.runtime(dict(self.cfg,runtime_lock=str(old)))
    def test_wrong_process_executable_refused_without_signalling(self):
        lock=dict(self.lock);work=Path(lock['cwd']);control=work/'current.json';record=work/'other-process.json'
        st.publish(record,{'schema':'vector-native-process-1','instance_uuid':lock['instance_uuid'],
            'pid':os.getpid(),'start':'wrong','command':'wrong','binary':lock['binary'],'uid':os.getuid()})
        st.publish(control,{'schema':'vector-native-control-1','process_path':str(record),'sha256':st.digest(record)})
        lock['process_control']=str(control)
        with patch.object(os,'kill') as kill:
            with self.assertRaises(st.VectorError):native.inspect_process(lock)
            kill.assert_not_called()
    def test_json_extension_fallback_is_refused_before_spawn(self):
        other=self.folder/'server.json';other.write_bytes(Path(self.lock['config_file']).read_bytes())
        lock=dict(self.lock,config_file=str(other),config_sha256=st.digest(other))
        with patch.object(self.manager.subprocess,'Popen') as spawn:
            with self.assertRaisesRegex(st.VectorError,'YAML'):self.manager.launch(lock)
            spawn.assert_not_called()
    def test_unavailable_os_inspection_fails_before_spawn(self):
        with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        lock=dict(self.lock,endpoint=f'http://127.0.0.1:{port}')
        with patch.object(self.manager.subprocess,'run',side_effect=PermissionError('inspection denied')):
            with patch.object(self.manager.subprocess,'Popen') as spawn:
                with self.assertRaises(PermissionError):self.manager.launch(lock)
                spawn.assert_not_called()
    def test_native_archive_pin_is_explicit_and_no_model_dependency(self):
        self.assertEqual(self.manager.VERSION,'1.20.2')
        self.assertEqual(self.manager.ARCHIVE_SHA,'385b244e6283968b2be926358541b5bc19b9ada7ea9586e900684388bc912d5f')
        self.assertTrue(str(self.manager.BINARY).startswith(str(ROOT/'tools/qdrant-native')))


if __name__=='__main__':unittest.main()
