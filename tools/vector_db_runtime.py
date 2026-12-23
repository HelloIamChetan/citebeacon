#!/usr/bin/env python3
"""Project-local native Qdrant install/setup/start/restart/stop; no Docker required."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
import tarfile
import time
import urllib.request
import uuid

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from insurance_rag import learning_embeddings as le
from insurance_rag.vector_store import Store,VectorError,digest,path,publish,read,sync_dir,config
from insurance_rag.vector_native import inspect_process,filesystem

VERSION='1.20.2'
ARCHIVE_SHA='385b244e6283968b2be926358541b5bc19b9ada7ea9586e900684388bc912d5f'
BINARY_SHA='09cde9dd08ebd4d738e93f332c9d1c54c2a6800924d2eeb1be8f23042293c6c4'
URL=f'https://github.com/qdrant/qdrant/releases/download/v{VERSION}/qdrant-aarch64-apple-darwin.tar.gz'
BINARY=le.ROOT/f'tools/qdrant-native/v{VERSION}/qdrant'


def install():
    if platform.system()!='Darwin' or platform.machine()!='arm64':raise VectorError('Pinned native archive is macOS ARM64 only.')
    folder=BINARY.parent;folder.mkdir(parents=True,exist_ok=True)
    archive=folder/'qdrant-aarch64-apple-darwin.tar.gz'
    if not archive.exists():
        with urllib.request.urlopen(URL,timeout=30) as response,archive.open('xb') as out:
            for block in iter(lambda:response.read(1024*1024),b''):out.write(block)
            out.flush();os.fsync(out.fileno())
    if digest(archive)!=ARCHIVE_SHA:raise VectorError('Pinned archive checksum mismatch; preserve it and correct download explicitly.')
    if not BINARY.exists():
        with tarfile.open(archive) as tar:
            members=tar.getmembers()
            if len(members)!=1 or members[0].name!='qdrant' or not members[0].isfile():
                raise VectorError('Unexpected archive layout; no extraction.')
            with BINARY.open('xb') as out:
                out.write(tar.extractfile(members[0]).read());out.flush();os.fsync(out.fileno())
        BINARY.chmod(0o755);sync_dir(folder)
    if digest(BINARY)!=BINARY_SHA:raise VectorError('Native executable checksum mismatch.')
    result=subprocess.run([str(BINARY),'--version'],check=True,capture_output=True,text=True,timeout=10)
    if VERSION not in result.stdout:raise VectorError('Native executable version differs.')
    receipt=folder/'install.json'
    if not receipt.exists():publish(receipt,{'schema':'vector-native-install-1','url':URL,'archive_sha256':ARCHIVE_SHA,
        'binary':str(BINARY),'binary_sha256':BINARY_SHA,'version':VERSION,'platform':'darwin/arm64'})
    return receipt


def native_config(folder,port,subdir):
    return {'log_level':'WARN','telemetry_disabled':True,'service':{'host':'127.0.0.1','http_port':port,
        'grpc_port':None,'enable_cors':False,'enable_static_content':False,'max_workers':2},'cluster':{'enabled':False},
        'storage':{'storage_path':str(folder/subdir),'snapshots_path':str(folder/'snapshots'),
            'snapshots_config':{'snapshots_storage':'local'},'on_disk_payload':True,
            'performance':{'max_search_threads':2,'optimizer_cpu_budget':2},
            'optimizers':{'default_segment_number':2,'max_optimization_threads':1}}}


def operational(filename,obj):
    """Only app-owned process locator is replaceable; all records/builds immutable."""
    filename=path(filename,exists=False)
    temp=filename.parent/('control-'+uuid.uuid4().hex+'.json');publish(temp,obj)
    os.replace(temp,filename);sync_dir(filename.parent)


def dead(pid):
    r=subprocess.run(['/bin/ps','-p',str(pid),'-o','stat='],capture_output=True,text=True,timeout=5)
    return r.returncode!=0 or not r.stdout.strip() or r.stdout.strip().startswith('Z')


@contextmanager
def managed(folder):
    with (folder/'manager.lock').open('a+b') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise VectorError('Runtime manager busy; retry later.') from exc
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)


def launch(lock):
    if path(lock['config_file']).suffix not in ('.yaml','.yml'):
        raise VectorError('Pinned Qdrant accepts YAML config only; refuse default-config fallback.')
    if digest(lock['binary'])!=lock['binary_sha256'] or digest(lock['config_file'])!=lock['config_sha256']:
        raise VectorError('Pinned binary/config changed; refuse launch and repeat explicit setup.')
    control=Path(lock['process_control'])
    if control.exists():
        old=read(control,'vector-native-control-1');record=read(old['process_path'],'vector-native-process-1')
        if not dead(record['pid']):raise VectorError('Managed PID still active; use explicit restart, never take over.')
    port=int(lock['endpoint'].rsplit(':',1)[1])
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        try:s.bind(('127.0.0.1',port))
        except OSError as exc:raise VectorError('Loopback port is occupied; choose another port without takeover.') from exc
    folder=Path(lock['cwd']);temp=folder/'tmp';temp.mkdir(exist_ok=True)
    args=[lock['binary'],'--config-path',lock['config_file'],'--disable-telemetry']
    # Fail before spawn if OS process inspection is unavailable.
    subprocess.run(['/bin/ps','-p',str(os.getpid()),'-o','pid='],check=True,capture_output=True,timeout=5)
    log=folder/('server-'+uuid.uuid4().hex+'.log')
    with log.open('xb') as out:
        child=subprocess.Popen(args,cwd=folder,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
            start_new_session=True,env={'PATH':'/usr/bin:/bin:/usr/sbin:/sbin','LANG':'en_US.UTF-8','TMPDIR':str(temp)})
    publish(folder/('launch-intent-'+uuid.uuid4().hex+'.json'),{'schema':'vector-native-launch-intent-1','pid':child.pid,'binary':lock['binary'],'config':lock['config_file'],'log':str(log)})
    cfg={'endpoint':lock['endpoint'],'batch_points':128,'batch_bytes':4*1024**2,'max_response_bytes':128*1024**2,'timeout_seconds':2}
    for _ in range(100):
        if child.poll() is not None:raise VectorError('Native server exited; inspect '+str(log))
        try:
            if Store(cfg).version()==VERSION:break
        except (ValueError,OSError):pass
        time.sleep(.1)
    else:raise VectorError('Native server failed readiness; inspect '+str(log))
    line=subprocess.run(['/bin/ps','-p',str(child.pid),'-o','uid=,lstart=,command='],capture_output=True,
                        text=True,check=True,timeout=5).stdout.strip().split(None,6)
    record_path=folder/('process-'+uuid.uuid4().hex+'.json')
    publish(record_path,{'schema':'vector-native-process-1','instance_uuid':lock['instance_uuid'],'pid':child.pid,
        'start':' '.join(line[1:6]),'command':line[6],'binary':lock['binary'],'uid':int(line[0])})
    operational(control,{'schema':'vector-native-control-1','process_path':str(record_path),'sha256':digest(record_path)})
    state=inspect_process(lock)
    text=log.read_text(errors='replace')
    if 'Filesystem check failed' in text or 'potential issue with' in text:
        raise VectorError('Qdrant reports unsupported filesystem; preserve logs and resolve before use.')
    return state


def stop(lock,kill=False):
    state=inspect_process(lock)  # Verify binary/owner/start/config/cwd/listeners BEFORE signalling.
    os.kill(state['pid'],signal.SIGKILL if kill else signal.SIGTERM)
    for _ in range(100):
        try:os.waitpid(state['pid'],os.WNOHANG)
        except ChildProcessError:pass
        if dead(state['pid']):return
        time.sleep(.1)
    raise VectorError('Native process did not stop; no escalation or unrelated PID signalling performed.')


def check_probe(store,name,points):
    observed={p['id']:p for p in store.scroll(name)}
    if store.count(name)!=len(points) or set(observed)!={p['id'] for p in points}:
        raise VectorError('Probe points missing/extra after native restart.')
    for p in points:
        if observed[p['id']]['payload']!=p['payload'] or observed[p['id']]['vector']!=p['vector']:
            raise VectorError('Probe content changed after native restart.')


def setup(port,ram_budget):
    if not BINARY.exists() or digest(BINARY)!=BINARY_SHA:raise VectorError('Run explicit install for the pinned native executable first.')
    folder=path('outputs/vector-db',exists=False)/('native-'+uuid.uuid4().hex);folder.mkdir(parents=True)
    for name in ('work','live','probe','snapshots'):(folder/name).mkdir()
    fs=filesystem(folder)
    instance=str(uuid.uuid4());endpoint=f'http://127.0.0.1:{port}'
    probe_file=folder/'probe-config.yaml';probe_file.write_bytes(le.canonical(native_config(folder,port,'probe'))+b'\n')
    final_file=folder/'server-config.yaml';final_file.write_bytes(le.canonical(native_config(folder,port,'live'))+b'\n')
    base={'schema':'vector-native-runtime-lock-1','instance_uuid':instance,'binary':str(BINARY),
          'binary_sha256':BINARY_SHA,'archive_sha256':ARCHIVE_SHA,'platform':'darwin/arm64','version':VERSION,
          'config_file':str(probe_file),'config_sha256':digest(probe_file),'storage':str(folder/'live'),
          'snapshots':str(folder/'snapshots'),'cwd':str(folder/'work'),'process_control':str(folder/'work/current-process.json'),
          'endpoint':endpoint,'ram_budget_bytes':ram_budget}
    cfg={'schema':'local-vector-db-config-1','endpoint':endpoint,'root':str(folder),
         'runtime_lock':str(folder/'runtime-lock.json'),'runtime_receipt':str(folder/'runtime-receipt.json'),
         'batch_points':128,'batch_bytes':4*1024**2,'timeout_seconds':30,'max_response_bytes':128*1024**2}
    with managed(folder):
        launch(base);store=Store(cfg)
        source=le.ROOT/'docs/test docs/fictional_health_policy.txt';text=source.read_text()
        from insurance_rag.chunking import chunk_text
        points=[{'id':str(uuid.uuid4()),'vector':[1.,0.,0.],
            'payload':{'purpose':'fictional-native-setup','source_sha256':digest(source),'text':text[c.start:c.end]}}
            for c in chunk_text(text,256)]
        name='ir_probe_'+uuid.uuid4().hex
        store.request('PUT','/collections/'+name,{'vectors':{'size':3,'distance':'Cosine','on_disk':True},'on_disk_payload':True})
        store.request('PUT',f'/collections/{name}/points?wait=true',{'points':points});check_probe(store,name,points)
        before=inspect_process(base);stop(base,kill=True);launch(base);check_probe(store,name,points)
        after_kill=inspect_process(base);stop(base);launch(base);check_probe(store,name,points)
        after_graceful=inspect_process(base);stop(base)
        proof=folder/'storage-check.json'
        publish(proof,{'schema':'vector-native-storage-check-1','passed':True,'storage':str(folder/'live'),
            'binary_sha256':BINARY_SHA,'filesystem_evidence':fs,
            'checks':{'filesystem':True,'kill_restart':True,'graceful_restart':True},
            'probe_points':len(points),'source_sha256':digest(source),
            'states':[before,after_kill,after_graceful],
            'limits':'Local APFS/native-release and executed restart evidence only; no host-reboot/power-loss guarantee.'})
        base.update(config_file=str(final_file),config_sha256=digest(final_file),
                    setup_evidence={'path':str(proof),'sha256':digest(proof)})
        launch(base)
        if Store(cfg).collections():raise VectorError('New native live store must be empty; no overwrite allowed.')
        publish(folder/'runtime-lock.json',base)
        publish(folder/'runtime-receipt.json',{'schema':'vector-native-runtime-receipt-1',
            'instance_uuid':instance,'lock_sha256':digest(cfg['runtime_lock']),'endpoint':endpoint})
        with (folder/'config.json').open('x') as f:json.dump(cfg,f,indent=2);f.flush();os.fsync(f.fileno())
        sync_dir(folder)
    return folder/'config.json'


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('install')
    a=sub.add_parser('setup');a.add_argument('--port',type=int,default=6333);a.add_argument('--ram-budget',type=int,default=4*1024**3)
    for name in ('start','restart','stop'):
        a=sub.add_parser(name);a.add_argument('--config',required=True,type=Path)
        if name=='restart':a.add_argument('--kill',action='store_true')
    args=p.parse_args()
    try:
        if args.command=='install':result=install()
        elif args.command=='setup':
            if not 1<=args.port<=65535 or args.ram_budget<=0:raise VectorError('Invalid port/RAM budget.')
            result=setup(args.port,args.ram_budget)
        else:
            cfg=config(args.config);lock=read(cfg['runtime_lock'],'vector-native-runtime-lock-1')
            with managed(path(cfg['runtime_lock']).parent):
                if args.command in ('restart','stop'):stop(lock,getattr(args,'kill',False))
                if args.command in ('restart','start'):launch(lock)
            result=args.config
        print(json.dumps({'status':'ok','artifact':str(result),'note':'Native Qdrant; preserved data. A restart requires fresh db-audit receipts.'}))
        return 0
    except (ValueError,OSError,RuntimeError,KeyError,subprocess.SubprocessError) as exc:
        print('Native setup stopped: '+str(exc)+' Preserve all artifacts; correct the named problem and retry explicitly.',file=sys.stderr)
        return 2

if __name__=='__main__':raise SystemExit(main())
