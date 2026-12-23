"""Pinned native macOS process identity and runtime/storage receipt verification."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import subprocess
import urllib.parse


def inspect_process(lock):
    from .vector_store import VectorError, digest, path, read
    control=read(lock['process_control'],'vector-native-control-1')
    if set(control)!={'schema','process_path','sha256','content_sha256'}:
        raise VectorError('Invalid native process locator.')
    if digest(control['process_path'])!=control['sha256']:
        raise VectorError('Native process record changed; explicitly start/re-audit.')
    record=read(control['process_path'],'vector-native-process-1')
    if set(record)!={'schema','instance_uuid','pid','start','command','binary','uid','content_sha256'}:
        raise VectorError('Invalid managed process record.')
    if record['instance_uuid']!=lock['instance_uuid'] or type(record['pid']) is not int or record['pid']<=1:
        raise VectorError('Managed native process identity invalid.')
    pid=record['pid']
    # libproc resolves the actual executable, not just a process name/PID.
    try:
        lib=ctypes.CDLL('/usr/lib/libproc.dylib');buf=ctypes.create_string_buffer(4096)
        n=lib.proc_pidpath(pid,buf,len(buf))
        if n<=0:raise VectorError('Native process is stopped/uninspectable; explicitly start it and re-audit.')
        binary=buf.value.decode()
        if path(binary)!=path(lock['binary']) or digest(binary)!=lock['binary_sha256']:
            raise VectorError('PID executable does not match pinned native binary; refusing takeover/signals.')
        info=subprocess.run(['/bin/ps','-p',str(pid),'-o','uid=,lstart=,command='],
                            check=True,capture_output=True,text=True,timeout=5).stdout.strip().split(None,6)
        uid=int(info[0]);start=' '.join(info[1:6]);command=info[6]
        expected=f'{path(lock["binary"])} --config-path {path(lock["config_file"])} --disable-telemetry'
        if uid!=os.getuid() or uid!=record['uid'] or start!=record['start'] or command!=expected or command!=record['command']:
            raise VectorError('Native process owner/start/config identity changed; refusing takeover/signals.')
        cwd=subprocess.run(['/usr/sbin/lsof','-a','-p',str(pid),'-d','cwd','-Fn'],
                           check=True,capture_output=True,text=True,timeout=5).stdout.splitlines()
        if 'n'+str(path(lock['cwd'],exists=False)) not in cwd:
            raise VectorError('Native process working directory differs from lock.')
        sockets=subprocess.run(['/usr/sbin/lsof','-nP','-a','-p',str(pid),'-iTCP','-sTCP:LISTEN','-Fn'],
                               check=True,capture_output=True,text=True,timeout=5).stdout.splitlines()
        listeners=sorted(line[1:] for line in sockets if line.startswith('n'))
        port=urllib.parse.urlsplit(lock['endpoint']).port
        if listeners!=[f'127.0.0.1:{port}']:
            raise VectorError('Native runtime differs from loopback-only listener contract.')
    except (OSError,subprocess.SubprocessError,IndexError,ValueError) as exc:
        raise VectorError('Cannot verify managed native Qdrant process; explicitly start/re-audit it.') from exc
    return {'instance_uuid':lock['instance_uuid'],'pid':pid,'start':start,'command':command,
            'binary':str(path(binary)),'uid':uid,'listeners':listeners}


def verify(cfg, state_reader):
    from .vector_store import VectorError, digest, path, read
    from .learning_embeddings import keys,hash_value
    lock=read(cfg['runtime_lock'],'vector-native-runtime-lock-1')
    keys(lock,{'schema','instance_uuid','binary','binary_sha256','archive_sha256','platform','version',
               'config_file','config_sha256','storage','snapshots','cwd','process_control','endpoint',
               'setup_evidence','ram_budget_bytes','content_sha256'},'native runtime lock')
    if lock['platform']!='darwin/arm64' or type(lock['ram_budget_bytes']) is not int or lock['ram_budget_bytes']<=0:
        raise VectorError('Expected pinned native ARM64 runtime and explicit RAM budget.')
    hash_value(lock['binary_sha256']);hash_value(lock['archive_sha256'])
    if digest(lock['binary'])!=lock['binary_sha256'] or digest(lock['config_file'])!=lock['config_sha256']:
        raise VectorError('Native binary/config changed; select the pinned files and repeat setup.')
    for k in ('storage','snapshots','cwd'):
        p=path(lock[k],exists=False)
        if not p.is_dir():raise VectorError('Native runtime directory unavailable: '+k)
    if lock['endpoint']!=cfg['endpoint']:raise VectorError('Native lock endpoint mismatch.')
    server=read(lock['config_file'])
    expected_service={'host':'127.0.0.1','http_port':urllib.parse.urlsplit(cfg['endpoint']).port,
                      'grpc_port':None,'enable_cors':False,'enable_static_content':False}
    if 'max_workers' in server.get('service',{}): expected_service['max_workers']=2
    if (server.get('service')!=expected_service or server.get('telemetry_disabled') is not True
        or server.get('cluster')!={'enabled':False}
        or server.get('storage',{}).get('storage_path')!=lock['storage']
        or server['storage'].get('snapshots_path')!=lock['snapshots']
        or server['storage'].get('snapshots_config')!={'snapshots_storage':'local'}):
        raise VectorError('Native config violates local-only storage/network contract.')
    evidence=lock['setup_evidence'];keys(evidence,{'path','sha256'},'native setup evidence')
    proof=read(evidence['path'],'vector-native-storage-check-1')
    if digest(evidence['path'])!=evidence['sha256'] or proof.get('passed') is not True:
        raise VectorError('Native storage proof missing/changed.')
    if (proof.get('storage')!=lock['storage'] or proof.get('binary_sha256')!=lock['binary_sha256']
        or set(proof.get('checks',{}))!={'filesystem','kill_restart','graceful_restart'}
        or any(v is not True for v in proof['checks'].values())):
        raise VectorError('Native filesystem/restart storage gate incomplete.')
    receipt=read(cfg['runtime_receipt'],'vector-native-runtime-receipt-1')
    keys(receipt,{'schema','lock_sha256','endpoint','instance_uuid','content_sha256'},'native runtime receipt')
    if (receipt['lock_sha256']!=digest(cfg['runtime_lock']) or receipt['endpoint']!=cfg['endpoint']
        or receipt['instance_uuid']!=lock['instance_uuid']):raise VectorError('Native runtime receipt/lock mismatch.')
    actual=state_reader(lock)
    if actual['instance_uuid']!=lock['instance_uuid']:
        raise VectorError('Native instance identity differs from receipt.')
    return {'lock_sha256':digest(cfg['runtime_lock']),'version':lock['version'],
            'id':lock['instance_uuid'],'started_at':f'{actual["pid"]}:{actual["start"]}',
            'executable_sha256':lock['binary_sha256']}


def filesystem(folder):
    """Read Darwin statfs64; no DiskManagement daemon or mount changes needed."""
    from .vector_store import VectorError,path
    class FS(ctypes.Structure):
        _fields_=[('bsize',ctypes.c_uint32),('iosize',ctypes.c_int32)]+[
            (k,ctypes.c_uint64) for k in ('blocks','bfree','bavail','files','ffree')]+[
            ('fsid',ctypes.c_int32*2),('owner',ctypes.c_uint32),('type',ctypes.c_uint32),
            ('flags',ctypes.c_uint32),('subtype',ctypes.c_uint32),('name',ctypes.c_char*16),
            ('mount',ctypes.c_char*1024),('source',ctypes.c_char*1024),('reserved',ctypes.c_uint32*8)]
    lib=ctypes.CDLL('/usr/lib/libSystem.B.dylib',use_errno=True);info=FS()
    p=path(folder,exists=False)
    if lib.statfs64(os.fsencode(p),ctypes.byref(info))!=0:
        raise VectorError('Cannot inspect native storage filesystem.')
    result={'type':info.name.decode(),'mount':info.mount.decode(),'local':bool(info.flags&0x1000)}
    if result['type']!='apfs' or not result['local']:
        raise VectorError('Only local APFS is qualified by this native macOS setup; other filesystems require explicit validation.')
    return result
