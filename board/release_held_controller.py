"""Explicit supported release of the existing SDK owner; never enables motors."""
from pathlib import Path
import argparse, datetime, hashlib, json, os, time


def process_identity(pid):
    try:
        root = Path('/proc') / str(int(pid))
        argv = root.joinpath('cmdline').read_bytes().split(b'\0')
        if not argv[0]:
            return None
        # starttime distinguishes a reused PID without depending on process names.
        fields = root.joinpath('stat').read_text().rsplit(')', 1)[1].split()
        return fields[19], argv
    except (FileNotFoundError, ProcessLookupError):
        return None


def active_owners(deploy):
    owners = []
    for path in (deploy / 'evidence').glob('*/control/consumer/status.json'):
        state = json.loads(path.read_text())
        token = process_identity(state['pid'])
        if token is not None and state['phase'] != 'stopped':
            owners.append((path, state, token))
    return owners


def supported_release(deploy, timeout=8.):
    owners = active_owners(deploy)
    if len(owners) != 1:
        raise RuntimeError(f'Expected one active SDK owner, found {len(owners)}; no release sent')
    path, state, token = owners[0]
    if not state.get('actuation') or state['phase'] != 'needs_attention_holding':
        raise RuntimeError('Controller must finish braking and be holding; no release sent')
    expected = hashlib.sha256((deploy / 'board_config.json').read_bytes()).hexdigest()
    if state.get('config_sha256') != expected:
        raise RuntimeError('Controller configuration differs; no release sent')
    argv = token[1]
    script = str(deploy / 'project/board/sdk_bridge.py').encode()
    out = str(path.parent).encode()
    if script not in argv or b'--actuate' not in argv or b'--out' not in argv:
        raise RuntimeError('PID is not the deployed SDK controller; no release sent')
    index = argv.index(b'--out')
    if index + 1 >= len(argv) or argv[index + 1] != out:
        raise RuntimeError('SDK output directory differs; no release sent')
    if process_identity(state['pid']) != token:
        raise RuntimeError('Controller changed during inspection; no release sent')
    stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    record = deploy / 'evidence/controller_recovery' / (stamp + '.json')
    record.parent.mkdir(parents=True, exist_ok=True)
    result = {'phase': 'release_requested', 'pid': state['pid'], 'owner': str(path.parent),
              'previous_status': state, 'operator_confirmed_support': True, 'motors_enabled_by_tool': False}
    record.write_text(json.dumps(result, indent=2))
    # Uses the running controller's existing release protocol, never kill/cleanup a second SDK.
    path.parent.joinpath('release_supported').touch()
    finish = time.monotonic() + timeout
    while time.monotonic() < finish:
        latest = json.loads(path.read_text())
        old_alive = process_identity(state['pid']) == token
        if latest['phase'] == 'stopped' and not old_alive:
            result.update(phase='released', final_status=latest, evidence=str(record))
            record.write_text(json.dumps(result, indent=2))
            return result
        time.sleep(.1)
    result.update(phase='release_not_confirmed')
    record.write_text(json.dumps(result, indent=2))
    raise RuntimeError('Release requested but SDK exit is not confirmed; do not start another controller')


def main():
    parser = argparse.ArgumentParser(description='Inspect SDK owner; release only after physical support.')
    parser.add_argument('--deploy-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--release-supported', action='store_true',
                        help='I am physically supporting the arm; release the held controller (motors disable).')
    args = parser.parse_args()
    deploy = args.deploy_root.resolve()
    if not args.release_supported:
        print(json.dumps({'mode': 'inspect_only', 'owners': [
            {'status_path': str(p), 'status': s} for p, s, unused in active_owners(deploy)]}))
        return
    import fcntl
    with (deploy / 'evidence/vision_launcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(supported_release(deploy)))


if __name__ == '__main__':
    main()
