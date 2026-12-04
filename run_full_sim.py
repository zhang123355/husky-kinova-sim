"""Own one isolated Gazebo mission and clean up its processes when it ends."""

import fcntl
import os
from pathlib import Path
import signal
from shutil import which
import subprocess
import sys


def signal_group(process, sig):
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def run(launch_args, log_directory):
    with (log_directory / 'full-supervisor.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('已有一键仿真任务在运行。', file=sys.stderr)
            return 75

        # 异常退出可能留下无人使用的 Fast DDS 共享内存端口，影响下一次服务发现。
        # 官方清理命令会保留仍在使用的端口；不要添加 --force。
        cleaner = which('fastdds')
        if cleaner is not None:
            try:
                subprocess.run([cleaner, 'shm', 'clean'], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=5., check=False)
            except (OSError, subprocess.TimeoutExpired):
                pass

        # A failed legacy Gazebo may linger in its old domain. Rotate domains between runs.
        lock.seek(0)
        prior_domain = lock.read().strip()
        domain = 48 if not prior_domain.isdigit() else 48 + (int(prior_domain) - 47) % 46
        lock.seek(0)
        lock.truncate()
        lock.write(str(domain))
        lock.flush()

        partition = f'husky_kinova_full_{os.getpid()}'
        environment = dict(os.environ, ROS_DOMAIN_ID=str(domain), ROS_LOCALHOST_ONLY='1',
                           IGN_PARTITION=partition, GZ_PARTITION=partition)
        print(f'启动独立 Gazebo 任务，ROS 域 {domain}。', flush=True)
        process = subprocess.Popen(launch_args, start_new_session=True, env=environment)

        def stop(_signal, _frame):
            if process.poll() is None:
                process.send_signal(signal.SIGINT)

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        try:
            return process.wait()
        finally:
            # The launcher normally closes its own children. Also close any process it left
            # behind in this session, without looking at or touching other Gazebo instances.
            signal_group(process, signal.SIGTERM)


if __name__ == '__main__':
    raise SystemExit(run(sys.argv[1:], Path(os.environ['ROS_LOG_DIR'])))
